import json

import numpy as np
import pytest
import torch

from app.core.config import settings
from app.services import model_registry
from app.services.neural_codec import load_neural_codec
from ml.checkpoints import file_sha256, sidecar_path
from ml.hidden import Discriminator, HiddenModel, ModelConfig
from ml.layers import ste_quantize
from ml.losses import ssim_index
from ml.noise_layers import DISTORTIONS, apply_distortion, jpeg_approx
from ml.train import TrainConfig, train

SMALL = ModelConfig(message_bits=64, channels=16, encoder_depth=2, decoder_depth=3)


def tiny_config(tmp_path, **overrides) -> TrainConfig:
    base = dict(
        synthetic_images=8,
        output_dir=str(tmp_path),
        total_steps=80,
        batch_size=4,
        crop_size=32,
        model=SMALL,
        log_every=5,
        val_every=40,
        save_every=40,
        val_batches=1,
        val_distortions=("identity", "jpeg", "blur"),
        device="cpu",
        tensorboard=False,
        learning_rate=1e-3,
        p_clean=1.0,  # clean-only training keeps the loss-decrease check stable on a tiny run
        seed=0,
    )
    base.update(overrides)
    return TrainConfig(**base)


# ---------- Architecture ----------

def test_encoder_output_matches_input_shape_and_range():
    model = HiddenModel(SMALL).eval()
    image = torch.rand(2, 3, 48, 40)
    message = torch.randint(0, 2, (2, 64)).float()
    with torch.no_grad():
        out = model.encode(image, message)
    assert out.shape == image.shape
    assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0


def test_decoder_handles_arbitrary_sizes():
    decoder = HiddenModel(SMALL).decoder
    for shape in [(1, 3, 32, 32), (1, 3, 50, 37)]:
        assert decoder(torch.rand(shape)).shape == (1, 64)


def test_discriminator_returns_one_score_per_image():
    assert Discriminator(channels=8)(torch.rand(3, 3, 64, 64)).shape == (3,)


def test_ste_quantize_passes_gradients():
    x = torch.rand(1, 3, 8, 8, requires_grad=True)
    ste_quantize(x).sum().backward()
    assert torch.allclose(x.grad, torch.ones_like(x))


def test_ssim_of_identical_images_is_one():
    x = torch.rand(1, 3, 32, 32)
    assert ssim_index(x, x).item() > 0.999


# ---------- Distortions ----------

@pytest.mark.parametrize("name", [n for n in DISTORTIONS if n != "identity"])
def test_every_distortion_is_differentiable(name):
    torch.manual_seed(0)
    x = torch.rand(2, 3, 64, 64, requires_grad=True)
    out = apply_distortion(name, x, 0.6)
    assert out.dim() == 4 and out.shape[1] == 3
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_jpeg_quality_controls_error_magnitude():
    torch.manual_seed(0)
    x = torch.rand(1, 3, 64, 64)
    err_high = (jpeg_approx(x, 90) - x).abs().mean().item()
    err_low = (jpeg_approx(x, 30) - x).abs().mean().item()
    assert err_low > err_high > 0


# ---------- Training ----------

def test_training_reduces_message_loss_and_writes_checkpoint(tmp_path):
    result = train(tiny_config(tmp_path))
    early = np.mean([h["msg_loss"] for h in result.history[:2]])
    late = np.mean([h["msg_loss"] for h in result.history[-2:]])
    assert late < early

    ckpt = tmp_path / "hidden_active.pt"
    assert ckpt.exists()
    meta = json.loads(sidecar_path(ckpt).read_text())
    assert meta["provenance"] == "local"
    assert meta["step"] == 80
    assert meta["sha256"] == file_sha256(ckpt)


def test_resume_continues_from_saved_step(tmp_path):
    train(tiny_config(tmp_path, total_steps=20))
    result = train(tiny_config(tmp_path, total_steps=40))
    assert result.start_step == 20
    assert result.final_step == 40


def test_resume_rejects_mismatched_model_config(tmp_path):
    train(tiny_config(tmp_path, total_steps=10))
    other = ModelConfig(message_bits=64, channels=8, encoder_depth=2, decoder_depth=3)
    with pytest.raises(ValueError, match="different model configuration"):
        train(tiny_config(tmp_path, total_steps=20, model=other))


def test_neural_codec_round_trip_shapes(tmp_path):
    train(tiny_config(tmp_path, total_steps=4, val_every=4, save_every=4))
    codec = load_neural_codec(tmp_path / "hidden_active.pt")
    rgb = np.random.default_rng(0).integers(0, 256, (32, 40, 3), dtype=np.uint8)
    bits = np.random.default_rng(1).integers(0, 2, 64).tolist()
    marked = codec.embed(rgb, bits)
    assert marked.shape == rgb.shape and marked.dtype == np.uint8
    decoded = codec.decode(marked)
    assert len(decoded.bits) == 64
    assert len(decoded.bit_confidence) == 64


# ---------- Model status ----------

def test_status_is_untrained_without_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "neural_checkpoint", tmp_path / "missing.pt")
    status = model_registry.get_model_status()
    assert status.kind == "untrained"
    assert not status.usable


def test_locally_trained_checkpoint_is_reported_as_local(monkeypatch, tmp_path):
    train(tiny_config(tmp_path, total_steps=4, val_every=4, save_every=4))
    monkeypatch.setattr(settings, "neural_checkpoint", tmp_path / "hidden_active.pt")
    status = model_registry.get_model_status()
    assert status.kind == "local"
    assert status.usable
    assert status.sha256_verified


def test_pretrained_claim_requires_matching_hash(monkeypatch, tmp_path):
    train(tiny_config(tmp_path, total_steps=4, val_every=4, save_every=4))
    ckpt = tmp_path / "hidden_active.pt"
    monkeypatch.setattr(settings, "neural_checkpoint", ckpt)
    side = sidecar_path(ckpt)

    side.write_text(json.dumps({
        "provenance": "pretrained", "source": "unit-test",
        "sha256": "0" * 64, "model_config": {"message_bits": 64},
    }))
    assert model_registry.get_model_status().kind == "untrained"

    side.write_text(json.dumps({
        "provenance": "pretrained", "source": "unit-test",
        "sha256": file_sha256(ckpt), "model_config": {"message_bits": 64},
    }))
    status = model_registry.get_model_status()
    assert status.kind == "pretrained"
    assert status.usable


# ---------- API ----------

def test_model_status_endpoint_defaults_to_untrained(client, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "neural_checkpoint", tmp_path / "missing.pt")
    body = client.get("/api/models/status").json()
    assert body["kind"] == "untrained"
    assert body["usable"] is False
    assert body["torch_available"] in (True, False)


def test_neural_engine_refuses_to_embed_without_usable_model(client, image_factory, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "watermark_engine", "neural")
    monkeypatch.setattr(settings, "neural_checkpoint", tmp_path / "missing.pt")

    source = client.post(
        "/api/images/upload",
        files={"file": ("src.png", image_factory("PNG", size=(64, 48)), "image/png")},
        data={"title": "Neural source"},
    ).json()["id"]
    recipient = client.post("/api/recipients/create", json={"display_name": "Nina"}).json()["id"]

    res = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source, "recipient_ids": [recipient]},
    )
    assert res.status_code == 422
    assert "no usable trained model" in res.json()["detail"]
