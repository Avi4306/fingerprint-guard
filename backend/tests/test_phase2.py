import io

import numpy as np
import pytest
from PIL import Image

from app.database.models import FingerprintCopy
from app.database.session import SessionLocal
from app.services.watermark import (
    CodecParams,
    SpreadSpectrumCodec,
    WatermarkCapacityError,
    derive_source_key,
)
from app.utils.imaging import RasterImage, decode_raster, encode_png
from app.utils.metrics import psnr

KEY = b"k" * 32
PARAMS = CodecParams(payload_bits=64, strength=3.0, max_repetitions=4)


def textured_rgb(seed: int = 0, size: tuple[int, int] = (128, 96)) -> np.ndarray:
    """A gradient with mild noise, similar in texture to a natural photo."""
    rng = np.random.default_rng(seed)
    w, h = size
    ramp = np.arange(w, dtype=np.float64)[None, :, None] * (255.0 / w)
    base = np.broadcast_to(ramp * np.array([1.0, 0.6, 0.3]) + 40.0, (h, w, 3))
    noise = rng.normal(0.0, 8.0, size=(h, w, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def textured_png(seed: int = 0, size: tuple[int, int] = (128, 96)) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(textured_rgb(seed, size)).save(buf, format="PNG")
    return buf.getvalue()


def random_bits(seed: int, n: int = 64) -> list[int]:
    return np.random.default_rng(seed).integers(0, 2, n).tolist()


# ---------- Codec ----------

def test_roundtrip_recovers_payload_for_many_payloads():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    image = textured_rgb()
    for seed in range(10):
        bits = random_bits(seed)
        marked = codec.embed(image, bits)
        assert codec.decode(marked).bits == bits


def test_embedding_preserves_visual_quality():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    image = textured_rgb()
    marked = codec.embed(image, random_bits(1))
    assert psnr(image, marked) > 35.0


def test_clean_copy_has_high_confidence():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    marked = codec.embed(textured_rgb(), random_bits(2))
    assert codec.decode(marked).confidence > 0.5


def test_wrong_key_does_not_recover_payload():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    other = SpreadSpectrumCodec(b"x" * 32, PARAMS)
    bits = random_bits(3)
    marked = codec.embed(textured_rgb(), bits)
    mismatches = sum(a != b for a, b in zip(bits, other.decode(marked).bits))
    assert mismatches >= 16  # chance level is about 32 of 64


def test_survives_lossless_png_roundtrip():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    bits = random_bits(4)
    marked = codec.embed(textured_rgb(), bits)
    decoded = decode_raster(encode_png(RasterImage(rgb=marked, alpha=None)))
    assert codec.decode(decoded.rgb).bits == bits


def test_alpha_channel_is_preserved():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    image = textured_rgb()
    alpha = np.full(image.shape[:2], 128, dtype=np.uint8)
    marked = codec.embed(image, random_bits(5))
    decoded = decode_raster(encode_png(RasterImage(rgb=marked, alpha=alpha)))
    assert decoded.alpha is not None
    assert np.array_equal(decoded.alpha, alpha)
    assert codec.decode(decoded.rgb).bits == random_bits(5)


def test_embed_does_not_modify_input():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    image = textured_rgb()
    before = image.copy()
    codec.embed(image, random_bits(6))
    assert np.array_equal(image, before)


def test_tiny_image_is_rejected():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    with pytest.raises(WatermarkCapacityError):
        codec.embed(np.zeros((8, 8, 3), dtype=np.uint8), random_bits(7))


def test_wrong_bit_length_is_rejected():
    codec = SpreadSpectrumCodec(KEY, PARAMS)
    with pytest.raises(ValueError):
        codec.embed(textured_rgb(), [0, 1, 0])


def test_source_keys_are_independent():
    master = b"m" * 32
    assert derive_source_key(master, "a") != derive_source_key(master, "b")


# ---------- API ----------

def upload_source(client, title: str = "Source") -> str:
    res = client.post(
        "/api/images/upload",
        files={"file": ("src.png", textured_png(), "image/png")},
        data={"title": title},
    )
    assert res.status_code == 201, res.text
    return res.json()["id"]


def new_recipient(client, name: str) -> str:
    res = client.post("/api/recipients/create", json={"display_name": name})
    assert res.status_code == 201
    return res.json()["id"]


def payload_in_db(copy_id: str) -> str:
    with SessionLocal() as db:
        return db.get(FingerprintCopy, copy_id).payload_bits


def test_embed_creates_unique_copies_for_each_recipient(client):
    source_id = upload_source(client)
    alice = new_recipient(client, "Alice")
    bob = new_recipient(client, "Bob")

    res = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source_id, "recipient_ids": [alice, bob]},
    )
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["created_count"] == 2
    assert body["skipped_count"] == 0

    payloads = [payload_in_db(item["fingerprint"]["id"]) for item in body["results"]]
    assert len(set(payloads)) == 2
    assert all(len(p) == 64 for p in payloads)
    assert body["results"][0]["fingerprint"]["psnr_db"] is not None


def test_downloaded_copy_is_png_with_original_dimensions(client):
    source_id = upload_source(client)
    recipient = new_recipient(client, "Carol")
    body = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source_id, "recipient_ids": [recipient]},
    ).json()
    copy_id = body["results"][0]["fingerprint"]["id"]

    res = client.get(f"/api/fingerprints/{copy_id}/file")
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(res.content)).size == (128, 96)


def test_extraction_endpoint_recovers_recorded_payload(client):
    source_id = upload_source(client)
    recipient = new_recipient(client, "Dave")
    body = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source_id, "recipient_ids": [recipient]},
    ).json()
    copy_id = body["results"][0]["fingerprint"]["id"]
    leaked = client.get(f"/api/fingerprints/{copy_id}/file").content

    res = client.post(
        "/api/fingerprints/extract",
        files={"file": ("leak.png", leaked, "image/png")},
        data={"source_id": source_id},
    )
    assert res.status_code == 200, res.text
    assert res.json()["payload"] == payload_in_db(copy_id)
    assert res.json()["confidence"] > 0.5


def test_reembedding_same_recipient_is_skipped(client):
    source_id = upload_source(client)
    recipient = new_recipient(client, "Eve")
    url = "/api/fingerprints/embed"
    payload = {"source_id": source_id, "recipient_ids": [recipient]}

    assert client.post(url, json=payload).json()["created_count"] == 1
    second = client.post(url, json=payload).json()
    assert second["created_count"] == 0
    assert second["skipped_count"] == 1
    assert second["results"][0]["reason"] is not None


def test_unknown_recipient_returns_404(client):
    source_id = upload_source(client)
    res = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source_id, "recipient_ids": ["missing"]},
    )
    assert res.status_code == 404


def test_unknown_source_returns_404(client):
    recipient = new_recipient(client, "Frank")
    res = client.post(
        "/api/fingerprints/embed",
        json={"source_id": "missing", "recipient_ids": [recipient]},
    )
    assert res.status_code == 404


def test_image_too_small_is_rejected_with_422(client):
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 20, 30)).save(buf, format="PNG")
    source = client.post(
        "/api/images/upload",
        files={"file": ("tiny.png", buf.getvalue(), "image/png")},
        data={"title": "Tiny"},
    ).json()["id"]
    recipient = new_recipient(client, "Grace")

    res = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source, "recipient_ids": [recipient]},
    )
    assert res.status_code == 422


def test_copies_can_be_listed_by_recipient(client):
    source_id = upload_source(client)
    alice = new_recipient(client, "Alice")
    bob = new_recipient(client, "Bob")
    client.post(
        "/api/fingerprints/embed",
        json={"source_id": source_id, "recipient_ids": [alice, bob]},
    )

    res = client.get("/api/fingerprints", params={"recipient_id": alice})
    assert res.status_code == 200
    rows = res.json()
    assert len(rows) == 1
    assert rows[0]["recipient_reference"].startswith("rcp_")
    assert rows[0]["source_title"] == "Source"
