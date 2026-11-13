import re
import io
import json

import numpy as np
import pytest
from PIL import Image

from app.services.robustness import (
    ATTACKS,
    attack_jpeg,
    attack_perspective,
    combine_copies,
    run_suite,
    score_colluders,
)
from app.services.watermark import CodecParams, SpreadSpectrumCodec

KEY = b"k" * 32
CODEC = SpreadSpectrumCodec(KEY, CodecParams(payload_bits=64, strength=3.0, max_repetitions=4))


def textured_rgb(seed: int = 0, size: tuple[int, int] = (128, 96)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w, h = size
    ramp = np.arange(w, dtype=np.float64)[None, :, None] * (255.0 / w)
    base = np.broadcast_to(ramp * np.array([1.0, 0.6, 0.3]) + 40.0, (h, w, 3))
    noise = rng.normal(0.0, 8.0, size=(h, w, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def random_bits(seed: int, n: int = 64) -> list[int]:
    return np.random.default_rng(seed).integers(0, 2, n).tolist()


def bits_to_str(bits: list[int]) -> str:
    return "".join(str(b) for b in bits)


# ---------- Attack behaviour ----------

@pytest.mark.parametrize("name", list(ATTACKS))
def test_every_attack_returns_uint8_rgb(name):
    spec = ATTACKS[name]
    rgb = textured_rgb()
    out = spec.apply(rgb, spec.levels[0], np.random.default_rng(0))
    assert out.dtype == np.uint8
    assert out.ndim == 3 and out.shape[2] == 3


@pytest.mark.parametrize("name", [n for n, s in ATTACKS.items() if s.geometry_preserved])
def test_geometry_preserving_attacks_keep_dimensions(name):
    spec = ATTACKS[name]
    rgb = textured_rgb()
    out = spec.apply(rgb, spec.levels[-1], np.random.default_rng(0))
    assert out.shape == rgb.shape


@pytest.mark.parametrize("name", [n for n, s in ATTACKS.items() if not s.geometry_preserved])
def test_geometry_changing_attacks_change_dimensions(name):
    spec = ATTACKS[name]
    rgb = textured_rgb()
    out = spec.apply(rgb, spec.levels[-1], np.random.default_rng(0))
    assert out.shape != rgb.shape


def test_lower_jpeg_quality_increases_error():
    rgb = textured_rgb()
    rng = np.random.default_rng(0)
    err_high = np.abs(attack_jpeg(rgb, 90, rng).astype(float) - rgb).mean()
    err_low = np.abs(attack_jpeg(rgb, 30, rng).astype(float) - rgb).mean()
    assert err_low > err_high > 0


def test_perspective_with_zero_jitter_is_near_identity():
    rgb = textured_rgb()
    out = attack_perspective(rgb, 0.0, np.random.default_rng(0))
    assert np.abs(out.astype(float) - rgb).mean() < 1.0


def test_crop_seed_is_reproducible():
    rgb = textured_rgb()
    spec = ATTACKS["crop"]
    a = spec.apply(rgb, 0.5, np.random.default_rng([1, 2, 3]))
    b = spec.apply(rgb, 0.5, np.random.default_rng([1, 2, 3]))
    assert np.array_equal(a, b)


# ---------- Collusion combining ----------

def test_average_combination():
    a = np.zeros((4, 4, 3), dtype=np.uint8)
    b = np.full((4, 4, 3), 100, dtype=np.uint8)
    out = combine_copies([a, b], mode="average", seed=0)
    assert np.all(out == 50)


def test_random_combination_takes_pixels_from_inputs():
    a = np.zeros((16, 16, 3), dtype=np.uint8)
    b = np.full((16, 16, 3), 200, dtype=np.uint8)
    out = combine_copies([a, b], mode="random", seed=7)
    assert set(np.unique(out)).issubset({0, 200})


def test_combination_rejects_single_copy():
    with pytest.raises(ValueError):
        combine_copies([textured_rgb()], mode="average", seed=0)


# ---------- Suite runner ----------

def test_clean_marked_copy_has_zero_baseline_ber():
    bits = random_bits(1)
    marked = CODEC.embed(textured_rgb(), bits)
    report = run_suite(
        codec=CODEC,
        marked=marked,
        payload=bits_to_str(bits),
        original=textured_rgb(),
        other_rgbs=[],
        attack_names=["blur"],
        trials=1,
        threshold=0.1,
        seed=0,
    )
    assert report["baseline_ber"] == 0.0
    assert report["baseline_detected"] is True


def test_report_structure_matches_registry():
    bits = random_bits(2)
    marked = CODEC.embed(textured_rgb(), bits)
    names = ["jpeg", "crop"]
    report = run_suite(
        codec=CODEC,
        marked=marked,
        payload=bits_to_str(bits),
        original=textured_rgb(),
        other_rgbs=[],
        attack_names=names,
        trials=2,
        threshold=0.1,
        seed=0,
    )
    assert [a["name"] for a in report["attacks"]] == names
    for attack in report["attacks"]:
        assert len(attack["levels"]) == len(ATTACKS[attack["name"]].levels)
        for level in attack["levels"]:
            assert level["trials"] == 2
            assert 0.0 <= level["recovery_rate"] <= 1.0
            assert 0.0 <= level["mean_ber"] <= 1.0


def test_report_is_strict_json_with_no_infinity():
    bits = random_bits(3)
    marked = CODEC.embed(textured_rgb(), bits)
    report = run_suite(
        codec=CODEC,
        marked=marked,
        payload=bits_to_str(bits),
        original=textured_rgb(),
        other_rgbs=[],
        attack_names=["blur", "sharpen"],
        trials=1,
        threshold=0.1,
        seed=0,
    )
    json.dumps(report, allow_nan=False)


def test_unmarked_original_is_not_a_false_positive():
    bits = random_bits(4)
    marked = CODEC.embed(textured_rgb(), bits)
    report = run_suite(
        codec=CODEC,
        marked=marked,
        payload=bits_to_str(bits),
        original=textured_rgb(),
        other_rgbs=[],
        attack_names=["blur"],
        trials=1,
        threshold=0.1,
        seed=0,
    )
    assert report["false_positive"] is False


def test_other_recipients_copies_are_not_attributed():
    bits = random_bits(5)
    other_bits = random_bits(6)
    marked = CODEC.embed(textured_rgb(), bits)
    other = CODEC.embed(textured_rgb(), other_bits)
    report = run_suite(
        codec=CODEC,
        marked=marked,
        payload=bits_to_str(bits),
        original=textured_rgb(),
        other_rgbs=[other],
        attack_names=["blur"],
        trials=1,
        threshold=0.1,
        seed=0,
    )
    assert report["other_copies_tested"] == 1
    assert report["false_attribution_rate"] < 0.5


def test_colluder_scoring_detects_clean_combined_image_for_single_payload():
    # With identical copies, the combined image equals each copy, so its payload must be detected.
    bits = random_bits(7)
    marked = CODEC.embed(textured_rgb(), bits)
    combined = combine_copies([marked, marked], mode="average", seed=0)
    results = score_colluders(
        CODEC, combined, [("c1", "rcp_a", bits_to_str(bits))], threshold=0.1
    )
    assert results[0]["detected"] is True


# ---------- API ----------

def _textured_png(seed: int = 0) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(textured_rgb(seed)).save(buf, format="PNG")
    return buf.getvalue()


def _make_copies(client, names: list[str], seed: int = 0) -> tuple[str, list[str]]:
    source = client.post(
        "/api/images/upload",
        files={"file": ("src.png", _textured_png(seed), "image/png")},
        data={"title": "Robustness source"},
    ).json()["id"]
    recipient_ids = [
        client.post("/api/recipients/create", json={"display_name": n}).json()["id"] for n in names
    ]
    body = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source, "recipient_ids": recipient_ids},
    ).json()
    return source, [item["fingerprint"]["id"] for item in body["results"]]


def test_attack_listing_endpoint(client):
    body = client.get("/api/robustness/attacks").json()
    assert len(body) == len(ATTACKS)
    names = {item["name"] for item in body}
    assert {"jpeg", "webp", "resize", "crop", "blur", "noise", "screenshot"} <= names


def test_robustness_endpoint_returns_report_without_payloads(client):
    _, copies = _make_copies(client, ["Alice"])
    res = client.post(
        "/api/robustness/test",
        json={"copy_id": copies[0], "attacks": ["jpeg", "crop"], "trials": 2},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["baseline_ber"] == 0.0
    assert [a["name"] for a in body["attacks"]] == ["jpeg", "crop"]
    # The field name payload_bits is allowed. A raw payload value (a 64-character bit string) is not.
    assert '"payload":' not in res.text
    assert not re.search(r'"[01]{64}"', res.text)


def test_robustness_endpoint_rejects_unknown_attack(client):
    _, copies = _make_copies(client, ["Bob"])
    res = client.post(
        "/api/robustness/test",
        json={"copy_id": copies[0], "attacks": ["teleport"]},
    )
    assert res.status_code == 422


def test_robustness_endpoint_unknown_copy_returns_404(client):
    res = client.post("/api/robustness/test", json={"copy_id": "missing"})
    assert res.status_code == 404


def test_collusion_endpoint_reports_each_colluder(client):
    _, copies = _make_copies(client, ["Carol", "Dan", "Erin"])
    res = client.post(
        "/api/robustness/collusion",
        json={"copy_ids": copies[:2], "mode": "average"},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["colluder_count"] == 2
    assert len(body["results"]) == 2
    assert all(r["recipient_reference"].startswith("rcp_") for r in body["results"])


def test_collusion_requires_at_least_two_copies(client):
    _, copies = _make_copies(client, ["Frank"])
    res = client.post("/api/robustness/collusion", json={"copy_ids": copies})
    assert res.status_code == 422


def test_collusion_rejects_copies_from_different_sources(client):
    _, copies_a = _make_copies(client, ["Gina"])
    # A different seed gives a different image, so the duplicate-image check does not interfere.
    _, copies_b = _make_copies(client, ["Hank"], seed=1)
    res = client.post(
        "/api/robustness/collusion",
        json={"copy_ids": [copies_a[0], copies_b[0]]},
    )
    assert res.status_code == 422
