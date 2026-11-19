import numpy as np
import pytest

from leakproof.config import PAYLOAD_BITS, WM_DELTA
from leakproof.modules.fingerprint import fingerprint_to_bits, generate_fingerprint, bits_to_hex
from leakproof.modules.watermark import as_bgr, capacity_ok, embed_watermark, extract_watermark, psnr


def textured_bgr(seed: int = 0, size: tuple[int, int] = (256, 256)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    h, w = size
    ramp = np.arange(w, dtype=np.float64)[None, :, None] * (255.0 / w)
    base = np.broadcast_to(ramp * np.array([0.3, 0.6, 1.0]) + 40.0, (h, w, 3))
    noise = rng.normal(0.0, 8.0, size=(h, w, 3))
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def test_capacity_check():
    assert capacity_ok(textured_bgr(size=(256, 256))) is True
    assert capacity_ok(textured_bgr(size=(128, 128))) is False


def test_watermark_embed_extract_roundtrip():
    img = textured_bgr(seed=42)
    secret = b"\x01" * 32
    fp = generate_fingerprint("alice", "img-1", secret=secret)
    expected_bits = fingerprint_to_bits(fp, PAYLOAD_BITS)

    marked = embed_watermark(img, fp, delta=WM_DELTA, nbits=PAYLOAD_BITS)
    assert marked.shape == img.shape
    assert psnr(img, marked) > 35.0  # Quality should be good

    result = extract_watermark(marked, delta=WM_DELTA, nbits=PAYLOAD_BITS)
    assert np.array_equal(result["bits"], expected_bits)
    assert result["hex"] == fp
    assert result["coherence"] > 0.15


def test_watermark_resilience_to_jpeg():
    import cv2

    img = textured_bgr(seed=123)
    secret = b"\x02" * 32
    fp = generate_fingerprint("bob", "img-2", secret=secret)
    expected_bits = fingerprint_to_bits(fp, PAYLOAD_BITS)

    marked = embed_watermark(img, fp, delta=WM_DELTA, nbits=PAYLOAD_BITS)

    # Encode with JPEG quality 70
    _, buf = cv2.imencode(".jpg", marked, [cv2.IMWRITE_JPEG_QUALITY, 70])
    jpeg_img = cv2.imdecode(buf, cv2.IMREAD_COLOR)

    result = extract_watermark(jpeg_img, delta=WM_DELTA, nbits=PAYLOAD_BITS)
    matching_bits = np.sum(result["bits"] == expected_bits)
    # Even after JPEG q70, at least 90% of bits must survive
    assert matching_bits >= int(PAYLOAD_BITS * 0.90)
