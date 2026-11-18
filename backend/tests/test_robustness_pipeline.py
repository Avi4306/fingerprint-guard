import numpy as np

from app.services.robustness import (
    attack_crop,
    attack_jpeg,
    attack_rotate,
    bits_of,
    score_payload,
)
from leakproof.config import WM_DELTA
from leakproof.modules.watermark import embed_watermark


def _original():
    size = 512
    y, x = np.mgrid[:size, :size]
    rng = np.random.default_rng(42)
    image = np.stack(
        [
            100 + 60 * np.sin(x / 17) + 30 * np.cos(y / 31),
            110 + 50 * np.sin((x + y) / 23),
            120 + 55 * np.cos((x - y) / 29),
        ],
        axis=-1,
    )
    return np.clip(image + rng.normal(0, 8, (size, size, 3)), 0, 255).astype(np.uint8)


def test_known_payload_clean_attacked_unmarked_and_alignment_aware_recovery():
    original = _original()
    payload = "0123456789abcdef"
    target = bits_of(payload)
    marked = embed_watermark(original, payload, delta=WM_DELTA)

    clean = score_payload(marked, target, 0.1, WM_DELTA)
    assert clean.ber == 0
    assert clean.exact

    unmarked = score_payload(original, target, 0.1, WM_DELTA)
    assert unmarked.ber is not None
    assert not unmarked.detected

    jpeg = attack_jpeg(marked, 90, np.random.default_rng(1))
    jpeg_score = score_payload(jpeg, target, 0.1, WM_DELTA)
    assert jpeg_score.ber == 0

    for attacked in (
        attack_crop(marked, 0.9, np.random.default_rng(2)),
        attack_rotate(marked, 5, np.random.default_rng(3)),
    ):
        direct = score_payload(attacked, target, 0.1, WM_DELTA)
        aligned = score_payload(attacked, target, 0.1, WM_DELTA, reference=original)

        assert direct.ber is not None
        assert not direct.detected
        assert aligned.ber == 0
        assert aligned.detected
        assert aligned.alignment_inliers is not None
        assert aligned.alignment_inliers > 0


def test_alignment_and_extraction_failures_are_distinguished():
    tiny = np.zeros((32, 32, 3), dtype=np.uint8)
    target = bits_of("0123456789abcdef")

    extraction_failure = score_payload(tiny, target, 0.1, WM_DELTA)
    alignment_failure = score_payload(tiny, target, 0.1, WM_DELTA, reference=tiny)

    assert extraction_failure.failure_stage == "extraction"
    assert extraction_failure.ber is None
    assert alignment_failure.failure_stage == "alignment"
    assert alignment_failure.ber is None
