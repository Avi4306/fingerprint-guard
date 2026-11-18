import numpy as np
import pytest

from app.services.fingerprint_service import _store_embedding_visuals
from app.services.storage import LocalStorage
from leakproof.config import WM_DELTA
from leakproof.modules.watermark import (
    embed_watermark,
    embedding_change_visuals,
)


def _image(size=512):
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


def test_difference_maps_use_documented_threshold_and_preserve_sources():
    original = np.zeros((3, 4, 3), dtype=np.uint8)
    watermarked = original.copy()
    watermarked[0, 0, 0] = 1
    watermarked[0, 1, 2] = 2
    original_before = original.copy()
    watermarked_before = watermarked.copy()

    maps = embedding_change_visuals(original, watermarked)

    assert maps["pixel_change_mask"].shape == original.shape[:2]
    assert maps["pixel_difference_intensity"].shape == original.shape[:2]
    assert maps["pixel_difference_amplified"].shape == original.shape[:2]
    assert maps["pixel_change_mask"][0, 0] == 0
    assert maps["pixel_change_mask"][0, 1] == 255
    np.testing.assert_array_equal(original, original_before)
    np.testing.assert_array_equal(watermarked, watermarked_before)


def test_identical_images_have_empty_maps_and_mismatched_images_are_rejected():
    image = _image(32)
    maps = embedding_change_visuals(image, image.copy())

    assert not np.any(maps["pixel_change_mask"])
    assert not np.any(maps["pixel_difference_intensity"])
    assert not np.any(maps["pixel_difference_amplified"])
    with pytest.raises(ValueError, match="matching dimensions"):
        embedding_change_visuals(image, image[:-1])


def test_real_embedding_maps_are_meaningful_and_persisted(tmp_path):
    original = _image()
    original_before = original.copy()
    marked = embed_watermark(original, "0123456789abcdef", delta=WM_DELTA)
    maps = embedding_change_visuals(original, marked)

    assert marked.shape == original.shape
    assert np.count_nonzero(maps["pixel_change_mask"]) > 0
    assert np.max(maps["pixel_difference_intensity"]) > 0
    assert np.max(maps["pixel_difference_amplified"]) > 0
    np.testing.assert_array_equal(original, original_before)

    storage = LocalStorage(tmp_path / "storage")
    storage.put("source.png", b"original-image")
    storage.put("copy.png", b"watermarked-image")
    written = []
    manifest = _store_embedding_visuals(
        storage=storage,
        copy_id="copy-id",
        source_key="source.png",
        copy_key="copy.png",
        original=original,
        watermarked=marked,
        written=written,
    )

    assert manifest["threshold"] == 1
    assert manifest["amplification"] == 8
    assert set(manifest["images"]) == {
        "original",
        "watermarked",
        "pixel_change_mask",
        "pixel_difference_intensity",
        "pixel_difference_amplified",
    }
    assert len(written) == 3
    assert all(storage.get(key).startswith(b"\x89PNG") for key in written)
