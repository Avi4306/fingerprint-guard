from io import BytesIO
from types import SimpleNamespace

import numpy as np
from PIL import Image

from app.services import visual_retrieval
from app.services.leak_detection import _selected_visual_source_ids


def _png():
    image = Image.fromarray(np.full((32, 48, 3), 127, dtype=np.uint8))
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    return encoded.getvalue()


def test_all_visual_matchers_run_and_secondary_match_selects_source(tmp_path, monkeypatch):
    source = SimpleNamespace(id="source-1", title="Registered image")
    called = []

    def fake_find_matches(_query, sources, top_k, method):
        assert top_k == 1
        assert list(sources) == ["source-1"]
        called.append(method)
        if method == "sift":
            return [{
                "image_id": "source-1",
                "score": 0.2,
                "inliers": 21,
                "known": True,
            }]
        return [{
            "image_id": "source-1",
            "score": 0.8 if method == "resnet" else 0.4,
            "known": False,
        }]

    monkeypatch.setattr(visual_retrieval, "find_matches", fake_find_matches)
    monkeypatch.setattr(visual_retrieval, "resnet_available", lambda: True)

    result = visual_retrieval.rank_visual_sources(
        np.full((32, 48, 3), 127, dtype=np.uint8),
        [(source, _png())],
    )

    assert set(called) == {"pixel", "sift", "resnet"}
    assert result["status"] == "completed"
    assert result["primary_method"] == "resnet"
    assert result["methods"]["sift"][0]["inliers"] == 21
    assert _selected_visual_source_ids(result) == {"source-1"}
    assert result["threshold_calibrated"]["pixel"] is False


def test_visual_matching_failures_are_reported_without_discarding_other_methods(
    monkeypatch,
):
    source = SimpleNamespace(id="source-1", title="Registered image")

    def fake_find_matches(_query, _sources, top_k, method):
        assert top_k == 1
        if method == "sift":
            raise RuntimeError("matcher failed")
        return []

    monkeypatch.setattr(visual_retrieval, "find_matches", fake_find_matches)
    monkeypatch.setattr(visual_retrieval, "resnet_available", lambda: False)

    result = visual_retrieval.rank_visual_sources(
        np.full((32, 48, 3), 127, dtype=np.uint8),
        [(source, _png())],
    )

    assert result["status"] == "partial"
    assert "pixel" in result["methods"]
    assert "sift" not in result["methods"]
    assert "sift" in result["errors"]
    assert "resnet" in result["errors"]
