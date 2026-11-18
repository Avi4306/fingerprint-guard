import hashlib
import json
from types import SimpleNamespace

import numpy as np

from app.services import leak_detection
from app.services.leak_detection import NOT_EVALUABLE


class _Storage:
    def __init__(self, values):
        self.values = values

    def get(self, key):
        return self.values[key]


def _source(sha256):
    return SimpleNamespace(
        id="source-id",
        title="Registered source",
        sha256=sha256,
        storage_key="source",
        width=32,
        height=32,
    )


def _copy(data, *, copy_hash=None):
    return SimpleNamespace(
        id="copy-id",
        recipient_id="recipient-id",
        storage_key="copy",
        payload_bits="0101",
        issuance_record={
            "copy_hash": copy_hash or hashlib.sha256(data).hexdigest(),
            "watermark_params": {"delta": 10},
        },
    )


def test_tampered_copy_is_rejected_before_watermark_extraction(monkeypatch):
    source_data = b"source"
    actual_copy = b"tampered copy"
    copy = _copy(b"signed copy")
    source = _source(hashlib.sha256(source_data).hexdigest())
    monkeypatch.setattr(leak_detection, "_valid_issuance", lambda *_: (True, "valid"))

    evidence = leak_detection._evaluate_source(
        source,
        [copy],
        None,
        _Storage({"source": source_data, "copy": actual_copy}),
    )

    assert evidence.outcome == NOT_EVALUABLE
    assert any("copy hash does not match" in note for note in evidence.notes)


def test_tampered_source_is_rejected_before_extraction(monkeypatch):
    source_data = b"tampered source"
    copy_data = b"signed copy"
    source = _source("incorrect-recorded-hash")
    copy = _copy(copy_data)
    monkeypatch.setattr(leak_detection, "_valid_issuance", lambda *_: (True, "valid"))

    evidence = leak_detection._evaluate_source(
        source,
        [copy],
        None,
        _Storage({"source": source_data, "copy": copy_data}),
    )

    assert evidence.outcome == NOT_EVALUABLE
    assert any("source hash does not match" in note for note in evidence.notes)


def test_investigation_json_normalization_handles_non_finite_metrics():
    normalized = leak_detection._json_safe({
        "psnr": float("inf"),
        "negative": -float("inf"),
        "invalid": np.float64("nan"),
        "finite": np.float64(1.25),
    })

    assert normalized == {
        "psnr": "Infinity",
        "negative": "-Infinity",
        "invalid": None,
        "finite": 1.25,
    }
    json.dumps(normalized, allow_nan=False)
