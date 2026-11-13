"""
Classifies the configured neural checkpoint as untrained, local or pretrained.
Reads only the metadata sidecar and the file hash, so it does not import PyTorch.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.core.config import settings

_hash_cache: dict[tuple[str, int, int], str] = {}


@dataclass(frozen=True)
class ModelStatus:
    kind: str  # "untrained" | "local" | "pretrained"
    usable: bool
    engine: str
    checkpoint_path: str
    message_bits: int | None = None
    train_steps: int | None = None
    val_ber: float | None = None
    provenance: str | None = None
    source: str | None = None
    sha256_verified: bool = False
    notes: list[str] = field(default_factory=list)


def _sha256(path: Path) -> str:
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if key not in _hash_cache:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        _hash_cache.clear()
        _hash_cache[key] = digest.hexdigest()
    return _hash_cache[key]


def _read_sidecar(checkpoint: Path) -> dict[str, Any] | None:
    sidecar = checkpoint.with_name(checkpoint.name + ".json")
    if not sidecar.exists():
        return None
    try:
        data = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _untrained(checkpoint: Path, notes: list[str], **extra: Any) -> ModelStatus:
    return ModelStatus(
        kind="untrained",
        usable=False,
        engine=settings.watermark_engine,
        checkpoint_path=str(checkpoint),
        notes=notes,
        **extra,
    )


def get_model_status() -> ModelStatus:
    """
    - untrained: no file, no metadata, a hash mismatch, or unknown provenance.
      Random weights are never reported as trained.
    - local: trained on this installation by ml.train, with a matching hash.
    - pretrained: metadata declares pretrained provenance with a source, and the hash matches.
      The hash proves the file is unchanged. It does not prove where the weights came from.
    """
    checkpoint = Path(settings.neural_checkpoint)

    if not checkpoint.exists():
        return _untrained(
            checkpoint,
            ["No checkpoint file found. Train a model with `python -m ml.train --data <folder>`."],
        )

    meta = _read_sidecar(checkpoint)
    if meta is None:
        return _untrained(
            checkpoint,
            ["Checkpoint has no readable metadata (.json). It is treated as untrained."],
        )

    if meta.get("sha256") != _sha256(checkpoint):
        return _untrained(
            checkpoint,
            ["Checkpoint does not match its recorded SHA-256. The file may be corrupted or modified."],
        )

    model_config = meta.get("model_config") or {}
    message_bits = model_config.get("message_bits")
    metrics = meta.get("metrics") or {}
    val_ber = metrics.get("val_ber")
    provenance = meta.get("provenance")
    source = meta.get("source")
    notes: list[str] = []

    if provenance == "local":
        kind = "local"
        notes.append("Trained on this installation. Check the validation BER before relying on it.")
    elif provenance == "pretrained" and source:
        kind = "pretrained"
        notes.append(
            f"Declared pretrained (source: {source}). The hash is verified; the origin is not independently checked."
        )
    else:
        return _untrained(
            checkpoint,
            ["Metadata does not declare a known provenance (local or pretrained)."],
            message_bits=message_bits,
            sha256_verified=True,
        )

    usable = message_bits == settings.watermark_payload_bits
    if not usable:
        notes.append(
            f"The model encodes {message_bits}-bit payloads, but WATERMARK_PAYLOAD_BITS is "
            f"{settings.watermark_payload_bits}. Retrain or change the setting."
        )

    return ModelStatus(
        kind=kind,
        usable=usable,
        engine=settings.watermark_engine,
        checkpoint_path=str(checkpoint),
        message_bits=message_bits,
        train_steps=meta.get("step"),
        val_ber=val_ber,
        provenance=provenance,
        source=source,
        sha256_verified=True,
        notes=notes,
    )
