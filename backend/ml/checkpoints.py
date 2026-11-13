from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

FORMAT_VERSION = 1


def sidecar_path(checkpoint: Path) -> Path:
    """Metadata lives next to the weights: hidden_active.pt -> hidden_active.pt.json"""
    return checkpoint.with_name(checkpoint.name + ".json")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    path: Path,
    *,
    model_config: dict[str, Any],
    model_state: dict[str, Any],
    optimizer_state: dict[str, Any],
    step: int,
    metrics: dict[str, Any],
    discriminator_state: dict[str, Any] | None = None,
    discriminator_optimizer_state: dict[str, Any] | None = None,
    provenance: str = "local",
    source: str = "local training",
) -> None:
    """Write weights atomically, then write a metadata sidecar with the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": FORMAT_VERSION,
        "step": step,
        "model_config": model_config,
        "model_state": model_state,
        "optimizer_state": optimizer_state,
        "discriminator_state": discriminator_state,
        "discriminator_optimizer_state": discriminator_optimizer_state,
    }
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)

    metadata = {
        "format_version": FORMAT_VERSION,
        "provenance": provenance,
        "source": source,
        "step": step,
        "model_config": model_config,
        "metrics": metrics,
        "sha256": file_sha256(path),
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }
    side = sidecar_path(path)
    side_tmp = side.with_name(side.name + ".tmp")
    side_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(side_tmp, side)


def load_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    # weights_only=True refuses arbitrary pickled objects, so loading a checkpoint cannot run code.
    return torch.load(path, map_location=device, weights_only=True)
