"""
Inference wrapper that exposes the same embed/decode interface as SpreadSpectrumCodec,
so the fingerprint service can use either engine. Requires PyTorch.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from app.core.config import settings
from app.services.watermark import DecodeResult
from ml.checkpoints import load_checkpoint
from ml.device import get_device
from ml.hidden import HiddenModel, ModelConfig


class NeuralCodec:
    def __init__(self, model: HiddenModel, device: torch.device, message_bits: int) -> None:
        model.eval()
        self._model = model
        self._device = device
        self._bits = message_bits

    def _to_tensor(self, rgb: np.ndarray) -> torch.Tensor:
        arr = np.ascontiguousarray(rgb)
        x = torch.from_numpy(arr).to(device=self._device, dtype=torch.float32)
        return (x.permute(2, 0, 1) / 255.0).unsqueeze(0)

    def embed(self, rgb: np.ndarray, bits: list[int]) -> np.ndarray:
        if len(bits) != self._bits:
            raise ValueError(f"Expected {self._bits} bits, got {len(bits)}")
        x = self._to_tensor(rgb)
        message = torch.tensor(bits, dtype=torch.float32, device=self._device).unsqueeze(0)
        with torch.no_grad():
            encoded = self._model.encode(x, message)
        out = (encoded[0] * 255.0).round().clamp(0, 255).to(torch.uint8)
        return np.ascontiguousarray(out.permute(1, 2, 0).cpu().numpy())

    def decode(self, rgb: np.ndarray) -> DecodeResult:
        x = self._to_tensor(rgb)
        with torch.no_grad():
            logits = self._model.decode(x)[0]
        probs = torch.sigmoid(logits).cpu().numpy()
        confidence = np.abs(2.0 * probs - 1.0)
        return DecodeResult(
            bits=[int(p > 0.5) for p in probs],
            bit_confidence=[float(c) for c in confidence],
            confidence=float(confidence.mean()),
        )


_cache: dict[str, NeuralCodec] = {}


def load_neural_codec(path: Path | None = None) -> NeuralCodec:
    checkpoint = Path(path or settings.neural_checkpoint)
    if not checkpoint.exists():
        raise FileNotFoundError(f"Neural checkpoint not found: {checkpoint}")
    device = get_device(settings.torch_device)
    key = f"{checkpoint.resolve()}:{checkpoint.stat().st_mtime_ns}:{device}"
    if key in _cache:
        return _cache[key]

    payload = load_checkpoint(checkpoint, device)
    config = ModelConfig(**payload["model_config"])
    model = HiddenModel(config).to(device)
    model.load_state_dict(payload["model_state"])

    codec = NeuralCodec(model, device, config.message_bits)
    _cache.clear()
    _cache[key] = codec
    return codec
