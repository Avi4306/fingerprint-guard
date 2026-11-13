"""
Keyed additive spread-spectrum watermark in the spatial domain (the "spread" engine).

Embedding
  The payload is spread over the flattened samples of the image. Each payload
  bit is assigned several contiguous "groups" (repetitions). Each group gets a
  keyed pseudo-random +/-1 chip sequence, scaled by the strength and the bit's
  sign, and added to the samples.

Decoding (blind)
  The decoder computes a 3x3 high-pass residual of the suspect image. This
  suppresses most natural image content. It then correlates each group with its
  chip sequence and sums the repetitions for each bit.

Limitations
  - Lossless only. JPEG, WebP, resizing and cropping break decoding.
  - Geometry-changing attacks cannot be followed by this layout.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass

import numpy as np

MIN_CHIPS_PER_GROUP = 64
# Expected correlation gain of the 3x3 high-pass residual on a white chip pattern: 1 - 1/9.
RESIDUAL_GAIN = 8.0 / 9.0


class WatermarkCapacityError(ValueError):
    """The image is too small to carry the requested payload."""


@dataclass(frozen=True)
class CodecParams:
    payload_bits: int = 64
    strength: float = 3.0
    max_repetitions: int = 4


@dataclass(frozen=True)
class DecodeResult:
    bits: list[int]
    bit_confidence: list[float]
    confidence: float


def highpass_residual(rgb: np.ndarray) -> np.ndarray:
    """Return image minus its 3x3 local mean, per channel, as float32."""
    x = rgb.astype(np.float32)
    h, w = x.shape[:2]
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    neighborhood = np.zeros_like(x)
    for dy in range(3):
        for dx in range(3):
            neighborhood += padded[dy : dy + h, dx : dx + w]
    return x - neighborhood / 9.0


class SpreadSpectrumCodec:
    def __init__(self, key: bytes, params: CodecParams) -> None:
        if len(key) < 16:
            raise ValueError("Watermark key must be at least 16 bytes")
        if not 8 <= params.payload_bits <= 256:
            raise ValueError("payload_bits must be between 8 and 256")
        if params.strength <= 0:
            raise ValueError("strength must be positive")
        self._key = key
        self._params = params

    def _seed(self, label: str) -> int:
        digest = hmac.new(self._key, label.encode("utf-8"), hashlib.sha256).digest()
        return int.from_bytes(digest[:8], "big")

    def _layout(self, n_samples: int) -> tuple[int, int]:
        """Return (repetitions, chips_per_group) for an image with n_samples values."""
        n = self._params.payload_bits
        reps = min(self._params.max_repetitions, n_samples // (n * MIN_CHIPS_PER_GROUP))
        if reps < 1:
            raise WatermarkCapacityError(
                f"Image is too small to carry a {n}-bit fingerprint reliably"
            )
        groups = n * reps
        chips = n_samples // groups
        return reps, chips

    def _chips(self, group: int, length: int) -> np.ndarray:
        rng = np.random.default_rng(self._seed(f"chips:{group}"))
        values = rng.integers(0, 2, size=length, dtype=np.int8) * 2 - 1
        return values.astype(np.float32)

    def embed(self, rgb: np.ndarray, bits: list[int]) -> np.ndarray:
        """Return a watermarked copy of rgb (H, W, 3) uint8. The input is not modified."""
        n = self._params.payload_bits
        if len(bits) != n:
            raise ValueError(f"Expected {n} bits, got {len(bits)}")

        flat = rgb.reshape(-1).astype(np.float32)
        reps, chips = self._layout(flat.size)

        for group in range(n * reps):
            sign = 1.0 if bits[group % n] else -1.0
            start = group * chips
            flat[start : start + chips] += self._params.strength * sign * self._chips(group, chips)

        marked = np.clip(np.rint(flat), 0, 255).astype(np.uint8)
        return marked.reshape(rgb.shape)

    def decode(self, rgb: np.ndarray) -> DecodeResult:
        """Blind decode. Does not need the original image."""
        n = self._params.payload_bits
        residual = highpass_residual(rgb).reshape(-1)
        reps, chips = self._layout(residual.size)

        scores = np.zeros(n, dtype=np.float64)
        for group in range(n * reps):
            segment = residual[group * chips : (group + 1) * chips]
            chip_seq = self._chips(group, chips)
            correlation = float(np.dot(segment - segment.mean(), chip_seq)) / chips
            scores[group % n] += correlation

        expected = reps * self._params.strength * RESIDUAL_GAIN
        bits = [1 if s > 0 else 0 for s in scores]
        bit_confidence = [min(1.0, abs(float(s)) / expected) for s in scores]
        overall = float(np.mean(bit_confidence))
        return DecodeResult(bits=bits, bit_confidence=bit_confidence, confidence=overall)


def derive_source_key(master: bytes, source_id: str) -> bytes:
    """Per-image key, so each source image has an independent watermark pattern."""
    return hmac.new(master, f"source:{source_id}".encode("utf-8"), hashlib.sha256).digest()
