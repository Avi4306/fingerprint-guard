"""
Robustness testing.

Each attack runs on a stored copy whose payload is known. Codec attacks (JPEG, WebP)
use Pillow's real encoders. The test decodes the attacked image with the active engine
and compares the result with the ground-truth payload.

Attacks that change geometry (resize-only, crop) are decoded at their new size. The
spread decoder cannot follow a changed layout, so those results are expected to be poor.
"""

from __future__ import annotations

import io
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from app.utils.metrics import psnr

AttackFn = Callable[[np.ndarray, float, np.random.Generator], np.ndarray]


# ---------- Image helpers ----------

def _to_pil(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(rgb), mode="RGB")


def _to_arr(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGB"), dtype=np.uint8)


def _codec_roundtrip(rgb: np.ndarray, fmt: str, quality: float, **kwargs: Any) -> np.ndarray:
    buf = io.BytesIO()
    _to_pil(rgb).save(buf, format=fmt, quality=int(round(quality)), **kwargs)
    buf.seek(0)
    with Image.open(buf) as img:
        return _to_arr(img)


# ---------- Attacks ----------

def attack_jpeg(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    return _codec_roundtrip(rgb, "JPEG", level)


def attack_webp(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    return _codec_roundtrip(rgb, "WEBP", level, method=4)


def attack_resize_restore(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    h, w = rgb.shape[:2]
    small = _to_pil(rgb).resize(
        (max(8, round(w * level)), max(8, round(h * level))), Image.Resampling.BICUBIC
    )
    return _to_arr(small.resize((w, h), Image.Resampling.BICUBIC))


def attack_resize(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    h, w = rgb.shape[:2]
    small = _to_pil(rgb).resize(
        (max(8, round(w * level)), max(8, round(h * level))), Image.Resampling.LANCZOS
    )
    return _to_arr(small)


def attack_crop(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    h, w = rgb.shape[:2]
    ch, cw = max(8, round(h * level)), max(8, round(w * level))
    top = int(rng.integers(0, h - ch + 1))
    left = int(rng.integers(0, w - cw + 1))
    return np.ascontiguousarray(rgb[top : top + ch, left : left + cw])


def attack_blur(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    return _to_arr(_to_pil(rgb).filter(ImageFilter.GaussianBlur(radius=level)))


def attack_noise(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    noisy = rgb.astype(np.float32) + rng.normal(0.0, level, size=rgb.shape)
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def attack_color(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    gain = 1.0 + rng.uniform(-level, level, size=3)
    bias = rng.uniform(-level * 64.0, level * 64.0, size=3)
    out = rgb.astype(np.float32) * gain + bias
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def attack_sharpen(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    sharpened = _to_pil(rgb).filter(
        ImageFilter.UnsharpMask(radius=2, percent=int(round(level * 100)), threshold=0)
    )
    return _to_arr(sharpened)


def attack_rotate(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    sign = 1.0 if rng.random() < 0.5 else -1.0
    rotated = _to_pil(rgb).rotate(
        sign * level, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(0, 0, 0)
    )
    return _to_arr(rotated)


def _perspective_coeffs(output_pts: Sequence[tuple[float, float]], input_pts: Sequence[tuple[float, float]]) -> list[float]:
    """
    PIL's PERSPECTIVE transform maps each output pixel (x, y) to the input position
    ((a x + b y + c) / (g x + h y + 1), (d x + e y + f) / (g x + h y + 1)).
    Solve for the eight coefficients from four point correspondences.
    """
    rows: list[list[float]] = []
    rhs: list[float] = []
    for (x, y), (u, v) in zip(output_pts, input_pts):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rhs.append(u)
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.append(v)
    return np.linalg.solve(np.array(rows, dtype=np.float64), np.array(rhs, dtype=np.float64)).tolist()


def attack_perspective(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    h, w = rgb.shape[:2]
    output_pts = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
    jitter = rng.uniform(-level, level, size=(4, 2)) * np.array([w, h], dtype=np.float64)
    input_pts = [(x + dx, y + dy) for (x, y), (dx, dy) in zip(output_pts, jitter)]
    coeffs = _perspective_coeffs(output_pts, input_pts)
    warped = _to_pil(rgb).transform(
        (w, h), Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BILINEAR, fillcolor=(0, 0, 0)
    )
    return _to_arr(warped)


def attack_screenshot(rgb: np.ndarray, level: float, rng: np.random.Generator) -> np.ndarray:
    """Approximate a photographed or captured display: color drift, softening, rescale, sensor noise."""
    out = attack_color(rgb, 0.1 * level, rng)
    out = _to_arr(_to_pil(out).filter(ImageFilter.GaussianBlur(radius=0.3 + 0.5 * level)))
    h, w = out.shape[:2]
    scale = 1.0 - 0.3 * level
    small = _to_pil(out).resize(
        (max(8, round(w * scale)), max(8, round(h * scale))), Image.Resampling.BILINEAR
    )
    out = _to_arr(small.resize((w, h), Image.Resampling.BILINEAR))
    return attack_noise(out, 1.0 + 4.0 * level, rng)


@dataclass(frozen=True)
class AttackSpec:
    name: str
    label: str
    description: str
    level_unit: str
    levels: tuple[float, ...]
    geometry_preserved: bool
    apply: AttackFn


ATTACKS: dict[str, AttackSpec] = {
    spec.name: spec
    for spec in [
        AttackSpec("jpeg", "JPEG compression", "Re-encode as JPEG at the given quality.", "quality", (90.0, 70.0, 50.0, 30.0), True, attack_jpeg),
        AttackSpec("webp", "WebP compression", "Re-encode as lossy WebP at the given quality.", "quality", (90.0, 70.0, 50.0, 30.0), True, attack_webp),
        AttackSpec("resize_restore", "Resize and restore", "Downscale to a fraction of the size, then upscale back to the original dimensions.", "scale", (0.9, 0.75, 0.5), True, attack_resize_restore),
        AttackSpec("resize", "Resize only", "Downscale and deliver the smaller image. The decoder sees new dimensions.", "scale", (0.9, 0.75, 0.5), False, attack_resize),
        AttackSpec("crop", "Random crop", "Keep a random window covering the given fraction of each side.", "keep fraction", (0.9, 0.75, 0.5), False, attack_crop),
        AttackSpec("blur", "Gaussian blur", "Blur with the given standard deviation in pixels.", "sigma", (0.5, 1.0, 2.0), True, attack_blur),
        AttackSpec("noise", "Gaussian noise", "Add per-pixel noise with the given standard deviation in intensity levels.", "std", (2.0, 5.0, 10.0), True, attack_noise),
        AttackSpec("color", "Color shift", "Random per-channel gain and offset, scaled by the magnitude.", "magnitude", (0.05, 0.1, 0.2), True, attack_color),
        AttackSpec("sharpen", "Sharpening", "Unsharp mask with the given amount.", "amount", (0.5, 1.0, 2.0), True, attack_sharpen),
        AttackSpec("rotate", "Rotation", "Rotate by a random sign times the given angle. Corners are filled black.", "degrees", (1.0, 5.0, 15.0), True, attack_rotate),
        AttackSpec("perspective", "Perspective warp", "Jitter the four corners by up to the given fraction of the image size.", "corner jitter", (0.02, 0.05, 0.1), True, attack_perspective),
        AttackSpec("screenshot", "Screenshot simulation", "Color drift, softening, slight rescale and sensor noise, scaled by strength.", "strength", (0.25, 0.5, 1.0), True, attack_screenshot),
    ]
}

_ATTACK_INDEX = {name: i for i, name in enumerate(ATTACKS)}


# ---------- Scoring ----------

@dataclass(frozen=True)
class Score:
    ber: float
    confidence: float
    detected: bool
    exact: bool
    failed: bool


@dataclass(frozen=True)
class Trial:
    score: Score
    psnr_db: float | None
    runtime_ms: float


def bits_of(payload: str) -> list[int]:
    return [1 if ch == "1" else 0 for ch in payload]


def score_payload(codec: Any, rgb: np.ndarray, target_bits: list[int], threshold: float) -> Score:
    """Decode rgb and compare it with the target payload. Decode failures count as worst case."""
    try:
        decoded = codec.decode(rgb)
    except ValueError:
        # Includes WatermarkCapacityError, raised when the image is too small for the layout.
        return Score(ber=0.5, confidence=0.0, detected=False, exact=False, failed=True)

    errors = sum(1 for a, b in zip(target_bits, decoded.bits) if a != b)
    ber = errors / len(target_bits)
    return Score(
        ber=ber,
        confidence=float(decoded.confidence),
        detected=ber <= threshold,
        exact=errors == 0,
        failed=False,
    )


def _run_trial(
    spec: AttackSpec,
    codec: Any,
    marked: np.ndarray,
    target: list[int],
    level: float,
    rng: np.random.Generator,
    threshold: float,
) -> Trial:
    started = perf_counter()
    attacked = spec.apply(marked, level, rng)
    score = score_payload(codec, attacked, target, threshold)
    elapsed_ms = (perf_counter() - started) * 1000.0

    quality: float | None = None
    if attacked.shape == marked.shape:
        value = psnr(marked, attacked)
        quality = value if math.isfinite(value) else None
    return Trial(score=score, psnr_db=quality, runtime_ms=elapsed_ms)


def _aggregate(spec: AttackSpec, level: float, runs: list[Trial]) -> dict[str, Any]:
    n = len(runs)
    qualities = [r.psnr_db for r in runs if r.psnr_db is not None]
    return {
        "level": float(level),
        "label": f"{level:g} {spec.level_unit}",
        "trials": n,
        "mean_ber": float(np.mean([r.score.ber for r in runs])),
        "recovery_rate": sum(r.score.exact for r in runs) / n,
        "detection_rate": sum(r.score.detected for r in runs) / n,
        "mean_confidence": float(np.mean([r.score.confidence for r in runs])),
        "mean_psnr_db": float(np.mean(qualities)) if qualities else None,
        "mean_runtime_ms": float(np.mean([r.runtime_ms for r in runs])),
        "errors": sum(r.score.failed for r in runs),
    }


def run_suite(
    *,
    codec: Any,
    marked: np.ndarray,
    payload: str,
    original: np.ndarray,
    other_rgbs: list[np.ndarray],
    attack_names: list[str],
    trials: int,
    threshold: float,
    seed: int,
) -> dict[str, Any]:
    """
    Run each named attack at each of its levels, `trials` times per level.
    Randomness is seeded per (seed, attack, level, trial), so reruns are reproducible.
    """
    target = bits_of(payload)

    baseline = score_payload(codec, marked, target, threshold)
    unmarked = score_payload(codec, original, target, threshold)
    other_scores = [score_payload(codec, rgb, target, threshold) for rgb in other_rgbs]

    all_trials: list[Trial] = []
    attack_results: list[dict[str, Any]] = []

    for name in attack_names:
        spec = ATTACKS[name]
        a_idx = _ATTACK_INDEX[name]
        level_results: list[dict[str, Any]] = []

        for l_idx, level in enumerate(spec.levels):
            runs: list[Trial] = []
            for t in range(trials):
                rng = np.random.default_rng([seed, a_idx, l_idx, t])
                runs.append(_run_trial(spec, codec, marked, target, level, rng, threshold))
            all_trials.extend(runs)
            level_results.append(_aggregate(spec, level, runs))

        attack_results.append(
            {
                "name": spec.name,
                "label": spec.label,
                "geometry_preserved": spec.geometry_preserved,
                "levels": level_results,
            }
        )

    n = len(all_trials)
    attributed = [s.detected for s in other_scores]
    return {
        "baseline_ber": baseline.ber,
        "baseline_detected": baseline.detected,
        "unmarked_original_ber": unmarked.ber,
        "false_positive": unmarked.detected,
        "false_attribution_rate": (sum(attributed) / len(attributed)) if attributed else None,
        "other_copies_tested": len(other_scores),
        "overall_recovery_rate": (sum(t.score.exact for t in all_trials) / n) if n else 0.0,
        "overall_detection_rate": (sum(t.score.detected for t in all_trials) / n) if n else 0.0,
        "mean_ber": float(np.mean([t.score.ber for t in all_trials])) if n else 0.0,
        "attacks": attack_results,
    }


# ---------- Collusion ----------

def combine_copies(rgbs: Sequence[np.ndarray], mode: str, seed: int) -> np.ndarray:
    """
    Simulate colluders combining their copies.
      average: pixel-wise mean of all copies.
      random:  each pixel is copied from a randomly chosen colluder.
    """
    if len(rgbs) < 2:
        raise ValueError("At least two copies are required for collusion")
    stack = np.stack([r.astype(np.float32) for r in rgbs])  # (k, H, W, 3)

    if mode == "average":
        combined = stack.mean(axis=0)
    elif mode == "random":
        rng = np.random.default_rng(seed)
        choice = rng.integers(0, stack.shape[0], size=(1,) + stack.shape[1:])
        combined = np.take_along_axis(stack, choice, axis=0)[0]
    else:
        raise ValueError(f"Unknown collusion mode: {mode}")

    return np.clip(np.rint(combined), 0, 255).astype(np.uint8)


def score_colluders(
    codec: Any,
    combined: np.ndarray,
    targets: Sequence[tuple[str, str, str]],
    threshold: float,
) -> list[dict[str, Any]]:
    """
    targets: (copy_id, recipient_reference, payload) for each colluder.
    Decodes the combined image once and compares it with every colluder's payload.
    """
    decoded = codec.decode(combined)
    results: list[dict[str, Any]] = []
    for copy_id, reference, payload in targets:
        target = bits_of(payload)
        errors = sum(1 for a, b in zip(target, decoded.bits) if a != b)
        ber = errors / len(target)
        results.append(
            {
                "copy_id": copy_id,
                "recipient_reference": reference,
                "ber": ber,
                "confidence": float(decoded.confidence),
                "detected": ber <= threshold,
            }
        )
    return results
