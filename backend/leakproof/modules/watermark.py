"""Invisible recipient watermark: QIM in the 8x8 block-DCT domain of the Y channel.

Design
------
* 64-bit payload (truncated HMAC fingerprint).
* Every 8x8 block carries ONE payload bit, written into three mid-low frequency
  coefficients with quantization index modulation (QIM, step `delta`).
* Blocks are assigned to payload bits through a keyed permutation, so each bit is
  repeated ~n_blocks/64 times (repetition code) and spread over the whole image.
* Extraction uses soft voting over all repeats, which is what gives robustness to
  JPEG, blur, noise and brightness/contrast changes.
* Extraction needs the image on the ORIGINAL pixel grid. Resizing is handled via
  `expected_size`; crop/rotation/screenshot need SIFT alignment (image_matching.align_to_reference).
"""
import cv2
import numpy as np
from scipy.fft import dctn, idctn
from scipy.stats import binom

from leakproof.config import (ATTRIBUTE_P_VALUE, MIN_IMAGE_SIDE, MIN_MARGIN_BITS, NOT_DETECTED_P_VALUE,
                    PAYLOAD_BITS, WATERMARK_PRESENT_COHERENCE, WM_DELTA)
from leakproof.modules.fingerprint import fingerprint_to_bits, bits_to_hex

BLOCK = 8
COEFS = [(1, 0), (0, 1), (1, 1)]   # lowest AC frequencies: survive JPEG, resize to 30%, noise and moderate blur
_PERM_SEED = 0x1EAC0F  # fixed layout key; the secret part of the system is the HMAC key


def as_bgr(image) -> np.ndarray:
    """Accept a numpy array (gray/BGR/BGRA) and return an HxWx3 uint8 BGR array."""
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def _assignment(n_blocks: int, nbits: int) -> np.ndarray:
    """Keyed mapping block index -> payload bit index (balanced)."""
    perm = np.random.default_rng(_PERM_SEED).permutation(n_blocks)
    assign = np.empty(n_blocks, dtype=np.int64)
    assign[perm] = np.arange(n_blocks) % nbits
    return assign


def _to_blocks(plane: np.ndarray):
    h, w = plane.shape[0] // BLOCK, plane.shape[1] // BLOCK
    p = plane[: h * BLOCK, : w * BLOCK]
    return p.reshape(h, BLOCK, w, BLOCK).transpose(0, 2, 1, 3), h, w


def _from_blocks(blocks: np.ndarray) -> np.ndarray:
    h, w = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(h * BLOCK, w * BLOCK)


def capacity_ok(image, nbits: int = PAYLOAD_BITS, min_repeats: int = 4) -> bool:
    h, w = np.asarray(image).shape[:2]
    return min(h, w) >= MIN_IMAGE_SIDE and (h // BLOCK) * (w // BLOCK) >= nbits * min_repeats


def embed_watermark(image, fingerprint: str, delta: float = WM_DELTA,
                    nbits: int = PAYLOAD_BITS) -> np.ndarray:
    """Embed the fingerprint (hex) into `image` (BGR uint8). Returns the watermarked image."""
    img = as_bgr(image)
    if not capacity_ok(img, nbits):
        raise ValueError(f"Image too small: need at least {MIN_IMAGE_SIDE}px per side "
                         f"and {nbits * 4} 8x8 blocks")
    bits = fingerprint_to_bits(fingerprint, nbits)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float64)
    blocks, h, w = _to_blocks(ycc[..., 0])
    coeffs = dctn(blocks, axes=(2, 3), norm="ortho")

    block_bits = bits[_assignment(h * w, nbits)].reshape(h, w).astype(np.float64)
    offset = block_bits * delta / 2.0
    for u, v in COEFS:
        c = coeffs[:, :, u, v]
        coeffs[:, :, u, v] = delta * np.round((c - offset) / delta) + offset

    ycc[: h * BLOCK, : w * BLOCK, 0] = _from_blocks(idctn(coeffs, axes=(2, 3), norm="ortho"))
    out = np.clip(np.round(ycc), 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)


def embedding_change_visuals(original, watermarked, threshold: int = 1,
                             amplification: int = 8) -> dict[str, np.ndarray]:
    """Return spatial pixel-change maps without modifying either input image.

    A pixel is white in the binary mask when any BGR channel changed by more than
    `threshold` integer intensity levels. The grayscale maps show the maximum
    per-pixel channel difference, optionally amplified for display. These maps
    describe spatial output differences; they do not locate DCT coefficients or
    imply that each changed pixel independently carries a watermark bit.
    """
    if threshold < 0:
        raise ValueError("threshold must be non-negative")
    if amplification < 1:
        raise ValueError("amplification must be at least 1")

    before = as_bgr(original)
    after = as_bgr(watermarked)
    if before.shape != after.shape:
        raise ValueError("original and watermarked images must have matching dimensions")

    difference = np.max(
        np.abs(before.astype(np.int16) - after.astype(np.int16)),
        axis=2,
    ).astype(np.uint8)

    return {
        "pixel_change_mask": np.where(difference > threshold, 255, 0).astype(np.uint8),
        "pixel_difference_intensity": difference,
        "pixel_difference_amplified": np.clip(
            difference.astype(np.uint16) * amplification,
            0,
            255,
        ).astype(np.uint8),
    }


def extract_watermark(image, delta: float = WM_DELTA, nbits: int = PAYLOAD_BITS,
                      expected_size=None, mask=None, gain_search: bool = True) -> dict:
    """Recover the payload.

    expected_size: (width, height) of the registered image; the suspicious image is
                   resized to it first (handles plain resizing).
    mask:          optional uint8 HxW array, 1 where pixels are valid (used after
                   geometric alignment so black borders do not vote).
    Returns dict(bits, hex, soft, strength, n_blocks).
      soft[i] in [-1, 1]: >0 votes for bit 0, <0 for bit 1; |soft| = vote confidence.
    """
    img = as_bgr(image)
    if expected_size is not None and (img.shape[1], img.shape[0]) != tuple(expected_size):
        interp = cv2.INTER_AREA if expected_size[0] < img.shape[1] else cv2.INTER_CUBIC
        img = cv2.resize(img, tuple(expected_size), interpolation=interp)
        if mask is not None:
            mask = cv2.resize(mask, tuple(expected_size), interpolation=cv2.INTER_NEAREST)
    if not capacity_ok(img, nbits, min_repeats=1):
        raise ValueError("Image too small for watermark extraction")

    y = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.float64)
    blocks, h, w = _to_blocks(y)
    coeffs = dctn(blocks, axes=(2, 3), norm="ortho")
    assign = _assignment(h * w, nbits)

    # Blocks that touch pure black/white carry no reliable information (clipping destroys the
    # lattice and a clipped flat block would otherwise vote "bit 0" with full confidence).
    weight = ((blocks.min(axis=(2, 3)) > 2) & (blocks.max(axis=(2, 3)) < 253)).astype(np.float64).ravel()
    if mask is not None:
        mb, _, _ = _to_blocks(mask.astype(np.float64))
        weight *= (mb.min(axis=(2, 3)) > 0).astype(np.float64).ravel()
    usable = float(weight.mean())

    votes = np.zeros(nbits)
    gains = []
    for u, v in COEFS:
        c = coeffs[:, :, u, v]
        g = estimate_gain(c, weight, assign, nbits, delta) if gain_search else 1.0
        gains.append(g)
        c = c / g
        s = _block_soft(c, delta)                                                  # in [-1, 1]
        votes += np.bincount(assign, weights=s.ravel() * weight, minlength=nbits)
    totals = np.bincount(assign, weights=weight, minlength=nbits) * len(COEFS)
    soft = np.divide(votes, totals, out=np.zeros(nbits), where=totals > 0)
    bits = (soft < 0).astype(np.uint8)
    return {"bits": bits, "hex": bits_to_hex(bits), "soft": soft,
            "strength": float(np.mean(np.abs(soft))),
            "coherence": float(np.mean(np.abs(soft - np.mean(soft)))), "n_blocks": int(h * w),
            "usable_block_fraction": usable, "gains": [float(g) for g in gains],
            "lattice_excess": lattice_excess(coeffs, weight, delta)}


def _lattice_stat(c, weight, delta) -> float:
    """Mean of cos(2*pi*c/(delta/2)) over usable blocks (1.0 = every coefficient on the lattice)."""
    wsum = weight.sum()
    if wsum <= 0:
        return 0.0
    return float((np.cos(2 * np.pi * c.ravel() / (delta / 2)) * weight).sum() / wsum)


GAIN_GRID = np.arange(0.35, 1.61, 0.025)
CONTROL_COEFS = [(3, 1), (1, 3), (3, 2)]   # similar frequencies that are NOT modified when embedding


def _block_soft(c, delta):
    d0 = np.abs(c - delta * np.round(c / delta))
    d1 = np.abs(c - (delta * np.round((c - delta / 2) / delta) + delta / 2))
    return (d1 - d0) / (delta / 2)


def estimate_gain(c, weight, assign, nbits, delta) -> float:
    """Blind synchronisation of the coefficient scale.

    Contrast changes and blur multiply a DCT coefficient by a roughly constant factor g.
    We choose the g that makes the per-bit votes most coherent (mean centred |vote| over the 64 bits).
    This never looks at any candidate fingerprint. g=1 is kept unless the gain is clear.
    """
    cw = weight.sum()
    if cw < 50:
        return 1.0
    flat = c.ravel()
    tot = np.bincount(assign, weights=weight, minlength=nbits)
    ok = tot > 0

    def coherence(g):
        v = np.bincount(assign, weights=_block_soft(flat / g, delta) * weight, minlength=nbits)
        r = v[ok] / tot[ok]
        return float(np.mean(np.abs(r - np.mean(r))))     # centred: a one-sided collapse scores ~0

    base = coherence(1.0)
    scores = np.array([coherence(g) for g in GAIN_GRID])
    best = int(np.argmax(scores))
    if scores[best] > base * 1.4 and scores[best] - base > 0.12:
        return float(GAIN_GRID[best])
    return 1.0


def lattice_excess(coeffs, weight, delta) -> float:
    """Lattice concentration of the marked coefficients minus that of unmarked control coefficients.
    Smooth images score high on both (coefficients near 0), so the difference is what indicates
    that *some* QIM watermark is present, independent of its payload."""
    marked = np.mean([_lattice_stat(coeffs[:, :, u, v], weight, delta) for u, v in COEFS])
    control = np.mean([_lattice_stat(coeffs[:, :, u, v], weight, delta) for u, v in CONTROL_COEFS])
    return float(marked - control)


# ---- comparison and decision logic -------------------------------------------
def bit_recovery_accuracy(bits_a, bits_b) -> float:
    a, b = np.asarray(bits_a), np.asarray(bits_b)
    return float(np.mean(a == b) * 100.0)


def rank_candidates(extracted_bits, candidates: dict, nbits: int = PAYLOAD_BITS) -> list:
    """candidates: {recipient_id: fingerprint_hex}. Returns list sorted best-first."""
    ranked = []
    for rid, fp in candidates.items():
        ref = fingerprint_to_bits(fp, nbits)
        matched = int(np.sum(np.asarray(extracted_bits) == ref))
        p = float(binom.sf(matched - 1, nbits, 0.5))   # P(>= matched by chance)
        ranked.append({"recipient_id": rid, "matched_bits": matched, "total_bits": nbits,
                       "bra": matched / nbits * 100.0, "p_value": p})
    ranked.sort(key=lambda r: (-r["matched_bits"], r["recipient_id"]))
    return ranked


def decide(ranked: list, n_attempts: int = 1, coherence: float = None) -> dict:
    """Turn a ranked candidate list into one of the verdicts from the project plan.

    n_attempts: how many extraction variants were tried (direct, aligned...). The p-value is
                Bonferroni-corrected for candidates x attempts, so trying more variants can not
                manufacture an attribution.
    coherence:  vote coherence of the extraction (watermark-of-some-kind-present indicator).
    """
    if not ranked:
        return {"status": "UNKNOWN_IMAGE", "recipient_id": None, "bra": 0.0, "p_value": 1.0,
                "margin": 0, "message": "No registered recipients to compare against."}
    n = len(ranked)
    best = ranked[0]
    tests = n * max(1, n_attempts)
    p_adj = min(1.0, best["p_value"] * tests)                  # Bonferroni
    margin = best["matched_bits"] - (ranked[1]["matched_bits"] if n > 1 else best["total_bits"] // 2)
    out = {"recipient_id": best["recipient_id"], "bra": best["bra"], "p_value": p_adj,
           "margin": int(margin), "matched_bits": best["matched_bits"], "total_bits": best["total_bits"],
           "coherence": coherence}
    if p_adj > NOT_DETECTED_P_VALUE:
        if coherence is not None and coherence >= WATERMARK_PRESENT_COHERENCE:
            out.update(status="INCONCLUSIVE", recipient_id=None,
                       message="A watermark appears to be present, but it does not match any registered "
                               "recipient (unregistered recipient, different key, or heavy damage).")
        else:
            out.update(status="NOT_DETECTED", recipient_id=None,
                       message="No watermark detected (recovered bits are consistent with chance).")
    elif p_adj <= ATTRIBUTE_P_VALUE and margin >= MIN_MARGIN_BITS:   # a clear winner over the runner-up
        out.update(status="ATTRIBUTED",
                   message=f"Fingerprint matches the copy issued to '{best['recipient_id']}'.")
    elif n > 1 and ranked[1]["p_value"] * tests <= ATTRIBUTE_P_VALUE:
        tied = [r["recipient_id"] for r in ranked if r["p_value"] * tests <= ATTRIBUTE_P_VALUE]
        out.update(status="AMBIGUOUS", recipient_id=None, candidates=tied,
                   message=f"Two or more recipients match equally well ({', '.join(tied[:5])}); none is named.")
    else:
        out.update(status="INCONCLUSIVE", recipient_id=None,
                   message="Watermark partly recovered; evidence is too weak to attribute a recipient.")
    return out


def psnr(a, b) -> float:
    a, b = as_bgr(a).astype(np.float64), as_bgr(b).astype(np.float64)
    mse = np.mean((a - b) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))
