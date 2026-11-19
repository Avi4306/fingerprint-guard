"""AI-assisted source-image retrieval for investigation review.

The visual score helps surface likely source images. It is deliberately kept
separate from watermark attribution because visual similarity cannot identify
which recipient received or leaked an image.
"""

from __future__ import annotations

import hashlib
from typing import Any

import cv2
import numpy as np

from app.core.config import settings
from leakproof.config import RESNET_KNOWN_THRESHOLD


MODEL_NAME = "torchvision-resnet18-imagenet1k-v1"


def _get_embedder() -> Any:
    from leakproof.modules.image_matching import get_embedder, thresholds

    return get_embedder(), float(thresholds()["resnet"]["threshold"])


def _embedding(rgb: np.ndarray, embedder: Any) -> np.ndarray:
    bgr = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    vector = np.asarray(embedder.embed(bgr), dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("The visual model returned an invalid feature vector")
    return vector / norm


def _source_embedding(source: Any, rgb: np.ndarray, embedder: Any) -> np.ndarray:
    cache_dir = settings.storage_root.parent / "visual-embeddings" / "resnet18-f37072fd"
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = source.sha256 or hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()
    cache_path = cache_dir / f"{digest}.npy"
    if cache_path.is_file():
        try:
            cached = np.load(cache_path, allow_pickle=False).astype(np.float32)
            norm = float(np.linalg.norm(cached))
            if cached.ndim == 1 and norm > 0 and np.isfinite(norm):
                return cached / norm
        except (OSError, ValueError):
            pass
    vector = _embedding(rgb, embedder)
    np.save(cache_path, vector)
    return vector


def _query_regions(rgb: np.ndarray) -> list[tuple[np.ndarray, list[float]]]:
    """Whole image plus overlapping tiles, so a composite/cropped leak can match a source."""
    h, w = rgb.shape[:2]
    regions: list[tuple[np.ndarray, list[float]]] = [(rgb, [0.0, 0.0, 1.0, 1.0])]
    # Two scales balance coverage and cost. Coordinates are normalized x/y/w/h.
    for divisions, overlap in ((2, 0.12), (3, 0.08)):
        tile_w, tile_h = int(w / divisions), int(h / divisions)
        step_x = max(1, int(tile_w * (1 - overlap)))
        step_y = max(1, int(tile_h * (1 - overlap)))
        xs = list(range(0, max(1, w - tile_w + 1), step_x))
        ys = list(range(0, max(1, h - tile_h + 1), step_y))
        if not xs or xs[-1] != w - tile_w:
            xs.append(max(0, w - tile_w))
        if not ys or ys[-1] != h - tile_h:
            ys.append(max(0, h - tile_h))
        for y in sorted(set(ys)):
            for x in sorted(set(xs)):
                if min(tile_w, tile_h) < 96:
                    continue
                regions.append((rgb[y:y + tile_h, x:x + tile_w],
                                [x / w, y / h, tile_w / w, tile_h / h]))
    return regions


def rank_visual_sources(
    query_rgb: np.ndarray,
    sources: list[tuple[Any, bytes]],
    *,
    limit: int = 5,
) -> dict[str, Any]:
    """Rank registered originals by pretrained visual-feature cosine similarity."""
    if not sources:
        return {
            "status": "completed",
            "model": MODEL_NAME,
            "score_type": "cosine similarity; not a probability",
            "threshold": RESNET_KNOWN_THRESHOLD,
            "note": "Visual similarity suggests source candidates only; it does not identify a recipient or affect the verdict.",
            "matches": [],
        }
    try:
        embedder, threshold = _get_embedder()
        query_regions = [(_embedding(region, embedder), box)
                         for region, box in _query_regions(query_rgb)]
        ranked = []
        for source, source_data in sources:
            try:
                from app.utils.imaging import decode_raster

                candidate = decode_raster(source_data).rgb
                source_vector = _source_embedding(source, candidate, embedder)
                score, region = max(
                    ((float(np.dot(vector, source_vector)), box)
                     for vector, box in query_regions),
                    key=lambda item: item[0],
                )
                ranked.append({
                    "source_id": source.id,
                    "source_title": source.title,
                    "similarity": round(score, 4),
                    "selected": score >= threshold,
                    "matched_region": region,
                })
            except (ValueError, OSError):
                # A bad candidate should not prevent other sources from being ranked.
                continue

        ranked.sort(key=lambda row: row["similarity"], reverse=True)
        return {
            "status": "completed",
            "model": MODEL_NAME,
            "score_type": "cosine similarity; not a probability",
            "threshold": threshold,
            "note": "The whole image and overlapping regions are searched. Selected source candidates are geometrically aligned so watermark votes come only from overlapping pixels. Visual similarity alone does not identify a recipient.",
            "matches": ranked[:limit],
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "model": MODEL_NAME,
            "reason": f"Visual retrieval could not run: {type(exc).__name__}: {exc}",
            "matches": [],
        }
