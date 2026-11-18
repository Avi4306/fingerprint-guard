"""Use the original LeakProof pixel, SIFT/RANSAC, and optional ResNet matchers."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.utils.imaging import decode_raster
from leakproof.modules.image_matching import find_matches, resnet_available, thresholds


MODEL_NAME = "torchvision-resnet18-imagenet1k-v1"
_SCORE_DESCRIPTIONS = {
    "pixel": "64x64 grayscale normalized cross-correlation",
    "sift": "SIFT ratio-test matches verified by RANSAC homography inliers",
    "resnet": "ResNet18 cosine similarity; not a probability",
}


def _result_row(row: dict[str, Any], source_titles: dict[str, str]) -> dict[str, Any]:
    known = bool(row["known"])
    result = {
        "source_id": row["image_id"],
        "source_title": source_titles[row["image_id"]],
        "similarity": float(row["score"]),
        "known": known,
        "selected": known,
    }
    if "inliers" in row:
        result["inliers"] = int(row["inliers"])
    return result


def rank_visual_sources(
    query_rgb: np.ndarray,
    sources: list[tuple[Any, bytes]],
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    """Rank image candidates with the legacy LeakProof matchers, independently."""
    settings = thresholds()
    if not sources:
        return {
            "status": "completed",
            "model": MODEL_NAME,
            "primary_method": None,
            "methods": {},
            "thresholds": {name: item["threshold"] for name, item in settings.items()},
            "threshold_calibrated": {
                name: item["calibrated"] for name, item in settings.items()
            },
            "score_types": _SCORE_DESCRIPTIONS,
            "matches": [],
            "reason": "No registered source images with valid copies were available.",
        }

    source_titles: dict[str, str] = {}
    source_paths: dict[str, str] = {}
    method_errors: dict[str, str] = {}

    with tempfile.TemporaryDirectory(prefix="fingerprint-matching-") as temp_dir:
        for index, (source, source_data) in enumerate(sources):
            try:
                raster = decode_raster(source_data)
                bgr = cv2.cvtColor(raster.rgb, cv2.COLOR_RGB2BGR)
                path = Path(temp_dir) / f"source-{index}.png"
                if not cv2.imwrite(str(path), bgr):
                    raise OSError("Could not materialize registered source image")
            except (OSError, ValueError, cv2.error) as exc:
                method_errors[source.id] = (
                    f"Registered source image could not be decoded: {exc}"
                )
                continue
            source_titles[source.id] = source.title
            source_paths[source.id] = str(path)

        query_bgr = cv2.cvtColor(
            np.ascontiguousarray(query_rgb),
            cv2.COLOR_RGB2BGR,
        )
        methods = {}
        available_methods = ["pixel", "sift"]
        if resnet_available():
            available_methods.append("resnet")
        else:
            method_errors["resnet"] = "ResNet18 weights or runtime are unavailable."

        for method in available_methods:
            try:
                rows = find_matches(
                    query_bgr,
                    source_paths,
                    top_k=limit if limit is not None else len(source_paths),
                    method=method,
                )
            except Exception as exc:
                method_errors[method] = (
                    f"{method.upper()} matching failed: {type(exc).__name__}: {exc}"
                )
                continue
            methods[method] = [
                _result_row(row, source_titles)
                for row in rows
            ]

    primary_method = next(
        (name for name in ("resnet", "sift", "pixel") if name in methods),
        None,
    )
    status = (
        "unavailable"
        if not methods
        else "partial"
        if method_errors
        else "completed"
    )
    return {
        "status": status,
        "model": MODEL_NAME,
        "primary_method": primary_method,
        "methods": methods,
        "thresholds": {
            name: item["threshold"]
            for name, item in settings.items()
        },
        "threshold_calibrated": {
            name: item["calibrated"]
            for name, item in settings.items()
        },
        "score_types": _SCORE_DESCRIPTIONS,
        "matches": methods.get(primary_method, []) if primary_method else [],
        "errors": method_errors,
        "note": (
            "Pixel and visual-feature similarity rank source candidates; they do not prove origin. "
            "SIFT uses RANSAC-verified geometric inliers. Watermark and issuance evidence are evaluated separately."
        ),
    }
