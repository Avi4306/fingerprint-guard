from __future__ import annotations

import hashlib
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import cv2

from app.database.models import FingerprintCopy, Investigation, SourceImage
from app.database.session import Session
from app.services.leak_detection import _valid_issuance
from app.services.storage import StorageBackend
from app.utils.imaging import decode_raster
from leakproof.modules import image_forensics, report
from leakproof.modules.watermark import embedding_change_visuals
from leakproof.modules.visuals import four_panel

_VISUAL_NAMES = (
    "original",
    "issued",
    "suspicious",
    "annotated",
    "reconstruction",
    "four_panel",
    "heatmap_diff",
    "heatmap_ssim",
    "softness_map",
    "alignment_overlay",
    "watermark_residual",
    "pixel_change_mask",
    "pixel_difference_intensity",
    "pixel_difference_amplified",
)

_EMBEDDING_LABELS = {
    "original": "Registered original",
    "watermarked": "Issued watermarked copy",
    "pixel_change_mask": "Binary pixel-change mask",
    "pixel_difference_intensity": "Grayscale difference intensity",
    "pixel_difference_amplified": "Amplified grayscale difference",
}
_EMBEDDING_NOTE = (
    "These are spatial pixel differences between the actual registered original and issued copy. "
    "The mask marks a pixel white when any channel differs by more than one 8-bit intensity level. "
    "The grayscale maps use the maximum absolute channel difference; the amplified map multiplies it "
    "by eight. DCT-QIM embeds data in block-DCT coefficients, so this visualization does not reveal "
    "those coefficients or prove each changed pixel independently carries a watermark bit."
)


def _materialize(
    storage: StorageBackend,
    key: str | None,
    directory: Path,
    name: str,
) -> Path | None:
    if not key:
        return None
    try:
        data = storage.get(key)
    except FileNotFoundError:
        return None
    path = directory / f"{name}.png"
    path.write_bytes(data)
    return path


def _image_hash(storage: StorageBackend, key: str | None) -> str | None:
    if not key:
        return None
    try:
        data = storage.get(key)
    except FileNotFoundError:
        return None
    return hashlib.sha256(data).hexdigest()


def _embedding_images(
    *,
    investigation: Investigation,
    copy: FingerprintCopy | None,
    source: SourceImage | None,
    storage: StorageBackend,
    directory: Path,
    visual_entries: dict,
    db: Session,
) -> dict:
    if copy is None or source is None or not copy.storage_key or not source.storage_key:
        return {
            "threshold": 1,
            "amplification": 8,
            "note": _EMBEDDING_NOTE,
            "images": {},
            "missing_images": list(_EMBEDDING_LABELS),
        }

    original_path = _materialize(storage, source.storage_key, directory, "embedding-original")
    marked_path = _materialize(storage, copy.storage_key, directory, "embedding-watermarked")
    image_paths = {}
    if original_path:
        image_paths["original"] = str(original_path)
    if marked_path:
        image_paths["watermarked"] = str(marked_path)

    manifest = (
        copy.issuance_record.get("embedding_visuals", {})
        if isinstance(copy.issuance_record, dict)
        else {}
    )
    manifest_images = manifest.get("images", {}) if isinstance(manifest, dict) else {}
    missing = []
    for name in (
        "pixel_change_mask",
        "pixel_difference_intensity",
        "pixel_difference_amplified",
    ):
        existing = visual_entries.get(name)
        key = existing.get("storage_key") if isinstance(existing, dict) else None
        key = key or manifest_images.get(name)
        path = _materialize(storage, key, directory, f"embedding-{name}")
        if path:
            image_paths[name] = str(path)
        else:
            missing.append(name)

    if missing and original_path and marked_path:
        original_rgb = decode_raster(storage.get(source.storage_key)).rgb
        marked_rgb = decode_raster(storage.get(copy.storage_key)).rgb
        original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
        marked_bgr = cv2.cvtColor(marked_rgb, cv2.COLOR_RGB2BGR)
        try:
            maps = embedding_change_visuals(original_bgr, marked_bgr)
        except ValueError:
            maps = {}
        if maps:
            images = dict(visual_entries)
            for name in missing:
                ok, buffer = cv2.imencode(".png", maps[name])
                if not ok:
                    raise RuntimeError(f"Could not encode embedding visualization: {name}")
                key = f"investigations/{investigation.id}/visuals/{name}.png"
                storage.put(key, buffer.tobytes())
                images[name] = {"storage_key": key}
                path = directory / f"embedding-{name}.png"
                path.write_bytes(buffer.tobytes())
                image_paths[name] = str(path)
            updated_visuals = dict(investigation.result.get("visual_evidence") or {})
            updated_visuals["images"] = images
            updated_visuals["status"] = "completed"
            updated_visuals["embedding_comparison"] = {
                "copy_id": copy.id,
                "source_id": source.id,
                "threshold": 1,
                "amplification": 8,
                "note": _EMBEDDING_NOTE,
            }
            investigation.result = {
                **investigation.result,
                "visual_evidence": updated_visuals,
            }
            db.add(investigation)
            db.commit()

    missing_images = [
        name for name in _EMBEDDING_LABELS
        if not image_paths.get(name) or not Path(image_paths[name]).exists()
    ]
    return {
        "threshold": int(manifest.get("threshold", 1)) if isinstance(manifest, dict) else 1,
        "amplification": int(manifest.get("amplification", 8)) if isinstance(manifest, dict) else 8,
        "note": _EMBEDDING_NOTE,
        "images": image_paths,
        "missing_images": missing_images,
    }


def _report_input(
    investigation: Investigation,
    db: Session,
    storage: StorageBackend,
    directory: Path,
) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    result = investigation.result or {}
    source = db.get(SourceImage, investigation.source_id) if investigation.source_id else None
    copy = db.get(FingerprintCopy, investigation.copy_id) if investigation.copy_id else None
    visual_result = result.get("visual_evidence") or {}
    visual_entries = visual_result.get("images") or {}

    suspicious_data = storage.get(investigation.storage_key) if investigation.storage_key else None
    if suspicious_data is None:
        raise FileNotFoundError("The stored suspicious image is missing.")
    suspicious_path = directory / "suspicious.png"
    suspicious_path.write_bytes(suspicious_data)

    source_path = _materialize(
        storage,
        source.storage_key if source else None,
        directory,
        "registered-original",
    )
    copy_path = _materialize(
        storage,
        copy.storage_key if copy else None,
        directory,
        "issued-copy",
    )

    visual_paths = {}
    for name in _VISUAL_NAMES:
        entry = visual_entries.get(name)
        key = entry.get("storage_key") if isinstance(entry, dict) else None
        if key:
            path = _materialize(storage, key, directory, f"visual-{name}")
            if path:
                visual_paths[name] = str(path)
    if source_path and "original" not in visual_paths:
        visual_paths["original"] = str(source_path)
    if copy_path and "issued" not in visual_paths:
        visual_paths["issued"] = str(copy_path)
    visual_paths.setdefault("suspicious", str(suspicious_path))

    if "four_panel" not in visual_paths:
        four_panel_path = directory / "four-panel.png"
        labels = {
            "t1": "REGISTERED ORIGINAL",
            "s1": f"Source image on record: {investigation.source_id or 'unavailable'}",
            "t2": "ISSUED COPY",
            "s2": f"Copy: {investigation.copy_id}" if copy else "No uniquely matched copy",
            "t3": "REFERENCE-BASED RECONSTRUCTION",
            "s3": "Alignment/reconstruction not retained for this investigation",
            "t4": "SUSPICIOUS IMAGE",
            "s4": "Uploaded image under investigation",
            "annotate": False,
        }
        four_panel(visual_paths, labels, four_panel_path)
        visual_paths["four_panel"] = str(four_panel_path)

    if "annotated" not in visual_paths and "reconstruction" not in visual_paths:
        visual_paths["reconstruction_ok"] = False

    embedding = _embedding_images(
        investigation=investigation,
        copy=copy,
        source=source,
        storage=storage,
        directory=directory,
        visual_entries=visual_entries,
        db=db,
    )

    mod_raw = result.get("modification_analysis") or {}
    alignment = mod_raw.get("alignment") or {
        "ok": False,
        "reason": mod_raw.get("reason", "Modification analysis was not available."),
    }
    modification = {
        "alignment": alignment,
        "findings": mod_raw.get("findings") or [],
        "notes": mod_raw.get("notes") or [],
        "metrics": mod_raw.get("metrics") or {},
    }

    forensics = image_forensics.analyze_image(
        suspicious_data,
        ela_out=directory / "ela.png",
    )
    forensics["available"] = True
    forensics["exif"] = forensics.get("exif") or {}
    forensics["observations"] = forensics.get("observations") or []
    forensics["ela_path"] = forensics.get("ela_path")

    source_rows = result.get("sources") or []
    watermark_evaluations = []
    for source_row in source_rows:
        watermark_data = source_row.get("watermark")
        if not watermark_data:
            continue
        rankings = [
            {
                "source_title": source_row.get("source_title", source_row.get("source_id", "Unavailable")),
                "recipient_id": row.get("recipient_name") or row.get("recipient_reference") or "Unavailable",
                "matched_bits": row["matched_bits"],
                "total_bits": row["total_bits"],
                "bra": row["bra"],
                "p_value": row["p_value"],
            }
            for row in source_row.get("ranked") or []
        ]
        watermark_evaluations.append({
            "source_id": source_row.get("source_id"),
            "source_title": source_row.get("source_title", source_row.get("source_id", "Unavailable")),
            "outcome": source_row.get("outcome"),
            "extraction_method": watermark_data.get("extraction_method", "not recorded"),
            "strength": watermark_data.get("strength", 0.0),
            "coherence": watermark_data.get("coherence", 0.0),
            "usable_block_fraction": watermark_data.get("usable_block_fraction", 0.0),
            "verdict": watermark_data.get("verdict") or {},
            "ranked": rankings,
        })
    watermark = {"evaluations": watermark_evaluations} if watermark_evaluations else None

    visual_retrieval = result.get("ai_visual_retrieval") or {}
    matches = {name: [] for name in ("pixel", "sift", "resnet")}
    method_matches = visual_retrieval.get("methods") or {}
    if method_matches:
        for method in matches:
            threshold = (visual_retrieval.get("thresholds") or {}).get(method)
            calibrated = (
                (visual_retrieval.get("threshold_calibrated") or {}).get(method)
                is True
            )
            for item in method_matches.get(method, []):
                entry = {
                    "image_id": item.get("source_title") or item.get("source_id", "unknown"),
                    "score": float(item.get("similarity", 0.0)),
                    "known": bool(item.get("selected")),
                    "calibrated": calibrated,
                }
                if threshold is not None:
                    entry["threshold"] = float(threshold)
                if item.get("inliers") is not None:
                    entry["inliers"] = int(item["inliers"])
                matches[method].append(entry)
    else:
        legacy_method = visual_retrieval.get("primary_method") or "resnet"
        for item in visual_retrieval.get("matches", []):
            if legacy_method not in matches:
                continue
            matches[legacy_method].append({
                "image_id": item.get("source_title") or item.get("source_id", "unknown"),
                "score": float(item.get("similarity", 0.0)),
                "known": bool(item.get("selected")),
            })

    crypto_data = {
        "ok": None,
        "message": "No uniquely matched issuance record was available.",
        "scope_note": (
            "Cryptographic verification was not performed. It does not establish who leaked an image."
        ),
        "record": None,
        "original_hash_ok": None,
        "copy_hash_ok": None,
        "registry_valid": None,
        "registry_total": None,
    }
    if copy and source and isinstance(copy.issuance_record, dict):
        record = copy.issuance_record
        issuance_ok, message = _valid_issuance(copy, source)
        stored_original_hash = _image_hash(storage, source.storage_key)
        original_hash_ok = (
            stored_original_hash is not None
            and stored_original_hash == source.sha256
            and record.get("image_hash") == source.sha256
        )
        copy_hash = _image_hash(storage, copy.storage_key)
        copy_hash_ok = copy_hash is not None and copy_hash == record.get("copy_hash")
        crypto_data.update({
            "ok": issuance_ok,
            "message": message,
            "scope_note": (
                "A valid signature authenticates the issuance record under the signing-key assumption. "
                "It does not prove who leaked the image or that every recorded fact is true."
            ),
            "record": record,
            "original_hash_ok": original_hash_ok,
            "copy_hash_ok": copy_hash_ok,
        })

    evidence = []
    if investigation.verdict == "exact_copy_match":
        evidence.append({
            "item": "Exact issued-copy hash",
            "status": "confirmed",
            "detail": "The uploaded file matched a registered copy byte-for-byte.",
        })
    for row in source_rows:
        status = "confirmed" if row.get("outcome") == "match" else "inconclusive"
        evidence.append({
            "item": f"Watermark evaluation: {row.get('source_title', row.get('source_id', 'source'))}",
            "status": status,
            "detail": "; ".join(row.get("notes") or [row.get("outcome", "No detail recorded")]),
        })
    if crypto_data["ok"] is not None:
        image_integrity_ok = (
            crypto_data["original_hash_ok"] is True
            and crypto_data["copy_hash_ok"] is True
        )
        evidence.append({
            "item": "Signed issuance record",
            "status": "confirmed" if crypto_data["ok"] and image_integrity_ok else "inconclusive",
            "detail": (
                f"{crypto_data['message']}; stored original and issued-copy hashes "
                f"{'match' if image_integrity_ok else 'could not both be verified'}."
            ),
        })

    verdict_status = {
        "exact_copy_match": "ATTRIBUTED",
        "probable_source": "ATTRIBUTED",
        "collusion_suspected": "AMBIGUOUS",
        "no_match": "NOT_DETECTED",
        "inconclusive": "INCONCLUSIVE",
    }.get(investigation.verdict, "UNKNOWN_IMAGE" if not investigation.source_id else "INCONCLUSIVE")
    reasons = result.get("reasons") or []
    verdict_message = " ".join(str(reason) for reason in reasons) or investigation.verdict
    recipient = (
        (result.get("matched_copy") or {}).get("recipient_name")
        or (result.get("matched_copy") or {}).get("recipient_reference")
    )
    report_verdict = {
        "status": verdict_status,
        "confidence": f"{investigation.confidence:.0%}",
        "message": verdict_message,
        "image_id": investigation.source_id,
        "recipient_id": recipient if verdict_status == "ATTRIBUTED" else None,
    }

    return {
        "investigation_id": investigation.id,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "suspicious_name": investigation.filename,
        "suspicious_path": str(suspicious_path),
        "suspicious_sha256": investigation.file_sha256,
        "verdict": report_verdict,
        "matches": matches,
        "primary_method": visual_retrieval.get("primary_method"),
        "watermark": watermark,
        "crypto": crypto_data,
        "forensics": {
            "available": True,
            "format": forensics.get("format") or "Unavailable",
            "mode": forensics.get("mode") or "Unavailable",
            "width": forensics.get("width", investigation.width),
            "height": forensics.get("height", investigation.height),
            "exif": forensics.get("exif") or {},
            "ela_stats": forensics.get("ela_stats") or {"max_error": 0.0, "mean_error": 0.0},
            "observations": forensics.get("observations") or [],
            "ela_path": forensics.get("ela_path"),
        },
        "modification": modification,
        "visuals": {
            **visual_paths,
            "reconstruction_ok": bool(visual_paths.get("reconstruction"))
            or bool(modification.get("alignment", {}).get("ok")),
        },
        "four_panel": visual_paths.get("four_panel"),
        "embedding_visuals": embedding,
        "evidence": evidence,
        "focus_image_id": investigation.source_id,
        "timings": {},
    }


def generate_investigation_report(
    investigation: Investigation,
    db: Session,
    storage: StorageBackend,
    *,
    sections: Sequence[str],
    concise: bool,
) -> bytes:
    with tempfile.TemporaryDirectory(prefix="fingerprint-report-") as temp_dir:
        directory = Path(temp_dir)
        results = _report_input(investigation, db, storage, directory)
        output_path = directory / "investigation-report.pdf"
        report.generate_report(
            results,
            output_path,
            sections=list(sections),
            concise=concise,
        )
        return output_path.read_bytes()
