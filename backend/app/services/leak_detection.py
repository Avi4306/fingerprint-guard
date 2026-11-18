
from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass, field
import tempfile
from pathlib import Path
import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import AuditLog, FingerprintCopy, Investigation, SourceImage
from app.services.storage import StorageBackend
from app.utils.ids import new_uuid
from app.utils.imaging import decode_raster
from app.utils.validation import inspect_image
from app.services.visual_retrieval import rank_visual_sources

from leakproof.config import PAYLOAD_BITS, WM_DELTA, WM_VERSION
from leakproof.modules import crypto
from leakproof.modules.alignment import align
from leakproof.modules.watermark import extract_watermark, rank_candidates, decide as watermark_decide
from leakproof.modules.correlation import correlate, decide_corr
from leakproof.modules.modification import analyze_modifications
from leakproof.modules.image_forensics import analyze_image
from leakproof.modules.visuals import build_visuals, four_panel
VERDICT_EXACT = "exact_copy_match"
VERDICT_PROBABLE = "probable_source"
VERDICT_COLLUSION = "collusion_suspected"
VERDICT_INCONCLUSIVE = "inconclusive"
VERDICT_NO_MATCH = "no_match"

NOT_EVALUABLE = "not_evaluable"

DISCLAIMER = (
    "Detection confidence is evidence, not proof of identity or wrong doing. "
    "Confirm independently before taking any action against anyone."
)


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        if math.isnan(value):
            return None
    return value


@dataclass
class SourceEvidence:
    source_id: str
    source_title: str
    scheme: str
    outcome: str
    confidence: float
    effective_bits: int
    threshold: float | None
    margin: float | None
    best_copy_id: str | None
    ranked: list[dict]
    notes: list[str] = field(default_factory=list)
    correlation: dict | None = None
    watermark: dict | None = None


@dataclass(frozen=True)
class Decision:
    verdict: str
    source_id: str | None
    copy_id: str | None
    confidence: float
    reasons: list[str]


def _not_evaluable(source, note):
    return SourceEvidence(
        source_id=source.id,
        source_title=source.title,
        scheme=WM_VERSION,
        outcome=NOT_EVALUABLE,
        confidence=0.0,
        effective_bits=0,
        threshold=None,
        margin=None,
        best_copy_id=None,
        ranked=[],
        notes=[note],
    )


def _selected_visual_source_ids(visual_retrieval):
    methods = visual_retrieval.get("methods") or {}
    if methods:
        return {
            match["source_id"]
            for matches in methods.values()
            for match in matches
            if match.get("selected")
        }
    return {
        match["source_id"]
        for match in visual_retrieval.get("matches", [])
        if match.get("selected")
    }


def _valid_issuance(copy, source):
    """Check that a stored copy has a valid signed LeakProof issuance record."""
    record = copy.issuance_record

    if not isinstance(record, dict):
        return False, "Missing signed issuance record"

    if record.get("schema_version") != 2:
        return False, "Unsupported issuance schema version"

    if record.get("image_id") != source.id:
        return False, "Issuance image ID does not match"

    if record.get("recipient_id") != copy.recipient_id:
        return False, "Issuance recipient ID does not match"

    fingerprint = record.get("fingerprint")

    if not isinstance(fingerprint, str):
        return False, "Invalid issuance fingerprint"

    if fingerprint != copy.payload_bits:
        return False, "Issuance fingerprint does not match"

    if len(fingerprint) != PAYLOAD_BITS // 4:
        return False, "Invalid fingerprint length"

    try:
        int(fingerprint, 16)
    except ValueError:
        return False, "Fingerprint is not valid hexadecimal"

    if record.get("image_hash") != source.sha256:
        return False, "Issuance original image hash does not match"

    copy_hash = record.get("copy_hash")

    if not isinstance(copy_hash, str) or len(copy_hash) != 64:
        return False, "Invalid copy SHA-256 hash"

    try:
        int(copy_hash, 16)
    except ValueError:
        return False, "Copy hash is not valid hexadecimal"

    params = record.get("watermark_params")

    if not isinstance(params, dict):
        return False, "Invalid watermark parameters"

    if params.get("version") != WM_VERSION:
        return False, "Unsupported watermark version"

    if params.get("payload_bits") != PAYLOAD_BITS:
        return False, "Unsupported payload length"

    delta = params.get("delta")

    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        return False, "Invalid watermark strength in issuance record"

    if not np.isfinite(delta) or not 0 < delta <= 255:
        return False, "Watermark strength is outside the supported range"

    ok, message = crypto.verify_record(record)

    if not ok:
        return False, message

    return True, "Valid signed issuance"

def _candidate_sources(db):
    rows = db.scalars(
        select(FingerprintCopy)
        .where(
            FingerprintCopy.storage_key.is_not(None),
            FingerprintCopy.payload_bits.is_not(None),
        )
        .order_by(FingerprintCopy.source_id, FingerprintCopy.created_at)
    ).all()

    grouped = {}
    for copy in rows:
        grouped.setdefault(copy.source_id, []).append(copy)

    source_ids = list(grouped)
    limit = settings.investigation_max_sources
    truncated = len(source_ids) > limit
    source_ids = source_ids[:limit]

    sources = {
        source.id: source
        for source in db.scalars(
            select(SourceImage).where(SourceImage.id.in_(source_ids))
        ).all()
    }

    return [
        (sources[source_id], grouped[source_id])
        for source_id in source_ids
        if source_id in sources
    ], truncated


def _exact_matches(db, storage, leak_sha):
    limit = settings.investigation_max_copy_hashes

    copies = db.scalars(
        select(FingerprintCopy)
        .where(FingerprintCopy.storage_key.is_not(None))
        .order_by(FingerprintCopy.created_at)
        .limit(limit + 1)
    ).all()

    truncated = len(copies) > limit
    copies = copies[:limit]

    hits = []
    missing = 0
    invalid = 0
    hashed = 0

    for copy in copies:
        source = db.get(SourceImage, copy.source_id)
        if source is None:
            invalid += 1
            continue

        valid, _ = _valid_issuance(copy, source)
        if not valid:
            invalid += 1
            continue

        try:
            blob = storage.get(copy.storage_key)
        except FileNotFoundError:
            missing += 1
            continue

        hashed += 1
        digest = hashlib.sha256(blob).hexdigest()

        if digest != copy.issuance_record.get("copy_hash"):
            invalid += 1
            continue

        if digest == leak_sha:
            hits.append(copy)

    return hits, {
        "copies_hashed": hashed,
        "copies_missing": missing,
        "copies_invalid": invalid,
        "truncated": truncated,
    }



def _evaluate_source(source, copies, image_bgr, storage):
    verified = []
    rejected = []

    for copy in copies:
        valid, message = _valid_issuance(copy, source)

        if valid:
            try:
                copy_data = storage.get(copy.storage_key)
            except FileNotFoundError:
                valid = False
                message = "Issued copy is missing from storage."
            else:
                actual_hash = hashlib.sha256(copy_data).hexdigest()
                if actual_hash != copy.issuance_record["copy_hash"]:
                    valid = False
                    message = "Stored issued-copy hash does not match the signed issuance record."

        if valid:
            verified.append(copy)
        else:
            rejected.append({
                "copy_id": copy.id,
                "reason": message,
            })

    if not verified:
        evidence = _not_evaluable(
            source,
            "No copies have valid signed issuance records.",
        )
        evidence.notes.extend(
            f"Copy {item['copy_id']}: {item['reason']}"
            for item in rejected
        )
        return evidence

    deltas = {
        float(copy.issuance_record["watermark_params"]["delta"])
        for copy in verified
    }

    if len(deltas) != 1:
        return _not_evaluable(
            source,
            "Copies use different watermark strengths.",
        )

    delta = deltas.pop()

    candidates = {
        copy.recipient_id: copy.payload_bits
        for copy in verified
    }

    try:
        original_data = storage.get(source.storage_key)
    except FileNotFoundError:
        return _not_evaluable(source, "Registered source image is missing from storage.")

    if hashlib.sha256(original_data).hexdigest() != source.sha256:
        return _not_evaluable(
            source,
            "Stored registered-source hash does not match its database record.",
        )

    original_raster = decode_raster(original_data)
    original_bgr = cv2.cvtColor(
        original_raster.rgb,
        cv2.COLOR_RGB2BGR,
    )

    attempts = []

    try:
        direct = extract_watermark(
            image_bgr,
            delta=delta,
            nbits=PAYLOAD_BITS,
            expected_size=(source.width, source.height),
        )
        attempts.append({
            "method": "direct",
            "extracted": direct,
            "geometry": None,
            "alignment": None,
        })
    except (ValueError, cv2.error) as exc:
        direct_error = str(exc)
    else:
        direct_error = None

    try:
        alignment_result = align(image_bgr, original_bgr)
    except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
        alignment_result = {
            "ok": False,
            "reason": f"Alignment failed: {exc}",
            "inliers": 0,
            "inlier_ratio": 0.0,
            "reproj_rmse": None,
            "geometry": None,
        }
    correlation_result = None
    correlation_decision = None
    correlation_error = None
    alignment_extraction_error = None
    evaluated = []

    if alignment_result["ok"]:
        try:
            aligned = extract_watermark(
                alignment_result["warped"],
                delta=delta,
                nbits=PAYLOAD_BITS,
                mask=alignment_result["mask"],
            )
            attempts.append({
                "method": "aligned",
                "extracted": aligned,
                "geometry": alignment_result["geometry"],
                "alignment": {
                    "inliers": alignment_result["inliers"],
                    "inlier_ratio": alignment_result["inlier_ratio"],
                    "reproj_rmse": alignment_result["reproj_rmse"],
                    "geometry": alignment_result["geometry"],
                },
            })
        except (ValueError, cv2.error) as exc:
            alignment_extraction_error = str(exc)
            alignment_result["reason"] = (
                f"Aligned extraction failed: {exc}"
            )

        if not attempts:
            notes = [
                direct_error or "Direct extraction failed.",
                alignment_result.get("reason", "Alignment failed."),
            ]
            return _not_evaluable(source, " ".join(notes))

        if alignment_result["ok"]:
            issued_images = {}

            for copy in verified:
                try:
                    copy_data = storage.get(copy.storage_key)
                    copy_raster = decode_raster(copy_data)
                    copy_bgr = cv2.cvtColor(
                        copy_raster.rgb,
                        cv2.COLOR_RGB2BGR,
                    )
                    issued_images[copy.recipient_id] = copy_bgr
                except (FileNotFoundError, ValueError, cv2.error) as exc:
                    correlation_error = (
                        f"Could not load issued copy {copy.id}: {exc}"
                    )

            if issued_images:
                try:
                    correlation_result = correlate(
                        alignment_result["warped"],
                        alignment_result["mask"],
                        original_bgr,
                        issued_images,
                    )
                    correlation_decision = decide_corr(correlation_result)
                except (ValueError, cv2.error, np.linalg.LinAlgError) as exc:
                    correlation_error = f"Correlation failed: {exc}"

    for attempt in attempts:
        ranked = rank_candidates(
            attempt["extracted"]["bits"],
            candidates,
            nbits=PAYLOAD_BITS,
        )
        decision = watermark_decide(
            ranked,
            n_attempts=len(attempts),
            coherence=attempt["extracted"]["coherence"],
        )
        evaluated.append((attempt, ranked, decision))

    evaluated.sort(
        key=lambda item: (
            item[2]["status"] == "ATTRIBUTED",
            -item[2]["p_value"],
            item[2]["bra"],
        ),
        reverse=True,
    )

    attempt, ranked, decision = evaluated[0]

    by_recipient = {
        copy.recipient_id: copy
        for copy in verified
    }

    ranked_output = []

    for item in ranked:
        copy = by_recipient[item["recipient_id"]]

        ranked_output.append({
            "copy_id": copy.id,
            "recipient_id": copy.recipient_id,
            "recipient_reference": copy.recipient.reference,
            "recipient_name": copy.recipient.display_name,
            "matched_bits": item["matched_bits"],
            "total_bits": item["total_bits"],
            "bra": round(item["bra"], 2),
            "p_value": item["p_value"],
        })

    best = ranked_output[0] if ranked_output else None

    outcome_map = {
        "ATTRIBUTED": "match",
        "AMBIGUOUS": "collusion_suspected",
        "INCONCLUSIVE": "inconclusive",
        "NOT_DETECTED": "no_match",
        "UNKNOWN_IMAGE": "no_match",
    }

    notes = [
        decision.get("message", ""),
        f"Selected extraction method: {attempt['method']}.",
    ]

    if direct_error:
        notes.append(f"Direct extraction: {direct_error}")

    if alignment_extraction_error:
        notes.append(f"Aligned extraction: {alignment_extraction_error}")

    if not alignment_result["ok"]:
        notes.append(
            f"Alignment unavailable: {alignment_result['reason']}"
        )

    if correlation_error:
        notes.append(correlation_error)

    if correlation_decision:
        notes.append(
            f"Correlation status: {correlation_decision['status']}."
        )

    notes.extend(
        f"Copy {item['copy_id']} rejected: {item['reason']}"
        for item in rejected
    )

    correlation_output = None

    if correlation_result is not None:
        correlation_output = {
            "ok": correlation_result.get("ok", False),
            "reason": correlation_result.get("reason"),
            "decision": correlation_decision,
            "best": correlation_result.get("best"),
            "ranked": correlation_result.get("ranked", []),
            "z_gap": correlation_result.get("z_gap"),
            "ratio_gap": correlation_result.get("ratio_gap"),
            "blur_sigma_work": correlation_result.get("blur_sigma_work"),
            "work_scale": correlation_result.get("work_scale"),
            "samples": correlation_result.get("samples"),
        }

    evidence = SourceEvidence(
        source_id=source.id,
        source_title=source.title,
        scheme=WM_VERSION,
        outcome=outcome_map.get(decision["status"], NOT_EVALUABLE),
        confidence=round(float(decision.get("bra", 0.0)) / 100, 4),
        effective_bits=PAYLOAD_BITS,
        threshold=None,
        margin=decision.get("margin"),
        best_copy_id=best["copy_id"] if best else None,
        ranked=ranked_output,
        notes=notes,
        correlation=correlation_output,
        watermark={
            "extraction_method": attempt["method"],
            "alignment": attempt["alignment"],
            "images_tried": len(candidates),
            "strength": float(attempt["extracted"].get("strength", 0.0)),
            "coherence": float(attempt["extracted"].get("coherence", 0.0)),
            "usable_block_fraction": float(
                attempt["extracted"].get("usable_block_fraction", 0.0)
            ),
            "verdict": decision,
        },
    )

    evidence.notes.append(
        f"Extraction attempts: {len(attempts)}."
    )

    return evidence

def decide(evidences, exact_hits):
    if len(exact_hits) > 1:
        return Decision(
            VERDICT_INCONCLUSIVE,
            None,
            None,
            1.0,
            [
                "The uploaded file matches multiple registered copies exactly.",
                "The responsible recipient cannot be distinguished.",
            ],
        )

    if len(exact_hits) == 1:
        copy = exact_hits[0]
        return Decision(
            VERDICT_EXACT,
            copy.source_id,
            copy.id,
            1.0,
            ["The uploaded file is byte-identical to a registered, signed copy."],
        )

    evaluated = [
        evidence for evidence in evidences
        if evidence.outcome != NOT_EVALUABLE
    ]

    matches = [
        evidence for evidence in evaluated
        if evidence.outcome == "match"
    ]

    collusion = [
        evidence for evidence in evaluated
        if evidence.outcome == "collusion_suspected"
    ]

    if len(matches) == 1:
        evidence = matches[0]
        correlation = evidence.correlation or {}
        corr_decision = correlation.get("decision") or {}

        corr_status = corr_decision.get("status")
        corr_recipient = corr_decision.get("recipient_id")

        blind_recipient = None

        if evidence.ranked:
            blind_recipient = evidence.ranked[0].get("recipient_id")

        if corr_status != "ATTRIBUTED":
            return Decision(
                VERDICT_INCONCLUSIVE,
                None,
                None,
                0.0,
                [
                    f"Blind watermark attribution was not independently confirmed by correlation. Correlation status: {corr_status}.",
                    "Both attribution signals must independently support the same recipient.",
                ],
            )

        if blind_recipient is None:
            return Decision(
                VERDICT_INCONCLUSIVE,
                None,
                None,
                0.0,
                [
                    "Correlation identified a recipient, but blind watermark evidence did not independently attribute one.",
                    "Both attribution signals must independently support the same recipient.",
                ],
            )

        if blind_recipient != corr_recipient:
            return Decision(
                VERDICT_INCONCLUSIVE,
                None,
                None,
                0.0,
                [
                    "Blind watermark and informed correlation identified different recipients.",
                    "Conflicting attribution evidence requires human investigation.",
                ],
            )

        correlation_copy = next(
            (
                item for item in evidence.ranked
                if item.get("recipient_id") == corr_recipient
            ),
            None,
        )

        if correlation_copy is None:
            return Decision(
                VERDICT_INCONCLUSIVE,
                None,
                None,
                0.0,
                ["Correlation attribution could not be matched to a registered copy."],
            )

        return Decision(
            VERDICT_PROBABLE,
            evidence.source_id,
            correlation_copy.get("copy_id"),
            evidence.confidence,
            [
                "Blind watermark and informed correlation independently identified the same recipient.",
                "The statistical watermark attribution thresholds were satisfied.",
                "The correlation attribution thresholds were satisfied.",
                "This result requires independent human review.",
            ],
        )

    if len(matches) > 1:
        return Decision(
            VERDICT_INCONCLUSIVE,
            None,
            None,
            0.0,
            ["Multiple source images produced attributable fingerprints."],
        )

    if collusion:
        return Decision(
            VERDICT_COLLUSION,
            None,
            None,
            0.0,
            [
                "Multiple recipient fingerprints were detected in a source image.",
                "The result requires human investigation.",
            ],
        )

    if not evaluated:
        return Decision(
            VERDICT_INCONCLUSIVE,
            None,
            None,
            0.0,
            ["No registered source with a valid issuance record could be evaluated."],
        )

    if all(e.outcome == "no_match" for e in evaluated):
        return Decision(
            VERDICT_NO_MATCH,
            None,
            None,
            0.0,
            ["No registered recipient fingerprint was detected."],
        )

    return Decision(
        VERDICT_INCONCLUSIVE,
        None,
        None,
        0.0,
        [
            "The recovered watermark evidence was insufficient for attribution.",
            "The image may be unmarked, altered, or from an unregistered source.",
        ],
    )

def run_investigation(
    *,
    db: Session,
    storage: StorageBackend,
    filename: str,
    data: bytes,
    actor: str,
) -> Investigation:

    info = inspect_image(data, settings.max_upload_bytes)

    leak_sha = hashlib.sha256(data).hexdigest()

    exact_copies, exact_meta = _exact_matches(
        db,
        storage,
        leak_sha,
    )

    sources, sources_truncated = _candidate_sources(db)

    pixel_limit = settings.watermark_max_pixels
    within_limit = info.width * info.height <= pixel_limit

    image_bgr = None
    width, height = info.width, info.height

    if within_limit:
        raster = decode_raster(data)
        height, width = raster.rgb.shape[:2]

        image_bgr = cv2.cvtColor(
            raster.rgb,
            cv2.COLOR_RGB2BGR,
        )

    visual_candidates = []
    source_storage_errors = {}
    if within_limit:
        for source, _copies in sources:
            try:
                source_data = storage.get(source.storage_key)
            except FileNotFoundError:
                source_storage_errors[source.id] = "Registered source image is missing from storage."
                continue
            if hashlib.sha256(source_data).hexdigest() != source.sha256:
                source_storage_errors[source.id] = (
                    "Stored registered-source hash does not match its database record."
                )
                continue
            visual_candidates.append((source, source_data))
    visual_retrieval = (
        rank_visual_sources(raster.rgb, visual_candidates)
        if within_limit
        else {
            "status": "not_evaluated",
            "model": "torchvision-resnet18-imagenet1k-v1",
            "reason": "Image exceeded the processing pixel limit.",
            "matches": [],
        }
    )

    selected_source_ids = _selected_visual_source_ids(visual_retrieval)

    evidences = []
    for source, copies in sources:
        if not within_limit:
            evidences.append(
                _not_evaluable(
                    source,
                    f"Image has {info.width * info.height:,} pixels; limit is {pixel_limit:,}.",
                )
            )
        elif source.id in selected_source_ids:
            # Watermark and recipient-copy analysis runs only for AI-selected sources.
            evidences.append(
                _evaluate_source(source, copies, image_bgr, storage)
            )
        elif source.id in source_storage_errors:
            evidences.append(_not_evaluable(source, source_storage_errors[source.id]))
        else:
            reason = visual_retrieval.get("reason")
            if not reason:
                reason = "AI visual source matching did not select this source; its recipient copies were not checked."
            evidences.append(_not_evaluable(source, reason))

    decision = decide(
        evidences,
        exact_copies,
    )
    if decision.verdict == VERDICT_INCONCLUSIVE and not any(
        evidence.outcome != NOT_EVALUABLE for evidence in evidences
    ):
        if not within_limit:
            reasons = [
                f"Image has {info.width * info.height:,} pixels, above the "
                f"{pixel_limit:,}-pixel investigation limit. Source matching and "
                "watermark attribution were not run. Reduce the image dimensions "
                "or raise WATERMARK_MAX_PIXELS up to the 40,000,000-pixel upload limit."
            ]
        elif visual_retrieval.get("status") == "unavailable":
            reasons = [
                "Visual source matching was unavailable, so recipient-copy attribution was not run.",
                *[
                    str(message)
                    for message in visual_retrieval.get("errors", {}).values()
                ],
                str(
                    visual_retrieval.get(
                        "reason",
                        "Check the local pixel, SIFT, and ResNet matching configuration.",
                    )
                ),
            ]
        elif visual_retrieval.get("reason") and not visual_retrieval.get("methods"):
            reasons = [str(visual_retrieval["reason"])]
        elif not selected_source_ids:
            if source_storage_errors:
                reasons = [
                    "One or more registered source files failed integrity checks; recipient-copy attribution was not run.",
                    *sorted(set(source_storage_errors.values())),
                ]
            else:
                reasons = [
                    "Pixel, SIFT/RANSAC, and ResNet matching did not select a source above their configured thresholds. No recipient copies were checked.",
                    "These source-retrieval thresholds are placeholders unless explicitly calibrated for this image set.",
                    *[
                        str(message)
                        for message in visual_retrieval.get("errors", {}).values()
                    ],
                ]
        elif any(
            copy.scheme != WM_VERSION or not isinstance(copy.issuance_record, dict)
            for _source, copies in sources
            for copy in copies
        ):
            reasons = [
                "The source matched, but its registered copies use a legacy fingerprint format without signed issuance records.",
                "On Images & copies, select those recipients and use Create / upgrade. Distribute the replacement files; previously downloaded legacy copies are unchanged.",
            ]
        else:
            reasons = decision.reasons
        decision = Decision(
            decision.verdict,
            decision.source_id,
            decision.copy_id,
            decision.confidence,
            reasons,
        )

    matched_copy = None

    if decision.copy_id:
        copy = db.get(FingerprintCopy, decision.copy_id)

        if copy is not None:
            matched_copy = {
                "copy_id": copy.id,
                "source_title": copy.source.title,
                "recipient_name": copy.recipient.display_name,
                "recipient_reference": copy.recipient.reference,
                "scheme": copy.scheme,
                "created_at": copy.created_at.isoformat(),
            }
    modification_analysis_raw = None
    modification_output = {
        "status": "not_evaluated",
        "reason": "No uniquely identified registered source is available for comparison.",
    }

    if image_bgr is None:
        modification_output["reason"] = "Image exceeded the processing pixel limit."
    elif decision.source_id:
        try:
            source = db.get(SourceImage, decision.source_id)

            if source is None:
                raise FileNotFoundError("Registered source image not found.")

            original_raster = decode_raster(
                storage.get(source.storage_key)
            )

            original_bgr = cv2.cvtColor(
                original_raster.rgb,
                cv2.COLOR_RGB2BGR,
            )

            reference_bgr = original_bgr
            reference_type = "registered_original"

            if decision.copy_id:
                copy_record = db.get(FingerprintCopy, decision.copy_id)

                if copy_record is not None:
                    copy_raster = decode_raster(
                        storage.get(copy_record.storage_key)
                    )

                    reference_bgr = cv2.cvtColor(
                        copy_raster.rgb,
                        cv2.COLOR_RGB2BGR,
                    )

                    reference_type = "issued_copy"

            modification = analyze_modifications(
                image_bgr,
                reference_bgr,
                original=original_bgr,
                file_bytes=data,
            )
            modification_analysis_raw = modification

            modification_output = {
                "status": "completed",
                "reference_type": reference_type,
                "alignment": modification.get("alignment"),
                "file": modification.get("file"),
                "findings": modification.get("findings", []),
                "notes": modification.get("notes", []),
                "metrics": modification.get("metrics"),
                "tone": modification.get("tone"),
                "blur": modification.get("blur"),
            }

        except Exception as exc:
            modification_output = {
                "status": "failed",
                "reason": str(exc),
            }
    forensics_output = {
        "status": "not_evaluated",
        "reason": "Image exceeded the processing pixel limit.",
    }

    if image_bgr is not None:
        try:
            reference_bgr = None

            if decision.source_id:
                source_record = db.get(SourceImage, decision.source_id)

                if source_record is not None:
                    reference_raster = decode_raster(
                        storage.get(source_record.storage_key)
                    )

                    reference_bgr = cv2.cvtColor(
                        reference_raster.rgb,
                        cv2.COLOR_RGB2BGR,
                    )

            forensic = analyze_image(
                data,
                reference=reference_bgr,
            )

            forensics_output = {
                "status": "completed",
                "metadata": {
                    "format": forensic.get("format"),
                    "mode": forensic.get("mode"),
                    "width": forensic.get("width"),
                    "height": forensic.get("height"),
                    "exif": forensic.get("exif"),
                    "jpeg_quality_estimate": forensic.get(
                        "jpeg_quality_estimate"
                    ),
                },
                "ela_stats": forensic.get("ela_stats"),
                "comparison": forensic.get("comparison"),
                "observations": forensic.get("observations", []),
            }

        except Exception as exc:
            forensics_output = {
                "status": "failed",
                "reason": str(exc),
            }
    investigation_id = new_uuid()
    storage_key = f"investigations/{investigation_id}.{info.extension}"

    storage.put(storage_key, data)

    visuals_output = {
        "status": "not_evaluated",
        "images": {},
    }

    visual_storage_keys = []

    if image_bgr is not None:
        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                paths = {}

                if decision.source_id:
                    source_record = db.get(
                        SourceImage,
                        decision.source_id,
                    )

                    if source_record is not None:
                        original_raster = decode_raster(
                            storage.get(source_record.storage_key)
                        )

                        visual_original = cv2.cvtColor(
                            original_raster.rgb,
                            cv2.COLOR_RGB2BGR,
                        )

                        visual_issued = None

                        if decision.copy_id:
                            copy_record = db.get(
                                FingerprintCopy,
                                decision.copy_id,
                            )

                            if copy_record is not None:
                                copy_raster = decode_raster(
                                    storage.get(copy_record.storage_key)
                                )

                                visual_issued = cv2.cvtColor(
                                    copy_raster.rgb,
                                    cv2.COLOR_RGB2BGR,
                                )

                        analysis_for_visuals = (
                            modification_analysis_raw
                            if modification_analysis_raw is not None
                            else {"alignment": {"ok": False}}
                        )

                        generated_paths = build_visuals(
                            analysis_for_visuals,
                            visual_original,
                            image_bgr,
                            issued=visual_issued,
                            out_dir=temp_dir,
                            prefix="inv",
                        )

                        paths.update({
                            key: value
                            for key, value in generated_paths.items()
                            if isinstance(value, str)
                            and Path(value).is_file()
                        })

                suspicious_path = str(
                    Path(temp_dir) / "suspicious.png"
                )

                if not any(
                    Path(path).name == "suspicious.png"
                    for path in paths.values()
                ):
                    if not cv2.imwrite(suspicious_path, image_bgr):
                        raise RuntimeError(
                            "Could not save suspicious image for comparison."
                        )

                    paths["suspicious"] = suspicious_path

                labels = {
                    "t1": "REGISTERED ORIGINAL",
                    "s1": "Source image on record",
                    "t2": "ISSUED COPY",
                    "s2": "Recipient copy",
                    "t3": "ANALYSIS VIEW",
                    "s3": "Aligned reconstruction",
                    "t4": "SUSPICIOUS IMAGE",
                    "s4": "Uploaded image under investigation",
                    "annotate": True,
                    "issued_placeholder": [
                        "RECIPIENT NOT DETERMINED",
                        "Recipient could not be",
                        "reliably identified",
                    ],
                }

                panel_path = str(
                    Path(temp_dir) / "four_panel.png"
                )

                four_panel(
                    paths,
                    labels,
                    panel_path,
                )

                paths["four_panel"] = panel_path

                for name, file_path in paths.items():
                    image_key = (
                        f"investigations/{investigation_id}/visuals/"
                        f"{name}.png"
                    )

                    visual_storage_keys.append(image_key)

                    storage.put(
                        image_key,
                        Path(file_path).read_bytes(),
                    )

                    visuals_output["images"][name] = {
                        "storage_key": image_key,
                    }

                visuals_output["status"] = "completed"

        except Exception as exc:
            for key in visual_storage_keys:
                try:
                    storage.delete(key)
                except Exception:
                    pass

            visuals_output = {
                "status": "failed",
                "reason": str(exc),
                "images": {},
            }

    result = _json_safe({
        "reasons": decision.reasons,
        "disclaimer": DISCLAIMER,
        "requires_review": True,
        "matched_copy": matched_copy,
        "exact_check": exact_meta,
        "sources": [asdict(evidence) for evidence in evidences],
        "sources_truncated": sources_truncated,
        "ai_visual_retrieval": visual_retrieval,
        "pixel_limit": pixel_limit,
        "image_pixels": info.width * info.height,
        "watermark_version": WM_VERSION,
        "payload_bits": PAYLOAD_BITS,
        "modification_analysis": modification_output,
        "image_forensics": forensics_output,
        "visual_evidence": visuals_output,
    })

    investigation = Investigation(
        id=investigation_id,
        filename=filename,
        file_sha256=leak_sha,
        created_by=actor,
        width=width,
        height=height,
        engine=WM_VERSION,
        verdict=decision.verdict,
        confidence=round(decision.confidence, 4),
        source_id=decision.source_id,
        copy_id=decision.copy_id,
        sources_evaluated=sum(
            evidence.outcome != NOT_EVALUABLE
            for evidence in evidences
        ),
        storage_key=storage_key,
        result=result,
    )

    db.add(investigation)

    db.add(
        AuditLog(
            action="leak.investigate",
            entity_type="investigation",
            entity_id=investigation_id,
            summary=(
                f"Investigation {investigation_id[:8]} completed "
                f"with verdict '{decision.verdict}'"
            ),
            actor=actor,
        )
    )

    try:
        db.commit()
    except Exception:
        db.rollback()

        for key in [storage_key, *visual_storage_keys]:
            try:
                storage.delete(key)
            except Exception:
                pass

        raise
    db.refresh(investigation)
    return investigation
