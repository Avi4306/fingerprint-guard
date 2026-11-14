"""
Leak investigation.

Pipeline
  1. Validate the upload and record its SHA-256.
  2. Exact check: is the file byte-identical to any stored copy?
  3. For each registered source with copies, decode the leaked pixels with that
     source's codec and match the result against that source's registered payloads.
  4. Combine the per-source evidence into one verdict with decide().

Policy
  - Nothing here identifies a person as a leaker. Every verdict is evidence for a
    human investigator, and every investigation is flagged requires_review.
  - A recipient is named as the probable source only when one source image yields a
    single registered payload, with enough decoder confidence and separation from the
    other candidates. Anything weaker is inconclusive.
  - A byte-identical file proves which stored file was distributed. It does not prove
    who forwarded it.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import AuditLog, FingerprintCopy, Investigation, SourceImage
from app.services.attribution import (
    MIN_RELIABLE_BITS,
    Candidate,
    CandidateScore,
    MatchResult,
    Outcome,
    match_rs,
    match_tardos,
)
from app.services.fingerprint_codes import (
    SCHEME_LEGACY,
    SCHEME_RS,
    SCHEME_TARDOS,
    CodeError,
    ReedSolomonScheme,
    TardosScheme,
)
from app.services.fingerprint_service import WatermarkError, codec_for_source
from app.services.key_store import load_master_key
from app.services.storage import StorageBackend
from app.services.watermark import derive_source_key
from app.utils.ids import new_uuid
from app.utils.imaging import decode_raster
from app.utils.validation import inspect_image

VERDICT_EXACT = "exact_copy_match"
VERDICT_PROBABLE = "probable_source"
VERDICT_COLLUSION = "collusion_suspected"
VERDICT_INCONCLUSIVE = "inconclusive"
VERDICT_NO_MATCH = "no_match"

NOT_EVALUABLE = "not_evaluable"
LEGACY_NO_MATCH_BER = 0.4

DISCLAIMER = (
    "Detection confidence is evidence, not proof of identity or wrongdoing. "
    "Confirm independently before taking any action against anyone."
)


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


@dataclass(frozen=True)
class Decision:
    verdict: str
    source_id: str | None
    copy_id: str | None
    confidence: float
    reasons: list[str]


def _pixel_limit() -> int:
    if settings.watermark_engine == "neural":
        return settings.neural_max_pixels
    return settings.watermark_max_pixels


def _not_evaluable(source: SourceImage, scheme: str, note: str) -> SourceEvidence:
    return SourceEvidence(
        source_id=source.id,
        source_title=source.title,
        scheme=scheme,
        outcome=NOT_EVALUABLE,
        confidence=0.0,
        effective_bits=0,
        threshold=None,
        margin=None,
        best_copy_id=None,
        ranked=[],
        notes=[note],
    )


def _margin(result: MatchResult) -> float | None:
    """
    Separation between the best and second-best candidate, in comparable units:
      rs:      extra mismatched bits, as a fraction of the payload length
      tardos:  score gap, as a multiple of the accusation threshold
      legacy:  bit error rate gap, already a fraction
    """
    if len(result.ranked) < 2:
        return None
    best, second = result.ranked[0].value, result.ranked[1].value
    if result.scheme == SCHEME_TARDOS:
        if not result.threshold:
            return None
        return round((best - second) / result.threshold, 6)
    if result.scheme == SCHEME_RS:
        return round((second - best) / max(1, result.effective_bits), 6)
    return round(second - best, 6)


def _match_legacy(
    bits: list[int],
    confidences: list[float],
    candidates: list[Candidate],
    erasure_below: float,
    threshold: float,
) -> MatchResult:
    """Hamming-distance matching for copies made with the Phase 2 random payloads."""
    mask = [c >= erasure_below for c in confidences]
    effective = sum(mask)
    if effective < MIN_RELIABLE_BITS or not candidates:
        return MatchResult(
            outcome=Outcome.INCONCLUSIVE,
            scheme=SCHEME_LEGACY,
            statistic="bit_error_rate",
            threshold=threshold,
            effective_bits=effective,
            ranked=[],
            notes=[f"Only {effective} reliable bits were decoded; at least {MIN_RELIABLE_BITS} are needed."],
        )

    scored: list[tuple[Candidate, float]] = []
    for c in candidates:
        errors = sum(1 for b, ch, m in zip(bits, c.payload, mask) if m and b != int(ch))
        scored.append((c, errors / effective))
    scored.sort(key=lambda t: t[1])

    ranked = [
        CandidateScore(
            copy_id=c.copy_id,
            recipient_reference=c.recipient_reference,
            value=value,
            accused=value <= threshold,
        )
        for c, value in scored
    ]
    accused = [r for r in ranked if r.accused]
    best = scored[0][1]

    notes: list[str] = []
    if best > LEGACY_NO_MATCH_BER:
        outcome = Outcome.NO_MATCH
    elif len(accused) == 1:
        outcome = Outcome.MATCH
    elif len(accused) > 1:
        outcome = Outcome.COLLUSION_SUSPECTED
        notes.append("Several candidates are within the threshold; the accused set is an upper bound.")
    else:
        outcome = Outcome.INCONCLUSIVE
        notes.append("No candidate is within the threshold, but the best one is not clearly unrelated.")

    return MatchResult(
        outcome=outcome,
        scheme=SCHEME_LEGACY,
        statistic="bit_error_rate",
        threshold=threshold,
        effective_bits=effective,
        ranked=ranked,
        notes=notes,
    )


def _evaluate_source(source: SourceImage, copies: list[FingerprintCopy], rgb) -> SourceEvidence:
    schemes = {c.scheme for c in copies}
    if len(schemes) != 1:
        return _not_evaluable(source, "mixed", "Copies of this image use more than one scheme")
    scheme = schemes.pop()

    try:
        decoded = codec_for_source(source.id).decode(rgb)
    except (WatermarkError, ValueError) as exc:
        return _not_evaluable(source, scheme, str(exc))

    n = settings.watermark_payload_bits
    candidates = [
        Candidate(
            copy_id=c.id,
            recipient_reference=c.recipient.reference,
            payload=c.payload_bits,
            index=c.recipient_index,
        )
        for c in copies
        if c.payload_bits
    ]

    try:
        if scheme == SCHEME_RS:
            result = match_rs(
                ReedSolomonScheme(n, settings.rs_parity_bytes),
                decoded.bits,
                decoded.bit_confidence,
                candidates,
                settings.erasure_confidence,
            )
        elif scheme == SCHEME_TARDOS:
            tardos = TardosScheme(
                derive_source_key(load_master_key(), source.id),
                source.id,
                n,
                settings.tardos_cutoff,
            )
            result = match_tardos(
                tardos,
                decoded.bits,
                decoded.bit_confidence,
                candidates,
                settings.erasure_confidence,
                settings.attribution_fpr,
            )
        elif scheme == SCHEME_LEGACY:
            result = _match_legacy(
                decoded.bits,
                decoded.bit_confidence,
                candidates,
                settings.erasure_confidence,
                settings.legacy_detection_threshold,
            )
        else:
            return _not_evaluable(source, scheme, f"Unknown fingerprint scheme: {scheme}")
    except CodeError as exc:
        return _not_evaluable(source, scheme, str(exc))

    by_id = {c.id: c for c in copies}
    ranked = [
        {
            "copy_id": r.copy_id,
            "recipient_reference": r.recipient_reference,
            "recipient_name": by_id[r.copy_id].recipient.display_name,
            "value": round(r.value, 6),
            "accused": r.accused,
        }
        for r in result.ranked
    ]
    return SourceEvidence(
        source_id=source.id,
        source_title=source.title,
        scheme=scheme,
        outcome=result.outcome.value,
        confidence=round(decoded.confidence, 4),
        effective_bits=result.effective_bits,
        threshold=None if result.threshold is None else round(result.threshold, 6),
        margin=_margin(result),
        best_copy_id=ranked[0]["copy_id"] if ranked else None,
        ranked=ranked,
        notes=list(result.notes),
    )


def _candidate_sources(db: Session) -> tuple[list[tuple[SourceImage, list[FingerprintCopy]]], bool]:
    rows = db.scalars(
        select(FingerprintCopy)
        .where(FingerprintCopy.storage_key.is_not(None), FingerprintCopy.payload_bits.is_not(None))
        .order_by(FingerprintCopy.source_id, FingerprintCopy.created_at)
    ).all()

    grouped: dict[str, list[FingerprintCopy]] = {}
    for copy in rows:
        grouped.setdefault(copy.source_id, []).append(copy)

    source_ids = list(grouped)
    limit = settings.investigation_max_sources
    truncated = len(source_ids) > limit
    source_ids = source_ids[:limit]

    sources = {
        s.id: s
        for s in db.scalars(select(SourceImage).where(SourceImage.id.in_(source_ids))).all()
    }
    pairs = [(sources[sid], grouped[sid]) for sid in source_ids if sid in sources]
    return pairs, truncated


def _exact_matches(
    db: Session, storage: StorageBackend, leak_sha: str
) -> tuple[list[FingerprintCopy], dict]:
    limit = settings.investigation_max_copy_hashes
    copies = db.scalars(
        select(FingerprintCopy)
        .where(FingerprintCopy.storage_key.is_not(None))
        .order_by(FingerprintCopy.created_at)
        .limit(limit + 1)
    ).all()
    truncated = len(copies) > limit
    copies = copies[:limit]

    hits: list[FingerprintCopy] = []
    missing = 0
    for copy in copies:
        try:
            blob = storage.get(copy.storage_key)
        except FileNotFoundError:
            missing += 1
            continue
        if hashlib.sha256(blob).hexdigest() == leak_sha:
            hits.append(copy)

    meta = {
        "copies_hashed": len(copies) - missing,
        "copies_missing": missing,
        "truncated": truncated,
    }
    return hits, meta


def decide(evidences: list[SourceEvidence], exact_hits: list[tuple[str, str]]) -> Decision:
    """
    Combine per-source evidence into one verdict. Pure function, so the policy can be
    tested without a database.

    exact_hits: (copy_id, source_id) pairs for byte-identical stored copies.
    """
    if exact_hits:
        copy_id, source_id = exact_hits[0]
        reasons = ["The uploaded file is byte-identical to a stored copy."]
        if len(exact_hits) > 1:
            reasons.append(f"{len(exact_hits)} stored copies are byte-identical; the first is reported.")
        return Decision(VERDICT_EXACT, source_id, copy_id, 1.0, reasons)

    evaluated = [e for e in evidences if e.outcome != NOT_EVALUABLE]
    matches = [e for e in evaluated if e.outcome == Outcome.MATCH.value]
    collusion = [e for e in evaluated if e.outcome == Outcome.COLLUSION_SUSPECTED.value]

    if len(matches) == 1:
        e = matches[0]
        failures: list[str] = []
        if e.confidence < settings.attribution_min_confidence:
            failures.append(
                f"Decoder confidence {e.confidence:.2f} is below the required "
                f"{settings.attribution_min_confidence:.2f}."
            )
        if e.margin is not None and e.margin < settings.attribution_min_margin:
            failures.append(
                f"Separation from the next candidate ({e.margin:.3f}) is below the required "
                f"{settings.attribution_min_margin:.3f}."
            )
        if failures:
            return Decision(
                VERDICT_INCONCLUSIVE,
                None,
                None,
                e.confidence,
                failures + ["A candidate was found, but the evidence does not meet the policy for naming it."],
            )
        return Decision(
            VERDICT_PROBABLE,
            e.source_id,
            e.best_copy_id,
            e.confidence,
            [
                "One source image decodes to exactly one registered payload.",
                "Decoder confidence and separation from other candidates meet the policy thresholds.",
                "Treat this as a lead for human review, not as proof of identity or wrongdoing.",
            ],
        )

    if len(matches) > 1:
        return Decision(
            VERDICT_INCONCLUSIVE,
            None,
            None,
            0.0,
            [
                "Several source images decode to registered payloads.",
                "The investigation cannot choose one without more evidence.",
            ],
        )

    if collusion:
        return Decision(
            VERDICT_COLLUSION,
            None,
            None,
            0.0,
            [
                "Several registered payloads are detectable in this image, which suggests a combined copy.",
                "Treat every accused candidate as a lead to review, not as a finding.",
            ],
        )

    if not evaluated:
        return Decision(
            VERDICT_INCONCLUSIVE,
            None,
            None,
            0.0,
            ["No registered source image with copies could be evaluated."],
        )

    if all(e.outcome == Outcome.NO_MATCH.value for e in evaluated):
        return Decision(
            VERDICT_NO_MATCH,
            None,
            None,
            0.0,
            ["No registered payload was recovered from this image."],
        )

    return Decision(
        VERDICT_INCONCLUSIVE,
        None,
        None,
        0.0,
        [
            "Decoding did not produce a reliable attribution.",
            "The image may be unmarked, heavily altered, or from an unregistered source.",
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
    raster = decode_raster(data)
    height, width = raster.rgb.shape[:2]
    leak_sha = hashlib.sha256(data).hexdigest()

    limit = _pixel_limit()
    within_limit = height * width <= limit

    exact_copies, exact_meta = _exact_matches(db, storage, leak_sha)
    sources, sources_truncated = _candidate_sources(db)

    evidences: list[SourceEvidence] = []
    for source, copies in sources:
        if within_limit:
            evidences.append(_evaluate_source(source, copies, raster.rgb))
        else:
            evidences.append(
                _not_evaluable(
                    source,
                    copies[0].scheme,
                    f"Image has {height * width:,} pixels; the {settings.watermark_engine} engine limit is {limit:,}",
                )
            )

    decision = decide(evidences, [(c.id, c.source_id) for c in exact_copies])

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

    investigation_id = new_uuid()
    storage_key = f"investigations/{investigation_id}.{info.extension}"
    storage.put(storage_key, data)

    result = {
        "reasons": decision.reasons,
        "disclaimer": DISCLAIMER,
        "requires_review": True,
        "matched_copy": matched_copy,
        "exact_check": exact_meta,
        "sources": [asdict(e) for e in evidences],
        "sources_truncated": sources_truncated,
        "pixel_limit": limit,
        "image_pixels": height * width,
    }

    investigation = Investigation(
        id=investigation_id,
        filename=filename,
        file_sha256=leak_sha,
        created_by=actor,
        width=width,
        height=height,
        engine=settings.watermark_engine,
        verdict=decision.verdict,
        confidence=round(decision.confidence, 4),
        source_id=decision.source_id,
        copy_id=decision.copy_id,
        sources_evaluated=sum(1 for e in evidences if e.outcome != NOT_EVALUABLE),
        storage_key=storage_key,
        result=result,
    )
    db.add(investigation)
    db.add(
        AuditLog(
            action="leak.investigate",
            entity_type="investigation",
            entity_id=investigation_id,
            summary=f"Investigation {investigation_id[:8]} completed with verdict '{decision.verdict}'",
            actor=actor,
        )
    )

    try:
        db.commit()
    except Exception:
        db.rollback()
        storage.delete(storage_key)
        raise

    db.refresh(investigation)
    return investigation
