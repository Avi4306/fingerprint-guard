"""
Matching a decoded payload against registered candidates.

This module only ranks and classifies. It does not decide who leaked the image.
The leak_detection policy decides what, if anything, may be named.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from app.services.fingerprint_codes import SCHEME_RS, SCHEME_TARDOS, ReedSolomonScheme, TardosScheme

MIN_RELIABLE_BITS = 16


class Outcome(str, Enum):
    MATCH = "match"
    COLLUSION_SUSPECTED = "collusion_suspected"
    INCONCLUSIVE = "inconclusive"
    NO_MATCH = "no_match"


@dataclass(frozen=True)
class Candidate:
    copy_id: str
    recipient_reference: str
    payload: str
    index: int | None = None


@dataclass(frozen=True)
class CandidateScore:
    copy_id: str
    recipient_reference: str
    value: float
    accused: bool


@dataclass(frozen=True)
class MatchResult:
    outcome: Outcome
    scheme: str
    statistic: str  # "hamming_distance" (rs) or "tardos_score" (tardos)
    threshold: float | None
    effective_bits: int
    ranked: list[CandidateScore]
    notes: list[str] = field(default_factory=list)


def _hamming(bits: list[int], payload: str) -> int:
    return sum(1 for b, ch in zip(bits, payload) if b != int(ch))


def match_rs(
    rs: ReedSolomonScheme,
    bits: list[int],
    confidences: list[float],
    candidates: list[Candidate],
    erasure_below: float,
) -> MatchResult:
    decoded = rs.decode(bits, confidences, erasure_below)
    matched_id: str | None = None
    notes: list[str] = []

    if not decoded.ok:
        notes.append(
            "Reed-Solomon decoding failed: too many corrupted or unreliable bytes. "
            "The image may be unmarked, heavily altered, or from a different engine."
        )
        outcome = Outcome.INCONCLUSIVE
    else:
        by_index = {c.index: c for c in candidates if c.index is not None}
        match = by_index.get(decoded.index)
        if match is None:
            notes.append("The decoded index is not registered for this source image.")
            outcome = Outcome.NO_MATCH
        else:
            matched_id = match.copy_id
            outcome = Outcome.MATCH
            notes.append(
                f"Decoded with {decoded.corrected_positions} corrected positions and "
                f"{decoded.erasures} unreliable bytes. Reed-Solomon can rarely decode to a wrong "
                "codeword, so confirm with other evidence before acting."
            )

    ranked = sorted(
        (
            CandidateScore(
                copy_id=c.copy_id,
                recipient_reference=c.recipient_reference,
                value=float(_hamming(bits, c.payload)),
                accused=c.copy_id == matched_id,
            )
            for c in candidates
        ),
        key=lambda r: r.value,
    )
    return MatchResult(
        outcome=outcome,
        scheme=SCHEME_RS,
        statistic="hamming_distance",
        threshold=None,
        effective_bits=len(bits),
        ranked=ranked,
        notes=notes,
    )


def match_tardos(
    tardos: TardosScheme,
    bits: list[int],
    confidences: list[float],
    candidates: list[Candidate],
    erasure_below: float,
    fpr: float,
) -> MatchResult:
    mask = [c >= erasure_below for c in confidences]
    effective = sum(mask)

    if effective < MIN_RELIABLE_BITS or not candidates:
        return MatchResult(
            outcome=Outcome.INCONCLUSIVE,
            scheme=SCHEME_TARDOS,
            statistic="tardos_score",
            threshold=None,
            effective_bits=effective,
            ranked=[],
            notes=[f"Only {effective} reliable bits were decoded; at least {MIN_RELIABLE_BITS} are needed."],
        )

    threshold = TardosScheme.threshold(effective, len(candidates), fpr)
    scored = [(c, tardos.score(bits, mask, c.payload)) for c in candidates]
    scored.sort(key=lambda t: t[1], reverse=True)

    ranked = [
        CandidateScore(
            copy_id=c.copy_id,
            recipient_reference=c.recipient_reference,
            value=s,
            accused=s > threshold,
        )
        for c, s in scored
    ]
    accused = [r for r in ranked if r.accused]

    notes = [
        "Scores are approximate. The threshold uses a normal approximation of the innocent distribution.",
    ]
    if len(accused) == 0:
        outcome = Outcome.INCONCLUSIVE
        notes.append(
            "No candidate exceeds the threshold. The image may be unmarked or degraded, "
            "or the source may not be registered."
        )
    elif len(accused) == 1:
        outcome = Outcome.MATCH
    else:
        outcome = Outcome.COLLUSION_SUSPECTED
        notes.append(
            f"{len(accused)} candidates exceed the threshold. Tardos codes accuse a coalition's members "
            "together with some innocent candidates, so the accused set is an upper bound."
        )

    return MatchResult(
        outcome=outcome,
        scheme=SCHEME_TARDOS,
        statistic="tardos_score",
        threshold=threshold,
        effective_bits=effective,
        ranked=ranked,
        notes=notes,
    )
