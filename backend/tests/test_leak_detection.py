from dataclasses import dataclass

from app.services.leak_detection import (
    NOT_EVALUABLE,
    VERDICT_COLLUSION,
    VERDICT_EXACT,
    VERDICT_INCONCLUSIVE,
    VERDICT_NO_MATCH,
    VERDICT_PROBABLE,
    SourceEvidence,
    decide,
)


@dataclass
class MockCopy:
    id: str
    source_id: str


def evidence(outcome: str, conf: float = 0.9, margin: float | None = 0.3, source_id: str = "s1") -> SourceEvidence:
    return SourceEvidence(
        source_id=source_id,
        source_title="Title",
        scheme="dct-qim-v3",
        outcome=outcome,
        confidence=conf,
        effective_bits=64,
        threshold=None,
        margin=margin,
        best_copy_id=f"copy-{source_id}",
        ranked=[{"recipient_id": "r1", "copy_id": f"copy-{source_id}"}],
        notes=[],
    )


# ---------- Policy (pure) ----------

def test_exact_hit_takes_precedence():
    hit = MockCopy(id="copy-9", source_id="s9")
    d = decide([evidence("match")], [hit])
    assert d.verdict == VERDICT_EXACT
    assert d.copy_id == "copy-9"
    assert d.confidence == 1.0


def test_single_confident_match_is_probable():
    d = decide(
        [evidence("match"), evidence("no_match", source_id="s2")],
        [],
    )
    assert d.verdict == VERDICT_PROBABLE
    assert d.source_id == "s1"
    assert d.copy_id == "copy-s1"


def test_multiple_matches_are_inconclusive():
    d = decide(
        [
            evidence("match", source_id="s1"),
            evidence("match", source_id="s2"),
        ],
        [],
    )
    assert d.verdict == VERDICT_INCONCLUSIVE


def test_collusion_names_no_one():
    d = decide([evidence("collusion_suspected")], [])
    assert d.verdict == VERDICT_COLLUSION
    assert d.copy_id is None
    assert d.source_id is None


def test_all_no_match_is_no_match():
    d = decide([evidence("no_match")], [])
    assert d.verdict == VERDICT_NO_MATCH


def test_nothing_evaluable_is_inconclusive():
    d = decide([evidence(NOT_EVALUABLE)], [])
    assert d.verdict == VERDICT_INCONCLUSIVE


def test_no_sources_at_all_is_inconclusive():
    assert decide([], []).verdict == VERDICT_INCONCLUSIVE
