import io

import numpy as np
from PIL import Image

from app.services.attribution import Candidate, Outcome, match_rs, match_tardos
from app.services.fingerprint_codes import (
    SCHEME_RS,
    SCHEME_TARDOS,
    PayloadAssigner,
    ReedSolomonScheme,
    TardosScheme,
    tardos_length_bound,
)

KEY = b"k" * 32


def to_bits(payload: str) -> list[int]:
    return [int(ch) for ch in payload]


def corrupt_bytes(bits: list[int], positions: list[int]) -> list[int]:
    """Flip every bit of the given bytes, which is a true symbol error."""
    out = list(bits)
    for pos in positions:
        for k in range(8):
            out[8 * pos + k] ^= 1
    return out


def textured_png(seed: int = 0, size: tuple[int, int] = (128, 96)) -> bytes:
    rng = np.random.default_rng(seed)
    w, h = size
    ramp = np.arange(w, dtype=np.float64)[None, :, None] * (255.0 / w)
    base = np.broadcast_to(ramp * np.array([1.0, 0.6, 0.3]) + 40.0, (h, w, 3))
    rgb = np.clip(base + rng.normal(0.0, 8.0, size=(h, w, 3)), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


# ---------- Reed-Solomon ----------

def test_rs_roundtrip_across_index_range():
    rs = ReedSolomonScheme(64, 4)
    for index in [0, 1, 255, 256, 123456, rs.capacity - 1]:
        decoded = rs.decode(to_bits(rs.encode(index)), [1.0] * 64, 0.2)
        assert decoded.ok and decoded.index == index


def test_rs_corrects_two_corrupted_bytes():
    rs = ReedSolomonScheme(64, 4)
    bits = corrupt_bytes(to_bits(rs.encode(4242)), [0, 5])
    decoded = rs.decode(bits, [1.0] * 64, 0.2)
    assert decoded.ok and decoded.index == 4242


def test_rs_recovers_four_unreliable_bytes_as_erasures():
    rs = ReedSolomonScheme(64, 4)
    bits = corrupt_bytes(to_bits(rs.encode(777)), [1, 2, 3, 4])
    confidence = [1.0] * 64
    for i in range(8, 40):
        confidence[i] = 0.0
    decoded = rs.decode(bits, confidence, 0.2)
    assert decoded.ok and decoded.index == 777


def test_rs_too_many_errors_never_returns_the_original_index():
    rs = ReedSolomonScheme(64, 4)
    bits = corrupt_bytes(to_bits(rs.encode(77)), [0, 1, 2, 3])
    decoded = rs.decode(bits, [1.0] * 64, 0.2)
    assert not decoded.ok or decoded.index != 77


# ---------- Tardos ----------

def test_tardos_biases_respect_cutoff():
    scheme = TardosScheme(KEY, "src", 256, cutoff=0.05)
    assert all(0.05 - 1e-9 <= p <= 0.95 + 1e-9 for p in scheme.biases)


def test_tardos_codewords_are_deterministic_and_distinct():
    scheme = TardosScheme(KEY, "src", 256)
    assert scheme.codeword("rcp_a") == scheme.codeword("rcp_a")
    assert scheme.codeword("rcp_a") != scheme.codeword("rcp_b")


def test_tardos_codewords_depend_on_source():
    assert TardosScheme(KEY, "src1", 256).codeword("rcp_a") != TardosScheme(KEY, "src2", 256).codeword("rcp_a")


def test_tardos_identifies_single_leaker_among_many():
    scheme = TardosScheme(KEY, "src", 256, cutoff=0.05)
    candidates = [Candidate(f"c{i}", f"rcp_{i}", scheme.codeword(f"rcp_{i}")) for i in range(30)]
    leaked = candidates[7]
    result = match_tardos(scheme, to_bits(leaked.payload), [1.0] * 256, candidates, 0.2, fpr=1e-3)
    assert result.outcome == Outcome.MATCH
    assert result.ranked[0].copy_id == "c7"


def test_tardos_collusion_accuses_at_least_one_colluder():
    scheme = TardosScheme(KEY, "src", 512, cutoff=0.05)
    candidates = [Candidate(f"c{i}", f"rcp_{i}", scheme.codeword(f"rcp_{i}")) for i in range(40)]
    colluders = [candidates[1], candidates[5], candidates[9]]

    # Marking assumption: where colluders agree, output that bit. Where they differ, output a random bit.
    rng = np.random.default_rng(0)
    rows = [to_bits(c.payload) for c in colluders]
    forged = []
    for j in range(512):
        column = [row[j] for row in rows]
        forged.append(column[0] if len(set(column)) == 1 else int(rng.integers(0, 2)))

    result = match_tardos(scheme, forged, [1.0] * 512, candidates, 0.2, fpr=1e-3)
    accused = {r.copy_id for r in result.ranked if r.accused}
    assert accused & {"c1", "c5", "c9"}


def test_tardos_length_bound_shows_64_bits_is_short():
    assert tardos_length_bound(100, 3, 1e-6) > tardos_length_bound(100, 2, 1e-6)
    assert tardos_length_bound(100, 2, 1e-6) > 64


# ---------- Matching ----------

def test_match_rs_finds_registered_index():
    rs = ReedSolomonScheme(64, 4)
    candidates = [Candidate(f"c{i}", f"rcp_{i}", rs.encode(i), index=i) for i in range(10)]
    result = match_rs(rs, to_bits(candidates[3].payload), [1.0] * 64, candidates, 0.2)
    assert result.outcome == Outcome.MATCH
    assert result.ranked[0].copy_id == "c3"
    assert result.ranked[0].accused


def test_match_rs_unregistered_index_is_no_match():
    rs = ReedSolomonScheme(64, 4)
    candidates = [Candidate("c0", "rcp_0", rs.encode(0), index=0)]
    result = match_rs(rs, to_bits(rs.encode(999)), [1.0] * 64, candidates, 0.2)
    assert result.outcome == Outcome.NO_MATCH


def test_match_rs_undecodable_is_not_a_match():
    rs = ReedSolomonScheme(64, 4)
    candidates = [Candidate("c0", "rcp_0", rs.encode(5), index=5)]
    bits = corrupt_bytes(to_bits(rs.encode(5)), [0, 1, 2, 3, 4, 5])
    result = match_rs(rs, bits, [1.0] * 64, candidates, 0.2)
    assert result.outcome != Outcome.MATCH


# ---------- Assignment ----------

def test_assigner_rs_is_unique_sequential_and_decodable():
    rs = ReedSolomonScheme(64, 4)
    assigner = PayloadAssigner(
        scheme=SCHEME_RS, source_id="src", key=KEY, payload_bits=64,
        taken=set(), used_indexes=set(),
    )
    assigned = [assigner.assign(f"rcp_{i}") for i in range(5)]
    payloads = [p for p, _ in assigned]
    indexes = [i for _, i in assigned]
    assert len(set(payloads)) == 5
    assert indexes == [0, 1, 2, 3, 4]
    assert all(rs.decode(to_bits(p), [1.0] * 64, 0.2).index == i for p, i in assigned)


def test_assigner_skips_already_used_indexes():
    assigner = PayloadAssigner(
        scheme=SCHEME_RS, source_id="src", key=KEY, payload_bits=64,
        taken=set(), used_indexes={0, 1},
    )
    _, index = assigner.assign("rcp_new")
    assert index == 2


def test_assigner_tardos_codewords_are_unique_within_source():
    assigner = PayloadAssigner(
        scheme=SCHEME_TARDOS, source_id="src", key=KEY, payload_bits=64,
        taken=set(), used_indexes=set(),
    )
    words = [assigner.assign(f"rcp_{i}")[0] for i in range(20)]
    assert len(set(words)) == 20
    assert all(len(w) == 64 for w in words)


# ---------- API ----------

def test_embed_records_rs_scheme_on_each_copy(client):
    source = client.post(
        "/api/images/upload",
        files={"file": ("s.png", textured_png(), "image/png")},
        data={"title": "Scheme source"},
    ).json()["id"]
    recipients = [
        client.post("/api/recipients/create", json={"display_name": name}).json()["id"]
        for name in ["Ann", "Ben"]
    ]
    body = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source, "recipient_ids": recipients},
    ).json()

    assert body["created_count"] == 2
    assert all(item["fingerprint"]["scheme"] == "rs" for item in body["results"])
