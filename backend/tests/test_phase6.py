import io

import numpy as np
from PIL import Image

from app.services.attribution import Outcome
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


def textured_png(seed: int = 0, size: tuple[int, int] = (128, 96)) -> bytes:
    rng = np.random.default_rng(seed)
    w, h = size
    ramp = np.arange(w, dtype=np.float64)[None, :, None] * (255.0 / w)
    base = np.broadcast_to(ramp * np.array([1.0, 0.6, 0.3]) + 40.0, (h, w, 3))
    noise = rng.normal(0.0, 8.0, size=(h, w, 3))
    rgb = np.clip(base + noise, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return buf.getvalue()


def evidence(outcome: str, conf: float = 0.9, margin: float | None = 0.3, source_id: str = "s1") -> SourceEvidence:
    return SourceEvidence(
        source_id=source_id,
        source_title="Title",
        scheme="rs",
        outcome=outcome,
        confidence=conf,
        effective_bits=64,
        threshold=None,
        margin=margin,
        best_copy_id=f"copy-{source_id}",
        ranked=[],
        notes=[],
    )


# ---------- Policy (pure) ----------

def test_exact_hit_takes_precedence():
    d = decide([evidence(Outcome.MATCH.value)], [("copy-9", "s9")])
    assert d.verdict == VERDICT_EXACT
    assert d.copy_id == "copy-9"
    assert d.confidence == 1.0


def test_single_confident_match_with_separation_is_probable():
    d = decide(
        [evidence(Outcome.MATCH.value), evidence(Outcome.NO_MATCH.value, source_id="s2")],
        [],
    )
    assert d.verdict == VERDICT_PROBABLE
    assert d.source_id == "s1"
    assert d.copy_id == "copy-s1"


def test_low_confidence_match_is_not_named():
    d = decide([evidence(Outcome.MATCH.value, conf=0.2)], [])
    assert d.verdict == VERDICT_INCONCLUSIVE
    assert d.copy_id is None


def test_small_margin_match_is_not_named():
    d = decide([evidence(Outcome.MATCH.value, margin=0.01)], [])
    assert d.verdict == VERDICT_INCONCLUSIVE
    assert d.copy_id is None


def test_multiple_matches_are_inconclusive():
    d = decide(
        [
            evidence(Outcome.MATCH.value, source_id="s1"),
            evidence(Outcome.MATCH.value, source_id="s2"),
        ],
        [],
    )
    assert d.verdict == VERDICT_INCONCLUSIVE


def test_collusion_names_no_one():
    d = decide([evidence(Outcome.COLLUSION_SUSPECTED.value)], [])
    assert d.verdict == VERDICT_COLLUSION
    assert d.copy_id is None
    assert d.source_id is None


def test_all_no_match_is_no_match():
    d = decide([evidence(Outcome.NO_MATCH.value)], [])
    assert d.verdict == VERDICT_NO_MATCH


def test_nothing_evaluable_is_inconclusive():
    d = decide([evidence(NOT_EVALUABLE)], [])
    assert d.verdict == VERDICT_INCONCLUSIVE


def test_no_sources_at_all_is_inconclusive():
    assert decide([], []).verdict == VERDICT_INCONCLUSIVE


# ---------- Pipeline (API) ----------

def _setup_copies(client, names: list[str]) -> tuple[str, list[str]]:
    source = client.post(
        "/api/images/upload",
        files={"file": ("src.png", textured_png(0), "image/png")},
        data={"title": "Investigation source"},
    ).json()["id"]
    recipients = [
        client.post("/api/recipients/create", json={"display_name": n}).json()["id"] for n in names
    ]
    body = client.post(
        "/api/fingerprints/embed",
        json={"source_id": source, "recipient_ids": recipients},
    ).json()
    return source, [item["fingerprint"]["id"] for item in body["results"]]


def _detect(client, data: bytes, filename: str = "leak.png"):
    return client.post("/api/leaks/detect", files={"file": (filename, data, "image/png")})


def test_byte_identical_copy_is_exact_match(client):
    _, copies = _setup_copies(client, ["Ann", "Ben"])
    leaked = client.get(f"/api/fingerprints/{copies[0]}/file").content

    res = _detect(client, leaked)
    assert res.status_code == 201, res.text
    body = res.json()
    assert body["verdict"] == VERDICT_EXACT
    assert body["copy_id"] == copies[0]
    assert body["result"]["requires_review"] is True


def test_reencoded_copy_is_probable_source(client):
    # Same pixels, different PNG compression: the byte hash differs, but the watermark is intact.
    _, copies = _setup_copies(client, ["Cy", "Dee"])
    original = client.get(f"/api/fingerprints/{copies[0]}/file").content
    img = Image.open(io.BytesIO(original))
    img.load()
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    leaked = buf.getvalue()
    assert leaked != original

    body = _detect(client, leaked).json()
    assert body["verdict"] == VERDICT_PROBABLE
    assert body["copy_id"] == copies[0]
    assert body["result"]["requires_review"] is True


def test_unmarked_image_is_not_attributed(client):
    _setup_copies(client, ["Eve", "Fay"])
    body = _detect(client, textured_png(seed=99)).json()
    assert body["verdict"] in {VERDICT_NO_MATCH, VERDICT_INCONCLUSIVE}
    assert body["copy_id"] is None


def test_investigation_with_no_registered_sources_is_inconclusive(client):
    body = _detect(client, textured_png(seed=5)).json()
    assert body["verdict"] == VERDICT_INCONCLUSIVE
    assert body["sources_evaluated"] == 0


def test_invalid_upload_is_rejected(client):
    res = client.post("/api/leaks/detect", files={"file": ("x.png", b"not an image", "image/png")})
    assert res.status_code == 422


def test_investigations_are_listed_and_retrievable(client):
    _, copies = _setup_copies(client, ["Gus"])
    leaked = client.get(f"/api/fingerprints/{copies[0]}/file").content
    created = _detect(client, leaked).json()

    listing = client.get("/api/investigations").json()
    assert [row["id"] for row in listing] == [created["id"]]

    detail = client.get(f"/api/investigations/{created['id']}").json()
    assert detail["verdict"] == VERDICT_EXACT
    assert detail["file_sha256"] == created["file_sha256"]
    assert "sources" in detail["result"]


def test_unknown_investigation_returns_404(client):
    assert client.get("/api/investigations/missing").status_code == 404


def test_dashboard_counts_successful_detections(client):
    _, copies = _setup_copies(client, ["Hal"])
    leaked = client.get(f"/api/fingerprints/{copies[0]}/file").content
    _detect(client, leaked)
    _detect(client, textured_png(seed=7))

    stats = client.get("/api/dashboard").json()["stats"]
    assert stats["total_investigations"] == 2
    assert stats["successful_detections"] == 1
