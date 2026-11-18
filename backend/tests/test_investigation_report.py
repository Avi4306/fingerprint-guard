from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace

from PIL import Image

from app.services.investigation_report import (
    _report_input,
    generate_investigation_report,
)
from app.services.storage import LocalStorage


class _EmptySession:
    def get(self, _model, _key):
        return None


def _investigation(storage):
    image = Image.new("RGB", (96, 64), color=(80, 120, 160))
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    storage.put("investigations/test/suspicious.png", encoded.getvalue())
    return SimpleNamespace(
        id="investigation-test",
        result={},
        source_id=None,
        copy_id=None,
        storage_key="investigations/test/suspicious.png",
        filename="suspicious.png",
        file_sha256="a" * 64,
        verdict="inconclusive",
        confidence=0.25,
        width=96,
        height=64,
        created_at=datetime.now(timezone.utc),
    )


def test_missing_embedding_evidence_is_explicit_and_pdf_options_render(tmp_path):
    storage = LocalStorage(tmp_path / "storage")
    investigation = _investigation(storage)
    db = _EmptySession()

    report_data = _report_input(
        investigation,
        db,
        storage,
        tmp_path / "materialized",
    )
    assert set(report_data["embedding_visuals"]["missing_images"]) == {
        "original",
        "watermarked",
        "pixel_change_mask",
        "pixel_difference_intensity",
        "pixel_difference_amplified",
    }

    detailed = generate_investigation_report(
        investigation,
        db,
        storage,
        sections=[
            "overview",
            "visual_comparison",
            "supporting_evidence",
            "watermark_statistics",
            "matching",
            "modifications",
            "cryptography",
            "metadata_forensics",
            "confidence_limitations",
            "next_steps",
        ],
        concise=False,
    )
    concise = generate_investigation_report(
        investigation,
        db,
        storage,
        sections=["overview", "visual_comparison"],
        concise=True,
    )

    assert detailed.startswith(b"%PDF")
    assert concise.startswith(b"%PDF")
    assert len(detailed) > len(concise)


def test_unattributed_source_watermark_rankings_are_included_as_candidates(tmp_path):
    storage = LocalStorage(tmp_path / "storage")
    investigation = _investigation(storage)
    investigation.result = {
        "sources": [{
            "source_id": "candidate-source",
            "source_title": "Candidate source",
            "outcome": "no_match",
            "confidence": 0.5,
            "ranked": [{
                "recipient_name": "Candidate recipient",
                "recipient_reference": "R-1",
                "matched_bits": 32,
                "total_bits": 64,
                "bra": 50.0,
                "p_value": 0.5,
            }],
            "watermark": {
                "extraction_method": "aligned",
                "strength": 0.2,
                "coherence": 0.1,
                "usable_block_fraction": 0.75,
                "verdict": {"status": "NOT_DETECTED"},
            },
        }],
    }

    report_data = _report_input(
        investigation,
        _EmptySession(),
        storage,
        tmp_path / "materialized",
    )

    evaluation = report_data["watermark"]["evaluations"][0]
    assert evaluation["source_title"] == "Candidate source"
    assert evaluation["ranked"][0]["recipient_id"] == "Candidate recipient"
    pdf = generate_investigation_report(
        investigation,
        _EmptySession(),
        storage,
        sections=["overview", "watermark_statistics"],
        concise=True,
    )
    assert pdf.startswith(b"%PDF")


def test_report_formats_json_safe_infinite_psnr(tmp_path):
    storage = LocalStorage(tmp_path / "storage")
    investigation = _investigation(storage)
    investigation.result = {
        "modification_analysis": {
            "metrics": {
                "aligned_vs_reference": {
                    "psnr": "Infinity",
                    "ssim": 1.0,
                },
            },
        },
    }

    pdf = generate_investigation_report(
        investigation,
        _EmptySession(),
        storage,
        sections=["visual_comparison"],
        concise=True,
    )

    assert pdf.startswith(b"%PDF")
