from datetime import datetime, timezone
from io import BytesIO
from types import SimpleNamespace

from fastapi.testclient import TestClient
from PIL import Image

from app.api.deps import get_current_user
from app.database.models import Investigation
from app.database.session import get_db
from app.main import app
from app.services.storage import LocalStorage, get_storage


class _Session:
    def __init__(self, investigation):
        self.investigation = investigation

    def get(self, model, key):
        if model is Investigation and key == self.investigation.id:
            return self.investigation
        return None

    def scalars(self, _statement):
        return SimpleNamespace(all=lambda: [self.investigation])


def _fixture(tmp_path):
    storage = LocalStorage(tmp_path / "storage")
    image = Image.new("RGB", (96, 64), color=(80, 120, 160))
    encoded = BytesIO()
    image.save(encoded, format="PNG")
    image_data = encoded.getvalue()
    storage_key = "investigations/endpoint/suspicious.png"
    visual_key = "investigations/endpoint-test/visuals/four_panel.png"
    storage.put(storage_key, image_data)
    storage.put(visual_key, image_data)
    investigation = SimpleNamespace(
        id="endpoint-test",
        result={
            "visual_evidence": {
                "images": {
                    "four_panel": {"storage_key": visual_key},
                },
            },
        },
        source_id=None,
        copy_id=None,
        storage_key=storage_key,
        filename="suspicious.png",
        file_sha256="b" * 64,
        verdict="inconclusive",
        confidence=0.25,
        sources_evaluated=0,
        engine="dct-qim-v3",
        created_by="test",
        width=96,
        height=64,
        created_at=datetime.now(timezone.utc),
    )
    return investigation, storage


def test_report_endpoint_requires_auth_and_supports_custom_options(tmp_path):
    investigation, storage = _fixture(tmp_path)
    db = _Session(investigation)
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_storage] = lambda: storage
    try:
        with TestClient(app) as client:
            unauthorized = client.get("/api/investigations/endpoint-test/report")
            unauthorized_list = client.get("/api/investigations")
            unauthorized_detail = client.get("/api/investigations/endpoint-test")
            unauthorized_visual = client.get(
                "/api/investigations/endpoint-test/visuals/four_panel"
            )
            assert unauthorized.status_code == 401
            assert unauthorized_list.status_code == 401
            assert unauthorized_detail.status_code == 401
            assert unauthorized_visual.status_code == 401

            investigator = lambda: SimpleNamespace(
                username="test-investigator",
                role="investigator",
            )
            app.dependency_overrides[get_current_user] = investigator

            listing = client.get("/api/investigations")
            detail = client.get("/api/investigations/endpoint-test")
            visual = client.get(
                "/api/investigations/endpoint-test/visuals/four_panel"
            )
            assert listing.status_code == 200
            assert detail.status_code == 200
            assert visual.status_code == 200
            assert visual.content == storage.get(
                "investigations/endpoint-test/visuals/four_panel.png"
            )

            detailed = client.get("/api/investigations/endpoint-test/report")
            assert detailed.status_code == 200
            assert detailed.headers["content-type"] == "application/pdf"
            assert detailed.content.startswith(b"%PDF")

            concise = client.get(
                "/api/investigations/endpoint-test/report",
                params=[
                    ("detail", "concise"),
                    ("sections", "overview"),
                    ("sections", "visual_comparison"),
                ],
            )
            assert concise.status_code == 200
            assert len(detailed.content) > len(concise.content)

            invalid = client.get(
                "/api/investigations/endpoint-test/report",
                params={"sections": "not-a-report-section"},
            )
            assert invalid.status_code == 422

            app.dependency_overrides[get_current_user] = lambda: SimpleNamespace(
                username="test-viewer",
                role="viewer",
            )
            forbidden = client.get("/api/investigations")
            forbidden_visual = client.get(
                "/api/investigations/endpoint-test/visuals/four_panel"
            )
            assert forbidden.status_code == 403
            assert forbidden_visual.status_code == 403
    finally:
        app.dependency_overrides.pop(get_current_user, None)
        app.dependency_overrides.pop(get_db, None)
        app.dependency_overrides.pop(get_storage, None)
