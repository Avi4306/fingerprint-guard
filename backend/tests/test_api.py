import pytest
from app.utils.passwords import hash_password, verify_password


def upload(client, data: bytes, filename="photo.png", mime="image/png", title="Test photo", **extra):
    return client.post(
        "/api/images/upload",
        files={"file": (filename, data, mime)},
        data={"title": title, **extra},
    )


# ---------- Image upload ----------

def test_upload_png_succeeds(client, image_factory):
    res = upload(client, image_factory("PNG"))
    assert res.status_code == 201
    body = res.json()
    assert body["width"] == 256 and body["height"] == 256
    assert body["mime_type"] == "image/png"
    assert len(body["sha256"]) == 64


def test_upload_jpeg_and_webp_succeed(client, image_factory):
    assert upload(client, image_factory("JPEG"), filename="a.jpg", mime="image/jpeg").status_code == 201
    assert upload(client, image_factory("WEBP"), filename="a.webp", mime="image/webp").status_code == 201


def test_rejects_non_image_bytes(client):
    res = upload(client, b"definitely not an image")
    assert res.status_code == 422


def test_rejects_unsupported_format(client, image_factory):
    res = upload(client, image_factory("GIF"), filename="a.gif", mime="image/gif")
    assert res.status_code == 422
    assert "Unsupported image format" in res.json()["detail"]


def test_rejects_oversized_upload(client, image_factory, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "max_upload_bytes", 100)
    res = upload(client, image_factory("PNG"))
    assert res.status_code == 422
    assert "upload limit" in res.json()["detail"]


def test_duplicate_upload_is_rejected(client, image_factory):
    data = image_factory("PNG")
    assert upload(client, data).status_code == 201
    assert upload(client, data).status_code == 409


def test_download_returns_original_bytes(client, image_factory):
    data = image_factory("PNG")
    image_id = upload(client, data).json()["id"]
    res = client.get(f"/api/images/{image_id}/file")
    assert res.status_code == 200
    assert res.content == data


def test_unknown_image_returns_404(client):
    assert client.get("/api/images/does-not-exist").status_code == 404


# ---------- Recipients ----------

def test_create_and_list_recipient(client):
    res = client.post(
        "/api/recipients/create",
        json={"display_name": "Alice", "email": "alice@example.com", "notes": "Partner"},
    )
    assert res.status_code == 201
    body = res.json()
    assert body["reference"].startswith("rcp_")
    assert body["copy_count"] == 0

    listing = client.get("/api/recipients").json()
    assert [r["display_name"] for r in listing] == ["Alice"]


def test_recipient_validation(client):
    assert client.post("/api/recipients/create", json={"display_name": ""}).status_code == 422
    bad_email = {"display_name": "Bob", "email": "not-an-email"}
    assert client.post("/api/recipients/create", json=bad_email).status_code == 422


# ---------- Dashboard ----------

def test_dashboard_reflects_activity(client, image_factory):
    upload(client, image_factory("PNG"))
    client.post("/api/recipients/create", json={"display_name": "Carol"})

    data = client.get("/api/dashboard").json()
    assert data["stats"] == {
        "total_images": 1,
        "total_recipients": 1,
        "total_copies": 0,
        "total_investigations": 0,
        "successful_detections": 0,
    }

    actions = [entry["action"] for entry in data["recent_activity"]]
    assert "image.upload" in actions
    assert "recipient.create" in actions


# ---------- Authentication & Permissions ----------

def test_health_is_public(anon_client):
    assert anon_client.get("/api/health").status_code == 200


@pytest.mark.parametrize(
    "path", ["/api/dashboard", "/api/recipients", "/api/investigations", "/api/fingerprints", "/api/auth/me"]
)
def test_protected_routes_require_authentication(anon_client, path):
    assert anon_client.get(path).status_code == 401


def test_invalid_token_is_rejected(anon_client):
    res = anon_client.get("/api/recipients", headers={"Authorization": "Bearer not-a-real-token"})
    assert res.status_code == 401


def test_scrypt_password_hashing():
    pw = "my-secret-password"
    hashed = hash_password(pw)
    assert hashed != pw
    assert verify_password(pw, hashed) is True
    assert verify_password("wrong-password", hashed) is False
