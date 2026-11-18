import io
from datetime import datetime, timedelta, timezone

import pytest
from PIL import Image
from sqlalchemy import select

from app.core.config import Settings, settings, validate_for_production
from app.database.models import AuditLog, AuthSession
from app.database.session import SessionLocal
from app.utils import validation
from app.utils.passwords import hash_password, verify_password
from app.utils.validation import ImageValidationError, inspect_image

PW = "correct-horse-battery"


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (120, 40, 200)).save(buf, format="PNG")
    return buf.getvalue()


def make_user(username: str, role: str) -> None:
    from app.services.auth import create_user

    with SessionLocal() as db:
        create_user(db, username, PW, role)


# ---------- Authentication ----------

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


def test_login_with_wrong_password_fails(anon_client):
    make_user("dana", "viewer")
    res = anon_client.post("/api/auth/login", json={"username": "dana", "password": "wrong-password-here"})
    assert res.status_code == 401


def test_login_returns_working_token(anon_client):
    make_user("gus", "viewer")
    res = anon_client.post("/api/auth/login", json={"username": "gus", "password": PW})
    assert res.status_code == 200
    token = res.json()["access_token"]
    me = anon_client.get("/api/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me.json()["username"] == "gus"


def test_logout_revokes_token(clients):
    c = clients("admin")
    assert c.post("/api/auth/logout").status_code == 200
    assert c.get("/api/auth/me").status_code == 401


def test_expired_session_is_rejected(clients):
    c = clients("viewer")
    with SessionLocal() as db:
        for row in db.scalars(select(AuthSession)).all():
            row.expires_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        db.commit()
    assert c.get("/api/auth/me").status_code == 401


def test_tokens_are_stored_only_as_hashes(clients):
    c = clients("viewer")
    token = c.headers["Authorization"].split()[1]
    with SessionLocal() as db:
        stored = [row.token_hash for row in db.scalars(select(AuthSession)).all()]
    assert token not in stored
    assert all(len(h) == 64 for h in stored)


def test_account_locks_after_repeated_failures(anon_client):
    make_user("erin", "viewer")
    for _ in range(5):
        res = anon_client.post("/api/auth/login", json={"username": "erin", "password": "wrong-password-here"})
        assert res.status_code == 401
    res = anon_client.post("/api/auth/login", json={"username": "erin", "password": PW})
    assert res.status_code == 401
    assert "locked" in res.json()["detail"].lower()


def test_deactivated_user_loses_access_immediately(clients):
    admin = clients("admin")
    victim = clients("viewer")
    assert victim.get("/api/auth/me").status_code == 200

    user_id = next(u["id"] for u in admin.get("/api/auth/users").json() if u["username"] == "viewer-user")
    res = admin.patch(f"/api/auth/users/{user_id}", json={"is_active": False})
    assert res.status_code == 200
    assert victim.get("/api/auth/me").status_code == 401


def test_admin_cannot_deactivate_own_account(clients):
    admin = clients("admin")
    me = admin.get("/api/auth/me").json()
    res = admin.patch(f"/api/auth/users/{me['id']}", json={"is_active": False})
    assert res.status_code == 422


def test_failed_logins_are_audited(anon_client):
    make_user("fay", "viewer")
    anon_client.post("/api/auth/login", json={"username": "fay", "password": "wrong-password-here"})
    with SessionLocal() as db:
        rows = db.scalars(
            select(AuditLog).where(AuditLog.action == "auth.login", AuditLog.outcome == "denied")
        ).all()
    assert any(r.actor == "fay" for r in rows)


# ---------- Passwords ----------

def test_passwords_are_hashed_with_scrypt():
    stored = hash_password(PW)
    assert stored.startswith("scrypt$")
    assert PW not in stored
    assert verify_password(PW, stored)
    assert not verify_password("a-different-password", stored)


def test_short_passwords_are_rejected(clients):
    admin = clients("admin")
    res = admin.post("/api/auth/users", json={"username": "short", "password": "tiny", "role": "viewer"})
    assert res.status_code == 422


# ---------- Authorization ----------

def test_viewer_can_read_dashboard_but_not_sensitive_data(clients):
    viewer = clients("viewer")
    assert viewer.get("/api/dashboard").status_code == 200
    assert viewer.get("/api/recipients").status_code == 403
    assert viewer.get("/api/investigations").status_code == 403


def test_viewer_cannot_download_originals(clients):
    admin = clients("admin")
    image_id = admin.post(
        "/api/images/upload",
        files={"file": ("a.png", _png(), "image/png")},
        data={"title": "Private"},
    ).json()["id"]
    viewer = clients("viewer")
    assert viewer.get(f"/api/images/{image_id}/file").status_code == 403


def test_investigator_cannot_extract_payloads_or_manage_users(clients):
    inv = clients("investigator")
    assert inv.get("/api/auth/users").status_code == 403
    res = inv.post(
        "/api/fingerprints/extract",
        files={"file": ("a.png", b"x", "image/png")},
        data={"source_id": "missing"},
    )
    assert res.status_code == 403


def test_admin_passes_authorization_on_extract(clients):
    admin = clients("admin")
    res = admin.post(
        "/api/fingerprints/extract",
        files={"file": ("a.png", b"x", "image/png")},
        data={"source_id": "missing"},
    )
    # 404 means authorization succeeded and the lookup then failed.
    assert res.status_code == 404


def test_viewer_cannot_run_investigations(clients):
    viewer = clients("viewer")
    res = viewer.post("/api/leaks/detect", files={"file": ("l.png", _png(), "image/png")})
    assert res.status_code == 403


def test_investigation_records_who_ran_it(clients):
    inv = clients("investigator")
    res = inv.post("/api/leaks/detect", files={"file": ("l.png", _png(), "image/png")})
    assert res.status_code == 201
    assert res.json()["created_by"] == "investigator-user"


# ---------- Abuse controls ----------

def test_detection_is_rate_limited(client, monkeypatch):
    monkeypatch.setattr(settings, "detect_rate_limit", 2)
    data = _png()
    for _ in range(2):
        assert client.post("/api/leaks/detect", files={"file": ("l.png", data, "image/png")}).status_code == 201
    res = client.post("/api/leaks/detect", files={"file": ("l.png", data, "image/png")})
    assert res.status_code == 429
    assert "Retry-After" in res.headers


def test_login_is_rate_limited_per_ip(anon_client, monkeypatch):
    monkeypatch.setattr(settings, "login_rate_limit", 3)
    for _ in range(3):
        anon_client.post("/api/auth/login", json={"username": "nobody", "password": "x"})
    res = anon_client.post("/api/auth/login", json={"username": "nobody", "password": "x"})
    assert res.status_code == 429


def test_oversized_pixel_count_is_rejected(image_factory, monkeypatch):
    monkeypatch.setattr(validation, "MAX_PIXELS", 1000)
    with pytest.raises(ImageValidationError):
        inspect_image(image_factory("PNG", size=(64, 48)), 10**7)


def test_security_headers_are_present(anon_client):
    res = anon_client.get("/api/health")
    assert res.headers["X-Content-Type-Options"] == "nosniff"
    assert res.headers["X-Frame-Options"] == "DENY"
    assert "no-store" in res.headers["Cache-Control"]


# ---------- Production configuration ----------

def test_production_refuses_weak_configuration():
    weak = Settings(
        app_env="production",
        watermark_secret="",
        database_url="sqlite:///./x.db",
        cors_origins=["*"],
    )
    with pytest.raises(RuntimeError) as exc:
        validate_for_production(weak)
    message = str(exc.value)
    assert "WATERMARK_SECRET" in message
    assert "PostgreSQL" in message
    assert "CORS" in message


def test_development_accepts_default_configuration():
    validate_for_production(Settings(app_env="development"))
