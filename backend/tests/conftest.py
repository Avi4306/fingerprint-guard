import contextlib
import io
import os
import tempfile

# Configure settings before the app is imported.
_TMP = tempfile.mkdtemp(prefix="fg-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{_TMP}/test.db"
os.environ["STORAGE_ROOT"] = os.path.join(_TMP, "storage")
os.environ["LEAKPROOF_DATA_DIR"] = os.path.join(_TMP, "leakproof")
os.environ["WATERMARK_SECRET"] = "0a12fa5673f7a43eebb2d0198f39a8e970acc601efe091e461a2fd7864adbc99"
os.environ["APP_ENV"] = "test"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from app.database.session import Base, SessionLocal, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.services.auth import create_user  # noqa: E402
from app.services.rate_limit import limiter  # noqa: E402

TEST_PASSWORD = "correct-horse-battery"


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield


@pytest.fixture(autouse=True)
def fresh_limits():
    limiter.reset()
    yield
    limiter.reset()


@pytest.fixture
def anon_client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def clients():
    """Factory: clients("viewer") returns a TestClient signed in with a user of that role."""
    stack = contextlib.ExitStack()

    def make(role: str) -> TestClient:
        username = f"{role}-user"
        with SessionLocal() as db:
            create_user(db, username, TEST_PASSWORD, role)
        c = stack.enter_context(TestClient(app))
        res = c.post("/api/auth/login", json={"username": username, "password": TEST_PASSWORD})
        assert res.status_code == 200, res.text
        c.headers["Authorization"] = f"Bearer {res.json()['access_token']}"
        return c

    yield make
    stack.close()


@pytest.fixture
def client(clients):
    return clients("admin")


@pytest.fixture
def image_factory():
    def make(fmt: str = "PNG", size=(256, 256), color=(120, 40, 200)) -> bytes:
        buf = io.BytesIO()
        Image.new("RGB", size, color).save(buf, format=fmt)
        return buf.getvalue()

    return make
