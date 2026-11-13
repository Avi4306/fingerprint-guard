import os
import secrets
from functools import lru_cache

from app.core.config import settings


@lru_cache
def load_master_key() -> bytes:
    """
    Master secret for deriving watermark keys.
    Order: WATERMARK_SECRET env var, then the key file, then a newly created key file.
    """
    if settings.watermark_secret:
        key = bytes.fromhex(settings.watermark_secret)
        if len(key) < 32:
            raise RuntimeError("WATERMARK_SECRET must be at least 32 bytes (64 hex characters)")
        return key

    path = settings.watermark_key_file
    if path.exists():
        return path.read_bytes()

    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_bytes(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(key)
    return key
