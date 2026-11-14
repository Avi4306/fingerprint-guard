"""Recipient-specific fingerprint generation (HMAC-SHA256)."""
import hashlib
import hmac
import json
import os
import secrets
from pathlib import Path

import numpy as np

from leakproof.config import PATHS, PAYLOAD_BITS



def load_or_create_secret(path=None) -> bytes:
    """Load the configured HMAC secret, or create a local secret as fallback."""
    configured = os.getenv("WATERMARK_SECRET", "").strip()

    if configured:
        try:
            secret = bytes.fromhex(configured)
        except ValueError:
            raise ValueError("WATERMARK_SECRET must contain valid hexadecimal characters")

        if len(configured) != 64 or len(secret) != 32:
            raise ValueError("WATERMARK_SECRET must be exactly 64 hex characters")

        return secret

    path = Path(path or PATHS.hmac_secret)

    if path.exists():
        return bytes.fromhex(path.read_text().strip())

    path.parent.mkdir(parents=True, exist_ok=True)
    secret = secrets.token_bytes(32)
    path.write_text(secret.hex())

    try:
        os.chmod(path, 0o600)
    except OSError:
        pass

    return secret


def generate_fingerprint(recipient: str, image_id: str, secret: bytes = None,
                         nbits: int = PAYLOAD_BITS) -> str:
    """Return the first `nbits` bits of HMAC-SHA256(secret, [image_id, recipient]) as hex.

    The message is JSON-encoded so ("a|b","c") and ("a","b|c") can never collide.
    """
    if nbits % 8 or not 8 <= nbits <= 256:
        raise ValueError("nbits must be a multiple of 8 between 8 and 256")
    secret = secret if secret is not None else load_or_create_secret()
    msg = json.dumps([image_id, recipient], separators=(",", ":")).encode()
    digest = hmac.new(secret, msg, hashlib.sha256).digest()
    return digest[: nbits // 8].hex()


def fingerprint_to_bits(fp_hex: str, nbits: int = PAYLOAD_BITS) -> np.ndarray:
    raw = np.frombuffer(bytes.fromhex(fp_hex), dtype=np.uint8)
    bits = np.unpackbits(raw)
    if len(bits) < nbits:
        raise ValueError("fingerprint shorter than requested payload")
    return bits[:nbits].astype(np.uint8)


def bits_to_hex(bits) -> str:
    bits = np.asarray(bits, dtype=np.uint8)
    pad = (-len(bits)) % 8
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    return np.packbits(bits).tobytes().hex()
