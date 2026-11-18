"""SHA-256 hashing, Ed25519 signing and verification of issuance records.

A record is a flat dict. Everything except the "signature" field is signed, using a
canonical JSON encoding (sorted keys, no whitespace) so verification never depends on
key order or formatting.
"""
import base64
import hashlib
import json
import os
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)

from leakproof.config import PATHS

REQUIRED_FIELDS = ("image_id", "recipient_id", "fingerprint", "image_hash", "timestamp")


# ---- hashing ----------------------------------------------------------------
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---- keys -------------------------------------------------------------------
def generate_keys(private_path=None, public_path=None, overwrite=False):
    """Create an Ed25519 key pair. Private key -> keys/, public key -> registry/."""
    private_path = Path(private_path or PATHS.private_key)
    public_path = Path(public_path or PATHS.public_key)
    if private_path.exists() and not overwrite:
        raise FileExistsError(f"{private_path} exists; pass overwrite=True to replace it")
    private_path.parent.mkdir(parents=True, exist_ok=True)
    public_path.parent.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    private_path.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    try:
        os.chmod(private_path, 0o600)
    except OSError:
        pass
    public_path.write_bytes(key.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo))
    return key



def load_or_create_keys(private_path=None, public_path=None):
    private_path = Path(private_path or PATHS.private_key)
    public_path = Path(public_path or PATHS.public_key)

    if not private_path.exists():
        if public_path.exists():
            raise RuntimeError(
                "Public key exists but private key is missing. "
                "Refusing to generate a new key pair."
            )
        return generate_keys(private_path, public_path)

    key = load_private_key(private_path)
    derived_public = key.public_key()

    if public_path.exists():
        existing_public = load_public_key(public_path)

        expected = derived_public.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo
        )
        actual = existing_public.public_bytes(
            serialization.Encoding.PEM,
            serialization.PublicFormat.SubjectPublicKeyInfo
        )

        if actual != expected:
            raise RuntimeError(
                "Private and public keys do not match. "
                "Refusing to continue."
            )
    else:
        public_path.parent.mkdir(parents=True, exist_ok=True)
        public_path.write_bytes(
            derived_public.public_bytes(
                serialization.Encoding.PEM,
                serialization.PublicFormat.SubjectPublicKeyInfo
            )
        )

    return key


def load_private_key(path=None) -> Ed25519PrivateKey:
    return serialization.load_pem_private_key(Path(path or PATHS.private_key).read_bytes(), None)


def load_public_key(path=None) -> Ed25519PublicKey:
    return serialization.load_pem_public_key(Path(path or PATHS.public_key).read_bytes())


# ---- records ----------------------------------------------------------------
def canonical_bytes(record: dict) -> bytes:
    body = {k: v for k, v in record.items() if k != "signature"}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def sign_record(record: dict, private_key=None) -> dict:
    """Return a copy of `record` with a base64 Ed25519 signature added."""
    missing = [f for f in REQUIRED_FIELDS if f not in record]
    if missing:
        raise ValueError(f"record is missing fields: {missing}")
    private_key = private_key or load_private_key()
    signed = {k: v for k, v in record.items() if k != "signature"}
    signed["signature"] = base64.b64encode(private_key.sign(canonical_bytes(signed))).decode()
    return signed


def verify_record(record: dict, public_key=None):
    """Return (ok, message). Never raises on malformed input."""
    try:
        public_key = public_key or load_public_key()
        sig_b64 = record.get("signature")
        if not sig_b64:
            return False, "No signature present"
        sig = base64.b64decode(sig_b64, validate=True)
        public_key.verify(sig, canonical_bytes(record))
        return True, "Signature valid"
    except InvalidSignature:
        return False, "Signature INVALID: record was modified or signed with a different key"
    except Exception as exc:  # malformed base64, missing key file, wrong types ...
        return False, f"Verification error: {type(exc).__name__}: {exc}"
