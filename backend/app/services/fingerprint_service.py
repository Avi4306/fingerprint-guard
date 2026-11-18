
import math
import io
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

import cv2
import numpy as np
from PIL import Image, ImageOps
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import AuditLog, FingerprintCopy, Recipient, SourceImage
from app.services.storage import StorageBackend
from app.utils.ids import new_uuid

from leakproof.config import PATHS, WM_DELTA, WM_VERSION, PAYLOAD_BITS
from leakproof.modules import crypto
from leakproof.modules.fingerprint import generate_fingerprint, load_or_create_secret
from leakproof.modules.watermark import (
    embed_watermark,
    embedding_change_visuals,
    extract_watermark,
    capacity_ok,
)


class WatermarkError(Exception):
    """Embedding or verification failed in a way the caller should report."""


@dataclass(frozen=True)
class EmbedOutcome:
    recipient: Recipient
    fingerprint: FingerprintCopy
    created: bool
    reason: str | None


ALGORITHMS = "fingerprint=HMAC-SHA256(64-bit);watermark=DCT-QIM-v3;hash=SHA-256;signature=Ed25519"


def _decode(data: bytes) -> np.ndarray:
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
        return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    except Exception as exc:
        raise WatermarkError("Could not decode the source image") from exc


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _init_keys():
    PATHS.ensure()
    crypto.load_or_create_keys(PATHS.private_key, PATHS.public_key)
    load_or_create_secret(PATHS.hmac_secret)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _store_embedding_visuals(
    *,
    storage: StorageBackend,
    copy_id: str,
    source_key: str,
    copy_key: str,
    original: np.ndarray,
    watermarked: np.ndarray,
    written: list[str],
) -> dict:
    maps = embedding_change_visuals(original, watermarked)
    visual_id = new_uuid()
    root = f"embedding-visuals/{copy_id}/{visual_id}"
    images = {
        "original": source_key,
        "watermarked": copy_key,
    }

    for name, image in maps.items():
        ok, buffer = cv2.imencode(".png", image)
        if not ok:
            raise WatermarkError(f"Could not encode embedding visualization: {name}")
        key = f"{root}/{name}.png"
        storage.put(key, buffer.tobytes())
        written.append(key)
        images[name] = key

    return {
        "threshold": 1,
        "amplification": 8,
        "images": images,
        "note": (
            "The maps show spatial pixel differences after DCT-QIM embedding. "
            "They do not expose DCT coefficients or show that every changed pixel "
            "independently carries a watermark bit."
        ),
    }


def embed_copies(
    *,
    db: Session,
    storage: StorageBackend,
    source: SourceImage,
    recipients: list[Recipient],
    actor: str | None = None,
) -> list[EmbedOutcome]:

    existing_rows = db.scalars(
        select(FingerprintCopy).where(FingerprintCopy.source_id == source.id)
    ).all()

    existing = {copy.recipient_id: copy for copy in existing_rows}
    legacy = {
        copy.recipient_id: copy
        for copy in existing_rows
        if copy.scheme != WM_VERSION or not isinstance(copy.issuance_record, dict)
    }
    pending = [r for r in recipients if r.id not in existing or r.id in legacy]

    created = {}
    reissued: set[str] = set()

    if pending:
        _init_keys()

        original_bytes = storage.get(source.storage_key)
        original = _decode(original_bytes)

        if not capacity_ok(original):
            raise WatermarkError(
                "Image is too small for LeakProof DCT-QIM watermarking. "
                "Use an image with at least 256 pixels per side and sufficient 8x8 blocks."
            )

        secret = load_or_create_secret(PATHS.hmac_secret)
        private_key = crypto.load_private_key(PATHS.private_key)

        written = []
        archived = []
        replaced_storage_keys = []

        try:
            for recipient in pending:
                existing_copy = legacy.get(recipient.id)
                archived_key = None
                if existing_copy and existing_copy.storage_key:
                    try:
                        old_bytes = storage.get(existing_copy.storage_key)
                    except FileNotFoundError as exc:
                        raise WatermarkError(
                            f"Cannot upgrade legacy copy {existing_copy.id}: its stored image is missing."
                        ) from exc
                    archived_key = (
                        f"legacy-copies/{existing_copy.id}-"
                        f"{_sha256(old_bytes)[:12]}.png"
                    )
                    storage.put(archived_key, old_bytes)
                    archived.append(archived_key)

                fingerprint = generate_fingerprint(
                    recipient.id,
                    source.id,
                    secret,
                    PAYLOAD_BITS,
                )

                marked = embed_watermark(
                    original,
                    fingerprint,
                    delta=WM_DELTA,
                    nbits=PAYLOAD_BITS,
                )

                decoded = extract_watermark(
                    marked,
                    delta=WM_DELTA,
                    nbits=PAYLOAD_BITS,
                )

                if not np.array_equal(
                    decoded["bits"],
                    np.unpackbits(
                        np.frombuffer(bytes.fromhex(fingerprint), dtype=np.uint8)
                    )[:PAYLOAD_BITS],
                ):
                    raise WatermarkError("DCT-QIM watermark verification failed")

                ok, buffer = cv2.imencode(".png", marked)
                if not ok:
                    raise WatermarkError("Could not encode watermarked image")

                copy_bytes = buffer.tobytes()
                copy_id = existing_copy.id if existing_copy else new_uuid()
                storage_key = (
                    f"copies/{copy_id}-{new_uuid()}.png"
                    if existing_copy
                    else f"copies/{copy_id}.png"
                )

                storage.put(storage_key, copy_bytes)
                written.append(storage_key)
                embedding_visuals = _store_embedding_visuals(
                    storage=storage,
                    copy_id=copy_id,
                    source_key=source.storage_key,
                    copy_key=storage_key,
                    original=original,
                    watermarked=marked,
                    written=written,
                )
                if existing_copy and existing_copy.storage_key:
                    replaced_storage_keys.append(existing_copy.storage_key)

                record = {
                    "image_id": source.id,
                    "recipient_id": recipient.id,
                    "fingerprint": fingerprint,
                    "image_hash": source.sha256,
                    "copy_hash": _sha256(copy_bytes),
                    "copy_file": storage_key.rsplit("/", 1)[-1],
                    "timestamp": _now(),
                    "schema_version": 2,
                    "algorithms": ALGORITHMS,
                    "watermark_params": {
                        "delta": WM_DELTA,
                        "payload_bits": PAYLOAD_BITS,
                        "version": WM_VERSION,
                    },
                    "embedding_visuals": embedding_visuals,
                }

                signed_record = crypto.sign_record(record, private_key)

                score = 10 * math.log10(
                    (255.0 ** 2) /
                    max(float(np.mean((original.astype(np.float64) -
                                        marked.astype(np.float64)) ** 2)), 1e-12)
                )

                if existing_copy:
                    copy = existing_copy
                    copy.status = "ready"
                    copy.payload_bits = fingerprint
                    copy.scheme = WM_VERSION
                    copy.recipient_index = None
                    copy.psnr_db = score
                    copy.storage_key = storage_key
                    copy.issuance_record = signed_record
                    copy.created_at = datetime.now(timezone.utc)
                    reissued.add(recipient.id)
                else:
                    copy = FingerprintCopy(
                        id=copy_id,
                        source=source,
                        recipient=recipient,
                        status="ready",
                        payload_bits=fingerprint,
                        scheme=WM_VERSION,
                        recipient_index=None,
                        psnr_db=score,
                        storage_key=storage_key,
                        issuance_record=signed_record,
                    )

                db.add(copy)
                created[recipient.id] = copy

            db.add(
                AuditLog(
                    action="fingerprint.embed",
                    entity_type="source_image",
                    entity_id=source.id,
                    summary=(
                        f"Created {len(created) - len(reissued)} DCT-QIM copies and "
                        f"upgraded {len(reissued)} legacy copies of '{source.title}'"
                    ),
                    actor=actor,
                )
            )

            db.commit()

        except Exception:
            db.rollback()
            for key in written:
                storage.delete(key)
            for key in archived:
                storage.delete(key)
            raise

        for key in replaced_storage_keys:
            try:
                storage.delete(key)
            except Exception:
                pass

    outcomes = []

    for recipient in recipients:
        if recipient.id in created:
            reason = (
                "Reissued as a signed DCT-QIM copy. Download and redistribute this replacement; "
                "previously downloaded legacy files are unchanged."
                if recipient.id in reissued
                else None
            )
            outcomes.append(EmbedOutcome(recipient, created[recipient.id], True, reason))
        else:
            outcomes.append(
                EmbedOutcome(
                    recipient,
                    existing[recipient.id],
                    False,
                    "Recipient already has a copy of this image",
                )
            )

    return outcomes


def extract_payload(*, data: bytes, source_id: str):
    """
    Extract a DCT-QIM fingerprint without relying on the old Spread Spectrum codec.
    """
    try:
        image = _decode(data)
        result = extract_watermark(
            image,
            delta=WM_DELTA,
            nbits=PAYLOAD_BITS,
        )
        return result
    except Exception as exc:
        raise WatermarkError(str(exc)) from exc

