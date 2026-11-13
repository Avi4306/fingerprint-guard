import math
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import AuditLog, FingerprintCopy, Recipient, SourceImage
from app.services.fingerprint_codes import CodeError, PayloadAssigner
from app.services.key_store import load_master_key
from app.services.model_registry import get_model_status
from app.services.storage import StorageBackend
from app.services.watermark import (
    CodecParams,
    DecodeResult,
    SpreadSpectrumCodec,
    derive_source_key,
)
from app.utils.ids import new_uuid
from app.utils.imaging import RasterImage, decode_raster, encode_png
from app.utils.metrics import psnr


class WatermarkError(Exception):
    """Embedding or verification failed in a way the caller should report."""


@dataclass(frozen=True)
class EmbedOutcome:
    recipient: Recipient
    fingerprint: FingerprintCopy
    created: bool
    reason: str | None


def _params() -> CodecParams:
    return CodecParams(
        payload_bits=settings.watermark_payload_bits,
        strength=settings.watermark_strength,
        max_repetitions=settings.watermark_max_repetitions,
    )


def _pixel_limit() -> int:
    if settings.watermark_engine == "neural":
        return settings.neural_max_pixels
    return settings.watermark_max_pixels


def _check_size(raster: RasterImage) -> None:
    height, width = raster.rgb.shape[:2]
    limit = _pixel_limit()
    if height * width > limit:
        raise WatermarkError(
            f"Image has {height * width:,} pixels; the current {settings.watermark_engine} engine limit is {limit:,}"
        )


def _codec(source_id: str):
    if settings.watermark_engine == "neural":
        status = get_model_status()
        if not status.usable:
            raise WatermarkError(
                "The neural engine is selected but no usable trained model is available. "
                + " ".join(status.notes)
            )
        try:
            from app.services.neural_codec import load_neural_codec
        except ImportError as exc:
            raise WatermarkError("The neural engine needs PyTorch, which is not installed") from exc
        return load_neural_codec()
    return SpreadSpectrumCodec(derive_source_key(load_master_key(), source_id), _params())


def codec_for_source(source_id: str):
    """Public accessor for the codec that the active engine uses for a source image."""
    return _codec(source_id)


def _to_bits(payload: str) -> list[int]:
    return [1 if ch == "1" else 0 for ch in payload]


def embed_copies(
    *,
    db: Session,
    storage: StorageBackend,
    source: SourceImage,
    recipients: list[Recipient],
    actor: str | None = None,
) -> list[EmbedOutcome]:
    """
    Create one fingerprinted PNG per recipient that does not already have one.
    Each payload comes from the source's fingerprint scheme. Each copy is verified
    by decoding before it is stored, and storage and database writes are rolled back
    together on failure.
    """
    existing_rows = db.scalars(
        select(FingerprintCopy).where(FingerprintCopy.source_id == source.id)
    ).all()
    existing = {copy.recipient_id: copy for copy in existing_rows}

    schemes = {copy.scheme for copy in existing_rows}
    if len(schemes) > 1:
        raise WatermarkError(
            "Existing copies of this image use mixed fingerprint schemes; resolve this before adding more"
        )
    scheme = schemes.pop() if schemes else settings.fingerprint_scheme

    taken = {copy.payload_bits for copy in existing_rows if copy.payload_bits}
    used_indexes = {copy.recipient_index for copy in existing_rows if copy.recipient_index is not None}

    pending = [r for r in recipients if r.id not in existing]
    created: dict[str, FingerprintCopy] = {}

    if pending:
        original = decode_raster(storage.get(source.storage_key))
        _check_size(original)
        codec = _codec(source.id)

        try:
            assigner = PayloadAssigner(
                scheme=scheme,
                source_id=source.id,
                key=derive_source_key(load_master_key(), source.id),
                payload_bits=settings.watermark_payload_bits,
                taken=taken,
                used_indexes=used_indexes,
                rs_parity_bytes=settings.rs_parity_bytes,
                tardos_cutoff=settings.tardos_cutoff,
            )
        except CodeError as exc:
            raise WatermarkError(str(exc)) from exc

        written: list[str] = []
        try:
            for recipient in pending:
                try:
                    payload, index = assigner.assign(recipient.reference)
                except CodeError as exc:
                    raise WatermarkError(str(exc)) from exc

                expected_bits = _to_bits(payload)
                marked = codec.embed(original.rgb, expected_bits)
                if codec.decode(marked).bits != expected_bits:
                    raise WatermarkError("Watermark verification failed for this image")

                score = psnr(original.rgb, marked)
                copy_id = new_uuid()
                storage_key = f"copies/{copy_id}.png"
                storage.put(storage_key, encode_png(RasterImage(rgb=marked, alpha=original.alpha)))
                written.append(storage_key)

                copy = FingerprintCopy(
                    id=copy_id,
                    source=source,
                    recipient=recipient,
                    status="ready",
                    payload_bits=payload,
                    scheme=scheme,
                    recipient_index=index,
                    psnr_db=score if math.isfinite(score) else None,
                    storage_key=storage_key,
                )
                db.add(copy)
                created[recipient.id] = copy

            db.add(
                AuditLog(
                    action="fingerprint.embed",
                    entity_type="source_image",
                    entity_id=source.id,
                    summary=f"Generated {len(created)} {scheme} copies of '{source.title}'",
                    actor=actor,
                )
            )
            db.commit()
        except Exception:
            db.rollback()
            for key in written:
                storage.delete(key)
            raise

    outcomes: list[EmbedOutcome] = []
    for recipient in recipients:
        if recipient.id in created:
            outcomes.append(EmbedOutcome(recipient, created[recipient.id], True, None))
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


def extract_payload(*, data: bytes, source_id: str) -> DecodeResult:
    """
    Blind extraction for a suspect image. The caller names the candidate source,
    because the key is per source.
    """
    raster = decode_raster(data)
    _check_size(raster)
    return _codec(source_id).decode(raster.rgb)
