from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import require_role
from app.core.config import settings
from app.database.models import FingerprintCopy, Recipient, SourceImage, User
from app.database.session import get_db
from app.schemas.schemas import (
    EmbedRequest,
    EmbedResponse,
    EmbedResultItem,
    ExtractResponse,
    FingerprintCopyOut,
    to_copy_out,
)
from app.services.auth import ADMIN, INVESTIGATOR
from app.services.fingerprint_service import WatermarkError, embed_copies, extract_payload
from app.services.storage import StorageBackend, get_storage
from app.services.watermark import WatermarkCapacityError
from app.utils.validation import ImageValidationError, inspect_image

router = APIRouter(
    prefix="/fingerprints",
    tags=["fingerprints"],
    dependencies=[Depends(require_role(INVESTIGATOR))],
)


@router.post("/embed", response_model=EmbedResponse, status_code=201)
def embed(
    payload: EmbedRequest,
    user: User = Depends(require_role(INVESTIGATOR)),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    source = db.get(SourceImage, payload.source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Source image not found")

    recipient_ids = list(dict.fromkeys(payload.recipient_ids))  # de-duplicate, keep order
    recipients = db.scalars(select(Recipient).where(Recipient.id.in_(recipient_ids))).all()
    by_id = {r.id: r for r in recipients}
    if any(rid not in by_id for rid in recipient_ids):
        raise HTTPException(status_code=404, detail="One or more recipients were not found")

    try:
        outcomes = embed_copies(
            db=db,
            storage=storage,
            source=source,
            recipients=[by_id[rid] for rid in recipient_ids],
            actor=user.username,
        )
    except (WatermarkCapacityError, WatermarkError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    results = [
        EmbedResultItem(
            recipient_id=o.recipient.id,
            recipient_name=o.recipient.display_name,
            created=o.created,
            fingerprint=to_copy_out(o.fingerprint),
            reason=o.reason,
        )
        for o in outcomes
    ]
    created_count = sum(1 for item in results if item.created)
    return EmbedResponse(
        source_id=source.id,
        created_count=created_count,
        skipped_count=len(results) - created_count,
        results=results,
    )


@router.get("", response_model=list[FingerprintCopyOut])
def list_copies(
    source_id: str | None = Query(None, max_length=36),
    recipient_id: str | None = Query(None, max_length=36),
    limit: int = Query(200, ge=1, le=1000),
    db: Session = Depends(get_db),
):
    stmt = select(FingerprintCopy).order_by(FingerprintCopy.created_at.desc()).limit(limit)
    if source_id:
        stmt = stmt.where(FingerprintCopy.source_id == source_id)
    if recipient_id:
        stmt = stmt.where(FingerprintCopy.recipient_id == recipient_id)
    return [to_copy_out(copy) for copy in db.scalars(stmt).all()]


@router.get("/{copy_id}", response_model=FingerprintCopyOut)
def get_copy(copy_id: str, db: Session = Depends(get_db)):
    copy = db.get(FingerprintCopy, copy_id)
    if copy is None:
        raise HTTPException(status_code=404, detail="Fingerprint copy not found")
    return to_copy_out(copy)


@router.get("/{copy_id}/file")
def download_copy(
    copy_id: str,
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    copy = db.get(FingerprintCopy, copy_id)
    if copy is None or copy.storage_key is None:
        raise HTTPException(status_code=404, detail="Fingerprint copy not found")
    return Response(
        content=storage.get(copy.storage_key),
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": f'attachment; filename="fingerprint-{copy.id}.png"',
        },
    )


@router.post("/extract", response_model=ExtractResponse, dependencies=[Depends(require_role(ADMIN))])
async def extract(
    file: UploadFile = File(...),
    source_id: str = Form(..., min_length=1, max_length=36),
    db: Session = Depends(get_db),
):
    """
    Diagnostic blind extraction. Returns the recovered payload and per-bit confidence.
    Restricted to administrators because the payload maps to a recipient.
    """
    source = db.get(SourceImage, source_id)
    if source is None:
        raise HTTPException(status_code=404, detail="Source image not found")

    data = await file.read(settings.max_upload_bytes + 1)
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=422, detail="File exceeds the upload limit")

    try:
        inspect_image(data, settings.max_upload_bytes)
        result = extract_payload(data=data, source_id=source.id)
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except (WatermarkCapacityError, WatermarkError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    payload = "".join(str(bit) for bit in result.bits)
    return ExtractResponse(
        source_id=source.id,
        payload=payload,
        payload_length=len(payload),
        bit_confidence=result.bit_confidence,
        confidence=result.confidence,
    )
