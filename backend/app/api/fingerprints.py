from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
import cv2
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

from app.utils.validation import ImageValidationError, inspect_image
from app.utils.imaging import decode_raster
from leakproof.modules.watermark import embedding_change_visuals

router = APIRouter(
    prefix="/fingerprints",
    tags=["fingerprints"],
    dependencies=[Depends(require_role(INVESTIGATOR))],
)

EMBEDDING_VISUAL_NAMES = {
    "original",
    "watermarked",
    "pixel_change_mask",
    "pixel_difference_intensity",
    "pixel_difference_amplified",
}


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
    except  WatermarkError as exc:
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


@router.get("/{copy_id}/visuals/{visual_name}")
def get_copy_visual(
    copy_id: str,
    visual_name: str,
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    if visual_name not in EMBEDDING_VISUAL_NAMES:
        raise HTTPException(status_code=404, detail="Embedding visualization not found")

    copy = db.get(FingerprintCopy, copy_id)
    if copy is None or copy.storage_key is None:
        raise HTTPException(status_code=404, detail="Fingerprint copy not found")

    source = db.get(SourceImage, copy.source_id)
    if source is None or source.storage_key is None:
        raise HTTPException(status_code=404, detail="Source image not found")

    manifest = (
        copy.issuance_record.get("embedding_visuals", {})
        if isinstance(copy.issuance_record, dict)
        else {}
    )
    images = manifest.get("images", {}) if isinstance(manifest, dict) else {}
    storage_key = images.get(visual_name)

    if visual_name == "original":
        storage_key = source.storage_key
    elif visual_name == "watermarked":
        storage_key = copy.storage_key
    elif not storage_key:
        storage_key = (
            f"embedding-visuals/{copy.id}/on-demand/{visual_name}.png"
        )
        try:
            data = storage.get(storage_key)
        except FileNotFoundError:
            original_rgb = decode_raster(storage.get(source.storage_key)).rgb
            marked_rgb = decode_raster(storage.get(copy.storage_key)).rgb
            original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
            marked_bgr = cv2.cvtColor(marked_rgb, cv2.COLOR_RGB2BGR)
            maps = embedding_change_visuals(original_bgr, marked_bgr)
            encoded = {}
            for name, image in maps.items():
                ok, buffer = cv2.imencode(".png", image)
                if not ok:
                    raise HTTPException(
                        status_code=500,
                        detail=f"Could not encode embedding visualization: {name}",
                    )
                encoded[name] = buffer.tobytes()
            for name, blob in encoded.items():
                storage.put(
                    f"embedding-visuals/{copy.id}/on-demand/{name}.png",
                    blob,
                )
            data = encoded[visual_name]
    else:
        data = storage.get(storage_key)

    if visual_name in {"original", "watermarked"}:
        data = storage.get(storage_key)

    return Response(
        content=data,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/extract", response_model=ExtractResponse, dependencies=[Depends(require_role(ADMIN))])
async def extract(
    file: UploadFile = File(...),
    source_id: str = Form(..., min_length=1, max_length=36),
    db: Session = Depends(get_db),
):
        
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
    except WatermarkError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    payload = "".join(str(int(bit)) for bit in result["bits"])

    return ExtractResponse(
        source_id=source.id,
        payload=payload,
        payload_length=len(payload),
        bit_confidence=[],
        confidence=float(result["coherence"]),
    )