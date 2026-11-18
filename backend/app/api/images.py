from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, Response, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import require_role
from app.core.config import settings
from app.database.models import SourceImage, User
from app.database.session import get_db
from app.schemas.schemas import ImageOut
from app.services.auth import INVESTIGATOR, VIEWER
from app.services.image_service import DuplicateImageError, create_source_image
from app.services.storage import StorageBackend, get_storage
from app.utils.validation import ImageValidationError

router = APIRouter(prefix="/images", tags=["images"], dependencies=[Depends(require_role(VIEWER))])


def parse_tags(raw: str) -> list[str]:
    tags: list[str] = []
    for part in raw.split(","):
        tag = part.strip()[:40]
        if tag and tag not in tags:
            tags.append(tag)
    return tags[:20]


@router.post("/upload", response_model=ImageOut, status_code=201)
async def upload_image(
    file: UploadFile = File(...),
    title: str = Form(..., min_length=1, max_length=200),
    description: str = Form("", max_length=2000),
    tags: str = Form("", max_length=500),
    user: User = Depends(require_role(INVESTIGATOR)),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    # Read one byte past the limit so oversized files are detected without loading unbounded data.
    data = await file.read(settings.max_upload_bytes + 1)
    clean_title = title.strip()
    if not clean_title:
        raise HTTPException(status_code=422, detail="Title cannot be empty")
    try:
        return create_source_image(
                db=db,
                storage=storage,
                data=data,
                original_filename=file.filename or "upload",
                title=clean_title,
                description=description.strip(),
                tags=parse_tags(tags),
                max_bytes=settings.max_upload_bytes,
                actor=user.username,
            )
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except DuplicateImageError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
@router.get("", response_model=list[ImageOut])
def list_images(
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    return db.scalars(
        select(SourceImage).order_by(SourceImage.created_at.desc()).limit(limit)
    ).all()


@router.get("/{image_id}", response_model=ImageOut)
def get_image(image_id: str, db: Session = Depends(get_db)):
    image = db.get(SourceImage, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return image


@router.get("/{image_id}/file", dependencies=[Depends(require_role(INVESTIGATOR))])
def download_original(
    image_id: str,
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    image = db.get(SourceImage, image_id)
    if image is None:
        raise HTTPException(status_code=404, detail="Image not found")
    return Response(
        content=storage.get(image.storage_key),
        media_type=image.mime_type,
        headers={"Cache-Control": "private, no-store"},
    )
