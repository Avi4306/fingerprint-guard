import hashlib
import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database.models import AuditLog, SourceImage
from app.services.storage import StorageBackend
from app.utils.validation import ImageValidationError, inspect_image, sanitize_filename


class DuplicateImageError(Exception):
    """An identical file (same SHA-256) is already registered."""


def create_source_image(
    *,
    db: Session,
    storage: StorageBackend,
    data: bytes,
    original_filename: str,
    title: str,
    description: str,
    tags: list[str],
    max_bytes: int,
    actor: str | None = None,
) -> SourceImage:
    if not title:
        raise ImageValidationError("Title is required")

    info = inspect_image(data, max_bytes)
    digest = hashlib.sha256(data).hexdigest()

    if db.scalar(select(SourceImage.id).where(SourceImage.sha256 == digest)):
        raise DuplicateImageError("This image is already registered")

    image_id = str(uuid.uuid4())
    storage_key = f"originals/{image_id}.{info.extension}"

    storage.put(storage_key, data)

    image = SourceImage(
        id=image_id,
        title=title,
        description=description,
        tags=tags,
        original_filename=sanitize_filename(original_filename),
        mime_type=info.mime_type,
        width=info.width,
        height=info.height,
        size_bytes=len(data),
        sha256=digest,
        storage_key=storage_key,
    )
    db.add(image)
    db.add(
        AuditLog(
            action="image.upload",
            entity_type="source_image",
            entity_id=image_id,
            summary=f"Uploaded '{title}' ({info.width}x{info.height} {info.format})",
            actor=actor,
        )
    )

    try:
        db.commit()
    except Exception:
        # Keep storage and database consistent if the commit fails.
        storage.delete(storage_key)
        db.rollback()
        raise

    db.refresh(image)
    return image
