from typing import Literal

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import limit_for_user, require_role
from app.core.config import settings
from app.database.models import Investigation, User
from app.database.session import get_db
from app.schemas.schemas import InvestigationDetail, InvestigationSummary
from app.services.auth import INVESTIGATOR
from app.services.leak_detection import run_investigation
from app.services.investigation_report import generate_investigation_report
from app.services.storage import StorageBackend, get_storage
from app.utils.validation import ImageValidationError, sanitize_filename
from leakproof.modules.report import REPORT_SECTIONS

router = APIRouter(
    tags=["investigations"],
)


@router.post(
    "/leaks/detect",
    response_model=InvestigationDetail,
    status_code=201,
    dependencies=[Depends(limit_for_user("detect", lambda: settings.detect_rate_limit))],
)
def detect_leak(
    file: UploadFile = File(...),
    user: User = Depends(require_role(INVESTIGATOR)),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    """Run a leak investigation. The verdict is evidence for human review, not an accusation."""
    data = file.file.read(settings.max_upload_bytes + 1)

    if len(data) > settings.max_upload_bytes:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds the upload size limit",
        )

    try:
        return run_investigation(
            db=db,
            storage=storage,
            filename=sanitize_filename(file.filename or "upload"),
            data=data,
            actor=user.username,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=500,
            detail="A registered image or copy file is missing from storage.",
        ) from exc


@router.get("/investigations", response_model=list[InvestigationSummary])
def list_investigations(
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
    _user: User = Depends(require_role(INVESTIGATOR)),
):
    return db.scalars(
        select(Investigation).order_by(Investigation.created_at.desc()).limit(limit)
    ).all()


@router.get("/investigations/{investigation_id}", response_model=InvestigationDetail)
def get_investigation(
    investigation_id: str,
    db: Session = Depends(get_db),
    _user: User = Depends(require_role(INVESTIGATOR)),
):
    investigation = db.get(Investigation, investigation_id)

    if investigation is None:
        raise HTTPException(status_code=404, detail="Investigation not found")

    return investigation


@router.get("/investigations/{investigation_id}/report")
def download_investigation_report(
    investigation_id: str,
    detail: Literal["detailed", "concise"] = Query("detailed"),
    sections: list[str] | None = Query(None),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    _user: User = Depends(require_role(INVESTIGATOR)),
):
    investigation = db.get(Investigation, investigation_id)
    if investigation is None:
        raise HTTPException(status_code=404, detail="Investigation not found")

    selected_sections = sections if sections is not None else list(REPORT_SECTIONS)
    unknown = sorted(set(selected_sections) - set(REPORT_SECTIONS))
    if unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown report sections: {', '.join(unknown)}",
        )
    if not selected_sections:
        raise HTTPException(status_code=422, detail="Select at least one report section")

    try:
        pdf = generate_investigation_report(
            investigation,
            db,
            storage,
            sections=selected_sections,
            concise=detail == "concise",
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="investigation-{investigation.id}.pdf"',
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.get(
    "/investigations/{investigation_id}/visuals/{visual_name}",
)
def get_investigation_visual(
    investigation_id: str,
    visual_name: str,
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
    user: User = Depends(require_role(INVESTIGATOR)),
):
    investigation = db.get(Investigation, investigation_id)

    if investigation is None:
        raise HTTPException(
            status_code=404,
            detail="Investigation not found",
        )

    visual_evidence = (
        investigation.result or {}
    ).get("visual_evidence", {})

    images = visual_evidence.get("images", {})
    image_entry = images.get(visual_name)

    if not image_entry:
        raise HTTPException(
            status_code=404,
            detail="Visual evidence not found",
        )

    storage_key = image_entry.get("storage_key")

    if not storage_key:
        raise HTTPException(
            status_code=404,
            detail="Visual evidence storage reference not found",
        )

    try:
        image_data = storage.get(storage_key)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Visual evidence file is missing",
        ) from exc

    return Response(
        content=image_data,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )
