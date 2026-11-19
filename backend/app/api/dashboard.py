from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.deps import require_role
from app.database.models import AuditLog, FingerprintCopy, Investigation, Recipient, SourceImage
from app.database.session import get_db
from app.schemas.schemas import AuditEntryOut, DashboardOut, DashboardStats
from app.services.auth import VIEWER
from app.services.leak_detection import VERDICT_CONFIRMED, VERDICT_EXACT, VERDICT_PROBABLE

router = APIRouter(
    prefix="/dashboard",
    tags=["dashboard"],
    dependencies=[Depends(require_role(VIEWER))],
)


@router.get("", response_model=DashboardOut)
def get_dashboard(db: Session = Depends(get_db)):
    stats = DashboardStats(
        total_images=db.scalar(select(func.count(SourceImage.id))) or 0,
        total_recipients=db.scalar(select(func.count(Recipient.id))) or 0,
        total_copies=db.scalar(select(func.count(FingerprintCopy.id))) or 0,
        total_investigations=db.scalar(select(func.count(Investigation.id))) or 0,
        successful_detections=db.scalar(
            select(func.count(Investigation.id)).where(
                Investigation.verdict.in_([VERDICT_EXACT, VERDICT_CONFIRMED, VERDICT_PROBABLE])
            )
        )
        or 0,
    )
    activity = db.scalars(select(AuditLog).order_by(AuditLog.id.desc()).limit(15)).all()
    return DashboardOut(
        stats=stats,
        recent_activity=[AuditEntryOut.model_validate(entry) for entry in activity],
    )
