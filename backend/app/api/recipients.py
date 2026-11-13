from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.api.deps import require_role
from app.database.models import AuditLog, Recipient, User
from app.database.session import get_db
from app.schemas.schemas import RecipientCreate, RecipientOut
from app.services.auth import INVESTIGATOR
from app.utils.ids import new_recipient_reference, new_uuid

router = APIRouter(
    prefix="/recipients",
    tags=["recipients"],
    dependencies=[Depends(require_role(INVESTIGATOR))],
)


@router.post("/create", response_model=RecipientOut, status_code=201)
def create_recipient(
    payload: RecipientCreate,
    user: User = Depends(require_role(INVESTIGATOR)),
    db: Session = Depends(get_db),
):
    recipient_id = new_uuid()
    recipient = Recipient(
        id=recipient_id,
        display_name=payload.display_name.strip(),
        email=str(payload.email) if payload.email else None,
        notes=payload.notes.strip(),
        reference=new_recipient_reference(),
    )
    db.add(recipient)
    db.add(
        AuditLog(
            action="recipient.create",
            entity_type="recipient",
            entity_id=recipient_id,
            summary=f"Registered recipient '{recipient.display_name}'",
            actor=user.username,
        )
    )
    db.commit()
    db.refresh(recipient)
    return recipient


@router.get("", response_model=list[RecipientOut])
def list_recipients(db: Session = Depends(get_db)):
    return db.scalars(
        select(Recipient)
        .options(selectinload(Recipient.copies))
        .order_by(Recipient.created_at.desc())
    ).all()


@router.get("/{recipient_id}", response_model=RecipientOut)
def get_recipient(recipient_id: str, db: Session = Depends(get_db)):
    recipient = db.get(Recipient, recipient_id)
    if recipient is None:
        raise HTTPException(status_code=404, detail="Recipient not found")
    return recipient
