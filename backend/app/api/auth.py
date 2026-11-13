from datetime import datetime
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.api.deps import bearer_scheme, get_current_user, require_role
from app.core.config import settings
from app.database.models import AuditLog, AuthSession, User, utcnow
from app.database.session import get_db
from app.services.auth import (
    ADMIN,
    AuthError,
    PolicyError,
    authenticate,
    create_user,
    issue_session,
    revoke_token,
)
from app.services.rate_limit import limiter

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginIn(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    username: str
    role: str
    is_active: bool


class LoginOut(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_at: datetime
    user: UserOut


class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=12, max_length=256)
    role: Literal["viewer", "investigator", "admin"]


class UserPatch(BaseModel):
    role: Literal["viewer", "investigator", "admin"] | None = None
    is_active: bool | None = None


@router.post("/login", response_model=LoginOut)
def login(payload: LoginIn, request: Request, db: Session = Depends(get_db)):
    ip = request.client.host if request.client else "unknown"
    limiter.check(f"login:{ip}", settings.login_rate_limit)

    try:
        user = authenticate(db, payload.username, payload.password)
    except AuthError as exc:
        db.add(
            AuditLog(
                action="auth.login",
                entity_type="user",
                entity_id="-",
                actor=payload.username.strip().lower()[:64],
                summary=f"Failed sign-in from {ip}",
                outcome="denied",
            )
        )
        db.commit()
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    token, expires_at = issue_session(db, user)
    db.add(
        AuditLog(
            action="auth.login",
            entity_type="user",
            entity_id=user.id,
            actor=user.username,
            summary="Signed in",
            outcome="ok",
        )
    )
    db.commit()
    return LoginOut(access_token=token, expires_at=expires_at, user=UserOut.model_validate(user))


@router.post("/logout")
def logout(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    _user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    if creds is not None:
        revoke_token(db, creds.credentials)
    return {"status": "ok"}


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user


@router.get("/users", response_model=list[UserOut])
def list_users(
    _admin: User = Depends(require_role(ADMIN)),
    db: Session = Depends(get_db),
):
    return db.scalars(select(User).order_by(User.username)).all()


@router.post("/users", response_model=UserOut, status_code=201)
def add_user(
    payload: UserCreate,
    admin: User = Depends(require_role(ADMIN)),
    db: Session = Depends(get_db),
):
    try:
        user = create_user(db, payload.username, payload.password, payload.role)
    except PolicyError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    db.add(
        AuditLog(
            action="user.create",
            entity_type="user",
            entity_id=user.id,
            actor=admin.username,
            summary=f"Created {user.role} user '{user.username}'",
        )
    )
    db.commit()
    return user


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(
    user_id: str,
    payload: UserPatch,
    admin: User = Depends(require_role(ADMIN)),
    db: Session = Depends(get_db),
):
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="User not found")

    demoting = payload.role is not None and payload.role != ADMIN
    deactivating = payload.is_active is False
    if target.id == admin.id and (demoting or deactivating):
        raise HTTPException(status_code=422, detail="You cannot demote or deactivate your own account")

    if payload.role is not None:
        target.role = payload.role
    if payload.is_active is not None:
        target.is_active = payload.is_active
    if deactivating:
        db.execute(
            update(AuthSession)
            .where(AuthSession.user_id == target.id, AuthSession.revoked_at.is_(None))
            .values(revoked_at=utcnow())
        )

    db.add(
        AuditLog(
            action="user.update",
            entity_type="user",
            entity_id=target.id,
            actor=admin.username,
            summary=f"Updated user '{target.username}' (role={target.role}, active={target.is_active})",
        )
    )
    db.commit()
    db.refresh(target)
    return target
