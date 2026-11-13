"""Accounts, sessions, lockout and role rules."""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.models import AuthSession, User, utcnow
from app.utils.ids import new_uuid
from app.utils.passwords import hash_password, verify_password

VIEWER = "viewer"
INVESTIGATOR = "investigator"
ADMIN = "admin"
ROLES = (VIEWER, INVESTIGATOR, ADMIN)
ROLE_RANK = {VIEWER: 1, INVESTIGATOR: 2, ADMIN: 3}

MIN_PASSWORD_LENGTH = 12
MAX_FAILED_LOGINS = 5
LOCKOUT = timedelta(minutes=15)

# Used so that unknown usernames take as long to reject as real ones.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(24))


class AuthError(Exception):
    """Sign-in failed. The message is safe to show to the client."""


class PolicyError(ValueError):
    """A user or password does not meet policy."""


def _digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _aware(dt: datetime) -> datetime:
    # SQLite returns naive datetimes even for timezone-aware columns.
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def create_user(db: Session, username: str, password: str, role: str) -> User:
    username = username.strip().lower()
    allowed = set("abcdefghijklmnopqrstuvwxyz0123456789-_.")
    if not username or len(username) > 64 or not set(username) <= allowed:
        raise PolicyError("Usernames may contain letters, digits, '.', '-' and '_' only")
    if role not in ROLES:
        raise PolicyError(f"Role must be one of: {', '.join(ROLES)}")
    if len(password) < MIN_PASSWORD_LENGTH:
        raise PolicyError(f"Passwords must be at least {MIN_PASSWORD_LENGTH} characters")
    if db.scalar(select(User.id).where(User.username == username)):
        raise PolicyError("Username already exists")

    user = User(id=new_uuid(), username=username, password_hash=hash_password(password), role=role)
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def authenticate(db: Session, username: str, password: str) -> User:
    now = utcnow()
    user = db.scalar(select(User).where(User.username == username.strip().lower()))

    if user is None:
        verify_password(password, _DUMMY_HASH)
        raise AuthError("Invalid username or password")

    if user.locked_until and _aware(user.locked_until) > now:
        raise AuthError("Account temporarily locked. Try again later.")

    if not verify_password(password, user.password_hash) or not user.is_active:
        user.failed_logins += 1
        if user.failed_logins >= MAX_FAILED_LOGINS:
            user.locked_until = now + LOCKOUT
            user.failed_logins = 0
        db.commit()
        raise AuthError("Invalid username or password")

    user.failed_logins = 0
    user.locked_until = None
    db.commit()
    return user


def issue_session(db: Session, user: User) -> tuple[str, datetime]:
    token = secrets.token_urlsafe(32)
    expires_at = utcnow() + timedelta(hours=settings.session_ttl_hours)
    db.add(
        AuthSession(
            id=new_uuid(),
            user_id=user.id,
            token_hash=_digest(token),
            expires_at=expires_at,
        )
    )
    db.commit()
    return token, expires_at


def resolve_token(db: Session, token: str) -> User | None:
    row = db.scalar(
        select(AuthSession).where(
            AuthSession.token_hash == _digest(token),
            AuthSession.revoked_at.is_(None),
        )
    )
    if row is None or _aware(row.expires_at) <= utcnow():
        return None
    user = db.get(User, row.user_id)
    if user is None or not user.is_active:
        return None
    return user


def revoke_token(db: Session, token: str) -> None:
    row = db.scalar(
        select(AuthSession).where(
            AuthSession.token_hash == _digest(token),
            AuthSession.revoked_at.is_(None),
        )
    )
    if row is not None:
        row.revoked_at = utcnow()
        db.commit()
