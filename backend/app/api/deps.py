from collections.abc import Callable

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.database.models import User
from app.database.session import get_db
from app.services.auth import ROLE_RANK, resolve_token
from app.services.rate_limit import limiter

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> User:
    unauthorized = HTTPException(
        status_code=401,
        detail="Not authenticated",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if creds is None or not creds.credentials:
        raise unauthorized
    user = resolve_token(db, creds.credentials)
    if user is None:
        raise unauthorized
    return user


def require_role(minimum: str) -> Callable[..., User]:
    def checker(user: User = Depends(get_current_user)) -> User:
        if ROLE_RANK.get(user.role, 0) < ROLE_RANK[minimum]:
            raise HTTPException(status_code=403, detail="Your role does not allow this action")
        return user

    return checker


def limit_for_user(bucket: str, per_minute: Callable[[], int]) -> Callable[..., User]:
    """Per-user rate limit. `per_minute` is a callable so tests can change the setting."""

    def checker(user: User = Depends(get_current_user)) -> User:
        limiter.check(f"{bucket}:{user.id}", per_minute())
        return user

    return checker
