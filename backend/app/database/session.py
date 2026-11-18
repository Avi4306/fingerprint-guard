from collections.abc import Iterator
from pathlib import Path

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import settings


class Base(DeclarativeBase):
    pass


_is_sqlite = settings.database_url.startswith("sqlite")
_connect_args = {"check_same_thread": False} if _is_sqlite else {}

engine = create_engine(settings.database_url, connect_args=_connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    # Import models so they register on Base.metadata before create_all runs.
    from app.database import models  # noqa: F401

    if _is_sqlite:
        db_path = Path(settings.database_url.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    Base.metadata.create_all(bind=engine)

    # create_all creates new tables but does not add fields to existing ones.
    # This additive migration upgrades databases created before signed issuance
    # records were added to fingerprint copies.
    columns = {
        column["name"]
        for column in inspect(engine).get_columns("fingerprint_copies")
    }
    if "issuance_record" not in columns:
        with engine.begin() as connection:
            connection.execute(text(
                "ALTER TABLE fingerprint_copies "
                "ADD COLUMN issuance_record JSON"
            ))


def get_db() -> Iterator[Session]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
