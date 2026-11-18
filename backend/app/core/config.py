from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    app_name: str = "Fingerprint Guard"
    database_url: str = "sqlite:///./data/app.db"
    storage_root: Path = Path("./data/storage")
    max_upload_bytes: int = 100 * 1024 * 1024
    cors_origins: list[str] = ["http://localhost:5173"]

    watermark_secret: str = ""
    watermark_max_pixels: int = 40_000_000

    investigation_max_sources: int = 50
    investigation_max_copy_hashes: int = 2000

    session_ttl_hours: int = 12
    login_rate_limit: int = 10
    detect_rate_limit: int = 20
    robustness_rate_limit: int = 30
settings = Settings()


def validate_for_production(s: Settings) -> None:
    """Refuse to start production with settings that would weaken the system."""
    if s.app_env != "production":
        return
    problems: list[str] = []
    if len(s.watermark_secret) < 64:
        problems.append("WATERMARK_SECRET must be set to 64 hex characters")
    if s.database_url.startswith("sqlite"):
        problems.append("DATABASE_URL must point to PostgreSQL in production")
    if "*" in s.cors_origins:
        problems.append("CORS_ORIGINS must list explicit origins, not '*'")
    if s.session_ttl_hours > 24:
        problems.append("SESSION_TTL_HOURS must not exceed 24 in production")
    if problems:
        raise RuntimeError("Unsafe production configuration: " + "; ".join(problems))
