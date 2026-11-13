from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_env: Literal["development", "test", "production"] = "development"
    app_name: str = "Fingerprint Guard"
    database_url: str = "sqlite:///./data/app.db"
    storage_root: Path = Path("./data/storage")
    max_upload_bytes: int = 15 * 1024 * 1024
    cors_origins: list[str] = ["http://localhost:5173"]

    # Watermarking (Phase 2)
    watermark_secret: str = ""
    watermark_key_file: Path = Path("./data/watermark.key")
    watermark_payload_bits: int = 64
    watermark_strength: float = 3.0
    watermark_max_repetitions: int = 4
    watermark_max_pixels: int = 8_000_000

    # Neural watermarking (Phase 3)
    watermark_engine: Literal["spread", "neural"] = "spread"
    neural_checkpoint: Path = Path("./data/models/hidden_active.pt")
    neural_max_pixels: int = 2_000_000
    torch_device: str = "auto"

    # Fingerprint codes (Phase 5)
    fingerprint_scheme: Literal["rs", "tardos"] = "rs"
    rs_parity_bytes: int = 4
    tardos_cutoff: float = 0.05
    attribution_fpr: float = 1e-6
    erasure_confidence: float = 0.2

    # Leak investigation (Phase 6)
    attribution_min_confidence: float = 0.5
    attribution_min_margin: float = 0.05
    legacy_detection_threshold: float = 0.1
    investigation_max_sources: int = 50
    investigation_max_copy_hashes: int = 2000

    # Security (Phase 7)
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
