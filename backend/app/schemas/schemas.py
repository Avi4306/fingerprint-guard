from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.database.models import FingerprintCopy


class ImageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    description: str
    tags: list[str]
    original_filename: str
    mime_type: str
    width: int
    height: int
    size_bytes: int
    sha256: str
    created_at: datetime


class RecipientCreate(BaseModel):
    display_name: str = Field(min_length=1, max_length=120)
    email: EmailStr | None = None
    notes: str = Field(default="", max_length=2000)


class RecipientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    display_name: str
    email: str | None
    reference: str
    notes: str
    created_at: datetime
    copy_count: int


class DashboardStats(BaseModel):
    total_images: int
    total_recipients: int
    total_copies: int
    total_investigations: int
    successful_detections: int


class AuditEntryOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    action: str
    entity_type: str
    entity_id: str
    summary: str
    created_at: datetime


class DashboardOut(BaseModel):
    stats: DashboardStats
    recent_activity: list[AuditEntryOut]


# ---------- Fingerprints ----------

class EmbedRequest(BaseModel):
    source_id: str = Field(min_length=1, max_length=36)
    recipient_ids: list[str] = Field(min_length=1, max_length=200)


class FingerprintCopyOut(BaseModel):
    id: str
    source_id: str
    source_title: str
    recipient_id: str
    recipient_name: str
    recipient_reference: str
    status: str
    scheme: str
    # Only the length is exposed. The payload itself is reserved for investigations.
    payload_length: int
    psnr_db: float | None
    created_at: datetime


class EmbedResultItem(BaseModel):
    recipient_id: str
    recipient_name: str
    created: bool
    fingerprint: FingerprintCopyOut
    reason: str | None


class EmbedResponse(BaseModel):
    source_id: str
    created_count: int
    skipped_count: int
    results: list[EmbedResultItem]


class ExtractResponse(BaseModel):
    source_id: str
    payload: str
    payload_length: int
    bit_confidence: list[float]
    confidence: float


def to_copy_out(copy: FingerprintCopy) -> FingerprintCopyOut:
    raw = copy.payload_bits or ""
    is_hex = len(raw) > 0 and len(raw) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in raw)
    bit_len = len(raw) * 4 if is_hex else len(raw)
    return FingerprintCopyOut(
        id=copy.id,
        source_id=copy.source_id,
        source_title=copy.source.title,
        recipient_id=copy.recipient_id,
        recipient_name=copy.recipient.display_name,
        recipient_reference=copy.recipient.reference,
        status=copy.status,
        scheme=copy.scheme,
        payload_length=bit_len,
        psnr_db=copy.psnr_db,
        created_at=copy.created_at,
    )


# ---------- Models ----------

class ModelStatusOut(BaseModel):
    kind: str
    usable: bool
    engine: str
    checkpoint_path: str
    message_bits: int | None
    train_steps: int | None
    val_ber: float | None
    provenance: str | None
    source: str | None
    sha256_verified: bool
    notes: list[str]
    device: str | None
    torch_available: bool


# ---------- Robustness ----------

class RobustnessRequest(BaseModel):
    copy_id: str = Field(min_length=1, max_length=36)
    attacks: list[str] | None = Field(default=None, max_length=20)
    trials: int = Field(default=3, ge=1, le=10)
    detection_threshold: float = Field(default=0.1, ge=0.0, le=0.5)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class RobustnessPreviewRequest(BaseModel):
    copy_id: str = Field(min_length=1, max_length=36)
    attack: str = Field(min_length=1, max_length=32)
    level: float
    seed: int = Field(default=0, ge=0, le=2**31 - 1)


class AttackOut(BaseModel):
    name: str
    label: str
    description: str
    level_unit: str
    levels: list[float]
    geometry_preserved: bool


class LevelResult(BaseModel):
    level: float
    label: str
    trials: int
    mean_ber: float
    recovery_rate: float
    detection_rate: float
    mean_confidence: float
    mean_psnr_db: float | None
    mean_runtime_ms: float
    errors: int


class AttackResult(BaseModel):
    name: str
    label: str
    geometry_preserved: bool
    levels: list[LevelResult]


class RobustnessReport(BaseModel):
    copy_id: str
    source_id: str
    engine: str
    payload_bits: int
    trials: int
    detection_threshold: float
    baseline_ber: float
    baseline_detected: bool
    unmarked_original_ber: float
    false_positive: bool
    false_attribution_rate: float | None
    other_copies_tested: int
    overall_recovery_rate: float
    overall_detection_rate: float
    mean_ber: float
    attacks: list[AttackResult]


class CollusionRequest(BaseModel):
    copy_ids: list[str] = Field(min_length=2, max_length=5)
    mode: Literal["average", "random"] = "average"
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    detection_threshold: float = Field(default=0.1, ge=0.0, le=0.5)


class ColluderResult(BaseModel):
    copy_id: str
    recipient_reference: str
    ber: float
    confidence: float
    detected: bool


class CollusionReport(BaseModel):
    source_id: str
    engine: str
    mode: str
    colluder_count: int
    detected_count: int
    results: list[ColluderResult]
    note: str


# ---------- Investigations ----------

class InvestigationSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    filename: str
    verdict: str
    confidence: float
    source_id: str | None
    copy_id: str | None
    sources_evaluated: int
    engine: str


class InvestigationDetail(InvestigationSummary):
    file_sha256: str
    width: int
    height: int
    created_by: str | None
    result: dict[str, Any]
