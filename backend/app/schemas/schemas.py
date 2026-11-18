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


class EmbeddingVisualsOut(BaseModel):
    threshold: int
    amplification: int
    note: str
    images: dict[str, str]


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
    embedding_visuals: EmbeddingVisualsOut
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
    visualization = (
        copy.issuance_record.get("embedding_visuals")
        if isinstance(copy.issuance_record, dict)
        else None
    ) or {}
    note = visualization.get("note") or (
        "Spatial pixel differences from DCT-QIM embedding; this does not expose "
        "DCT coefficients or imply that each changed pixel independently carries a bit."
    )
    return FingerprintCopyOut(
        id=copy.id,
        source_id=copy.source_id,
        source_title=copy.source.title,
        recipient_id=copy.recipient_id,
        recipient_name=copy.recipient.display_name,
        recipient_reference=copy.recipient.reference,
        status=copy.status,
        scheme=copy.scheme,
        payload_length=len(copy.payload_bits or ""),
        psnr_db=copy.psnr_db,
        embedding_visuals=EmbeddingVisualsOut(
            threshold=int(visualization.get("threshold", 1)),
            amplification=int(visualization.get("amplification", 8)),
            note=note,
            images={
                name: f"/fingerprints/{copy.id}/visuals/{name}"
                for name in (
                    "original",
                    "watermarked",
                    "pixel_change_mask",
                    "pixel_difference_intensity",
                    "pixel_difference_amplified",
                )
            },
        ),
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
    valid_trials: int
    mean_ber: float | None
    recovery_rate: float
    detection_rate: float
    mean_confidence: float | None
    direct_valid_trials: int
    direct_mean_ber: float | None
    direct_recovery_rate: float | None
    direct_detection_rate: float | None
    direct_mean_confidence: float | None
    mean_psnr_db: float | None
    mean_runtime_ms: float
    errors: int
    direct_errors: int
    alignment_failures: int
    extraction_failures: int
    payload_mismatches: int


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
    runtime_ms: float
    estimated_pixel_work: int
    baseline_ber: float | None
    baseline_detected: bool | None
    baseline_failure_stage: str | None
    unmarked_original_ber: float | None
    unmarked_failure_stage: str | None
    false_positive: bool | None
    false_attribution_rate: float | None
    other_copies_tested: int
    other_copy_extraction_failures: int
    valid_attack_trials: int
    alignment_successes: int
    alignment_failures: int
    extraction_failures: int
    payload_mismatches: int
    overall_recovery_rate: float
    overall_detection_rate: float
    mean_ber: float | None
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
