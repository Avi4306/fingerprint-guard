from math import isfinite
import base64

import cv2

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import limit_for_user, require_role
from app.core.config import settings
from app.database.models import AuditLog, FingerprintCopy, SourceImage, User
from app.database.session import get_db
from app.schemas.schemas import (
    AttackOut,
    CollusionReport,
    CollusionRequest,
    RobustnessReport,
    RobustnessPreviewRequest,
    RobustnessRequest,
)
from app.services.auth import ADMIN, INVESTIGATOR, VIEWER
from app.services.fingerprint_service import WatermarkError
from leakproof.config import WM_VERSION
from app.services.robustness import ATTACKS, combine_copies, make_attack_sample, run_suite, score_colluders
from app.services.storage import StorageBackend, get_storage
from app.utils.imaging import RasterImage, decode_raster, encode_png

router = APIRouter(prefix="/robustness", tags=["robustness"])

OTHER_COPIES_SAMPLE = 20


def _copy_delta(copy: FingerprintCopy) -> float:
    record = copy.issuance_record

    if not isinstance(record, dict):
        raise HTTPException(
            status_code=422,
            detail="Copy has no valid issuance record",
        )

    params = record.get("watermark_params")

    if not isinstance(params, dict) or params.get("version") != WM_VERSION:
        raise HTTPException(
            status_code=422,
            detail="Copy has invalid watermark parameters",
        )

    delta = params.get("delta")

    if isinstance(delta, bool) or not isinstance(delta, (int, float)):
        raise HTTPException(
            status_code=422,
            detail="Copy has invalid watermark strength",
        )

    delta = float(delta)

    if not isfinite(delta) or not 0 < delta <= 255:
        raise HTTPException(
            status_code=422,
            detail="Copy has invalid watermark strength",
        )

    return delta
@router.get("/attacks", response_model=list[AttackOut], dependencies=[Depends(require_role(VIEWER))])
def list_attacks():
    return [
        AttackOut(
            name=spec.name,
            label=spec.label,
            description=spec.description,
            level_unit=spec.level_unit,
            levels=list(spec.levels),
            geometry_preserved=spec.geometry_preserved,
        )
        for spec in ATTACKS.values()
    ]


@router.post(
    "/test",
    response_model=RobustnessReport,
    dependencies=[Depends(limit_for_user("robustness", lambda: settings.robustness_rate_limit))],
)
def run_robustness_test(
    payload: RobustnessRequest,
    user: User = Depends(require_role(INVESTIGATOR)),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    """
    Attack a stored copy and report how well its payload survives.
    Payloads are compared internally and never returned.
    """
    copy = db.get(FingerprintCopy, payload.copy_id)
    if copy is None or not copy.payload_bits or not copy.storage_key:
        raise HTTPException(status_code=404, detail="Fingerprint copy not found")

    requested = payload.attacks or list(ATTACKS)
    unknown = [name for name in requested if name not in ATTACKS]
    if unknown:
        raise HTTPException(status_code=422, detail=f"Unknown attacks: {', '.join(unknown)}")
    attack_names = list(dict.fromkeys(requested))

    source = db.get(SourceImage, copy.source_id)
    if source is None or not source.storage_key:
        raise HTTPException(status_code=404, detail="Source image not found")

    marked = decode_raster(storage.get(copy.storage_key)).rgb
    original = decode_raster(storage.get(source.storage_key)).rgb

    others = db.scalars(
        select(FingerprintCopy)
        .where(
            FingerprintCopy.source_id == copy.source_id,
            FingerprintCopy.id != copy.id,
            FingerprintCopy.storage_key.is_not(None),
        )
        .limit(OTHER_COPIES_SAMPLE)
    ).all()
    other_rgbs = [decode_raster(storage.get(o.storage_key)).rgb for o in others]

    delta = _copy_delta(copy)

    try:
        result = run_suite(
            marked=marked,
            payload=copy.payload_bits,
            original=original,
            other_rgbs=other_rgbs,
            attack_names=attack_names,
            trials=payload.trials,
            threshold=payload.detection_threshold,
            seed=payload.seed,
            delta=delta,
        )
    except (WatermarkError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    db.add(
        AuditLog(
            action="robustness.test",
            entity_type="fingerprint_copy",
            entity_id=copy.id,
            summary=f"Robustness test: {len(attack_names)} attacks x {payload.trials} trials",
            actor=user.username,
        )
    )
    db.commit()

    return RobustnessReport(
        copy_id=copy.id,
        source_id=copy.source_id,
        engine=WM_VERSION,
        payload_bits=len(copy.payload_bits),
        trials=payload.trials,
        detection_threshold=payload.detection_threshold,
        **result,
    )


@router.post(
    "/preview",
    dependencies=[Depends(limit_for_user("robustness", lambda: settings.robustness_rate_limit))],
)
def preview_attack(
    payload: RobustnessPreviewRequest,
    _user: User = Depends(require_role(INVESTIGATOR)),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    """Return the exact deterministic first trial sample for an attack and level."""
    copy = db.get(FingerprintCopy, payload.copy_id)
    if copy is None or not copy.storage_key:
        raise HTTPException(status_code=404, detail="Fingerprint copy not found")
    if payload.attack not in ATTACKS:
        raise HTTPException(status_code=422, detail=f"Unknown attack: {payload.attack}")

    marked = decode_raster(storage.get(copy.storage_key)).rgb
    try:
        attacked = make_attack_sample(
            marked=marked,
            attack_name=payload.attack,
            level=payload.level,
            seed=payload.seed,
        )
        image_data = encode_png(RasterImage(rgb=attacked, alpha=None))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return Response(
        content=image_data,
        media_type="image/png",
        headers={
            "Cache-Control": "private, no-store",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post("/collusion", response_model=CollusionReport, dependencies=[Depends(require_role(ADMIN))])
def run_collusion(
    payload: CollusionRequest,
    user: User = Depends(require_role(ADMIN)),
    db: Session = Depends(get_db),
    storage: StorageBackend = Depends(get_storage),
):
    """
    Combine several copies of the same image the way colluders would, then check which
    colluders' payloads are still detectable. Returns recipient references, so admin only.
    """
    if len(set(payload.copy_ids)) != len(payload.copy_ids):
        raise HTTPException(status_code=422, detail="Copy IDs must be unique")

    copies = [db.get(FingerprintCopy, cid) for cid in payload.copy_ids]
    if any(c is None or not c.payload_bits or not c.storage_key for c in copies):
        raise HTTPException(status_code=404, detail="One or more fingerprint copies were not found")

    source_ids = {c.source_id for c in copies}
    if len(source_ids) != 1:
        raise HTTPException(status_code=422, detail="All copies must come from the same source image")

    rasters = [decode_raster(storage.get(c.storage_key)).rgb for c in copies]
    if any(r.shape != rasters[0].shape for r in rasters):
        raise HTTPException(status_code=422, detail="Copies must have identical dimensions")

    combined = combine_copies(rasters, payload.mode, payload.seed)
    source_id = copies[0].source_id

    deltas = {_copy_delta(copy) for copy in copies}

    if len(deltas) != 1:
        raise HTTPException(
            status_code=422,
            detail="Copies use different watermark strengths",
        )

    delta = deltas.pop()

    try:
        targets = [
            (copy.id, copy.recipient.reference, copy.payload_bits)
            for copy in copies
        ]

        results = score_colluders(
            combined,
            targets,
            payload.detection_threshold,
            delta=delta,
        )
    except (WatermarkError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    detected = sum(1 for r in results if r["detected"])
    ok, encoded_preview = cv2.imencode(".png", cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode the collusion preview")
    db.add(
        AuditLog(
            action="robustness.collusion",
            entity_type="source_image",
            entity_id=source_id,
            summary=f"Collusion test: {len(copies)} copies, mode={payload.mode}, {detected} detected",
            actor=user.username,
        )
    )
    db.commit()

    return CollusionReport(
        source_id=source_id,
        engine=WM_VERSION,
        mode=payload.mode,
        colluder_count=len(copies),
        detected_count=detected,
        results=results,
        preview_data_url="data:image/png;base64," + base64.b64encode(encoded_preview.tobytes()).decode("ascii"),
        note=(
            "Detection of a colluder means its payload is still recoverable from the combined image. "
            "It is probabilistic evidence, not proof of who leaked the image."
        ),
    )
