
from fastapi import APIRouter, Depends

from app.api.deps import require_role
from app.schemas.schemas import ModelStatusOut
from app.services.auth import VIEWER
from leakproof.config import PAYLOAD_BITS, WM_VERSION, PATHS

router = APIRouter(
    prefix="/models",
    tags=["models"],
    dependencies=[Depends(require_role(VIEWER))],
)


@router.get("/status", response_model=ModelStatusOut)
def model_status():
    return ModelStatusOut(
        kind="local",
        usable=True,
        engine=WM_VERSION,
        checkpoint_path=str(PATHS.keys_dir),
        message_bits=PAYLOAD_BITS,
        train_steps=None,
        val_ber=None,
        provenance="DCT-QIM watermarking",
        source="LeakProof",
        sha256_verified=False,
        notes=[
            "Using the LeakProof DCT-QIM watermarking engine.",
            "This engine does not require a neural checkpoint.",
        ],
        device=None,
        torch_available=False,
    )
