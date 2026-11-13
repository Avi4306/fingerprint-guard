from dataclasses import asdict

from fastapi import APIRouter, Depends

from app.api.deps import require_role
from app.core.config import settings
from app.schemas.schemas import ModelStatusOut
from app.services.auth import VIEWER
from app.services.model_registry import get_model_status

router = APIRouter(prefix="/models", tags=["models"], dependencies=[Depends(require_role(VIEWER))])


def _runtime() -> tuple[bool, str | None]:
    try:
        from ml.device import get_device
    except ImportError:
        return False, None
    try:
        return True, str(get_device(settings.torch_device))
    except Exception:
        return False, None


@router.get("/status", response_model=ModelStatusOut)
def model_status():
    """
    Reports whether the encoder is untrained, locally trained, or pretrained.
    `usable` is false for untrained models, and the neural engine refuses to embed.
    """
    status = get_model_status()
    torch_available, device = _runtime()
    return ModelStatusOut(**asdict(status), device=device, torch_available=torch_available)
