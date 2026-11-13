from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class RasterImage:
    rgb: np.ndarray  # (H, W, 3) uint8
    alpha: np.ndarray | None  # (H, W) uint8, or None if the source had no alpha channel


def decode_raster(data: bytes) -> RasterImage:
    """Decode PNG, JPEG or WebP bytes into an RGB array plus optional alpha."""
    with Image.open(BytesIO(data)) as img:
        has_alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
        rgba = np.asarray(img.convert("RGBA"))

    rgb = np.ascontiguousarray(rgba[..., :3])
    alpha = np.ascontiguousarray(rgba[..., 3]) if has_alpha else None
    return RasterImage(rgb=rgb, alpha=alpha)


def encode_png(raster: RasterImage) -> bytes:
    """Lossless encode. Watermarks only survive lossless storage in the spread engine."""
    if raster.alpha is None:
        arr = raster.rgb
        mode = "RGB"
    else:
        arr = np.dstack([raster.rgb, raster.alpha])
        mode = "RGBA"

    buf = BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()
