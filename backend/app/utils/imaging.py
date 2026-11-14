from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class RasterImage:
    rgb: np.ndarray
    alpha: np.ndarray | None


def decode_raster(data: bytes) -> RasterImage:
    """Decode PNG, JPEG or WebP bytes into an orientation-corrected RGB array."""
    with Image.open(BytesIO(data)) as img:
        img = ImageOps.exif_transpose(img)
        has_alpha = img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info
        rgba = np.asarray(img.convert("RGBA"))

    rgb = np.ascontiguousarray(rgba[..., :3])
    alpha = np.ascontiguousarray(rgba[..., 3]) if has_alpha else None
    return RasterImage(rgb=rgb, alpha=alpha)


def encode_png(raster: RasterImage) -> bytes:
    """Lossless encode."""
    if raster.alpha is None:
        arr = raster.rgb
        mode = "RGB"
    else:
        arr = np.dstack([raster.rgb, raster.alpha])
        mode = "RGBA"

    buf = BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()