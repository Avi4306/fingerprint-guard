import os
from dataclasses import dataclass
from io import BytesIO


from PIL import Image, ImageOps

class ImageValidationError(ValueError):
    """Raised when an upload is not an acceptable image."""


# Pillow format name -> (file extension, MIME type)
ALLOWED_FORMATS: dict[str, tuple[str, str]] = {
    "PNG": ("png", "image/png"),
    "JPEG": ("jpg", "image/jpeg"),
    "WEBP": ("webp", "image/webp"),
}
MAX_DIMENSION = 8000
# Upper bound on decoded pixels. Pillow raises DecompressionBombError at twice this value.
MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


@dataclass(frozen=True)
class ImageInfo:
    format: str
    extension: str
    mime_type: str
    width: int
    height: int



def inspect_image(data: bytes, max_bytes: int) -> ImageInfo:
    """Validate raw upload bytes. Checks size, real image content, format, dimensions and pixel count."""
    if not data:
        raise ImageValidationError("Uploaded file is empty")
    if len(data) > max_bytes:
        raise ImageValidationError(f"File exceeds the upload limit of {max_bytes} bytes")

    try:
        with Image.open(BytesIO(data)) as probe:
            fmt = probe.format or ""
            probe.verify()

        if fmt not in ALLOWED_FORMATS:
            raise ImageValidationError(
                f"Unsupported image format: {fmt or 'unknown'}. Use PNG, JPEG or WebP"
            )

        with Image.open(BytesIO(data)) as image:
            oriented = ImageOps.exif_transpose(image)
            width, height = oriented.size

    except ImageValidationError:
        raise
    except (
        OSError,
        SyntaxError,
        ValueError,
        RuntimeError,
        Image.DecompressionBombError,
    ) as exc:
        raise ImageValidationError("File is not a readable image") from exc

    if width <= 0 or height <= 0 or width > MAX_DIMENSION or height > MAX_DIMENSION:
        raise ImageValidationError(f"Image dimensions must be at most {MAX_DIMENSION}px per side")

    if width * height > MAX_PIXELS:
        raise ImageValidationError("Image has too many pixels")

    extension, mime_type = ALLOWED_FORMATS[fmt]

    return ImageInfo(
        format=fmt,
        extension=extension,
        mime_type=mime_type,
        width=width,
        height=height,
    )


def sanitize_filename(name: str) -> str:
    """Strip any directory components and cap the length."""
    base = os.path.basename(name.replace("\\", "/")).strip()
    return (base or "upload")[:255]
