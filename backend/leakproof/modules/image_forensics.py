"""Multimedia forensics: metadata, ELA, comparison with the original, controlled transforms."""
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageChops, ImageOps

from leakproof.modules.watermark import as_bgr, psnr

# --------------------------------------------------------------------------
# Controlled transformations (used by tests and run_experiments.py)
# --------------------------------------------------------------------------
def t_jpeg(img, quality=50):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)

def t_resize(img, scale=0.5):
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=interp)

def t_crop(img, keep=0.9):
    h, w = img.shape[:2]
    ch, cw = int(h * keep), int(w * keep)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw].copy()

def t_blur(img, sigma=1.0):
    return cv2.GaussianBlur(img, (0, 0), sigma)

def t_brightness(img, beta=25):
    return np.clip(img.astype(np.int16) + int(beta), 0, 255).astype(np.uint8)

def t_contrast(img, alpha=1.25):
    return np.clip((img.astype(np.float32) - 128) * alpha + 128, 0, 255).astype(np.uint8)

def t_noise(img, sigma=5.0, seed=0):
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)

def t_rotate(img, angle=2.0):
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT)

def t_screenshot(img, scale=0.75, offset=(5, 3)):
    """SIMULATED screenshot: window offset (crop a few px) + display down-scaling.
    Real screenshots should still be tested manually."""
    dx, dy = offset
    return t_resize(img[dy:, dx:], scale)

def t_screen_photo(img, level="medium", seed=0):
    """SIMULATED photo of a screen: perspective skew, moire, vignette, defocus blur, gamma, sensor noise, JPEG q85.
    A simulation only: real camera photos must still be tested by hand."""
    rng = np.random.default_rng(seed)
    j, mo, sg, nz = {"mild": (0.02, 0.02, 0.8, 3), "medium": (0.05, 0.05, 1.3, 6), "heavy": (0.09, 0.09, 2.0, 10)}[level]
    h, w = img.shape[:2]
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = (src + rng.uniform(-j, j, src.shape) * np.float32([w, h]) + np.float32([w * 0.05, h * 0.05])).astype(np.float32)
    out = cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (int(w * 1.1), int(h * 1.1)), borderValue=(40, 40, 40))
    yy, xx = np.mgrid[:out.shape[0], :out.shape[1]]
    out = out.astype(np.float32) * (1 + mo * np.sin(xx * 0.9 + yy * 0.35))[..., None]
    out = out * (1 - 0.25 * (((xx - out.shape[1] / 2) / out.shape[1]) ** 2 + ((yy - out.shape[0] / 2) / out.shape[0]) ** 2) * 4)[..., None]
    out = cv2.GaussianBlur(out, (0, 0), sg)
    out = 255 * (np.clip(out, 0, 255) / 255) ** 1.15 + rng.normal(0, nz, out.shape)
    return cv2.imdecode(cv2.imencode(".jpg", np.clip(out, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])[1], cv2.IMREAD_COLOR)


def t_text(img, text="CONFIDENTIAL", seed=0):
    """Overlay text (white with dark outline) at a seeded position; used for experiments."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    out = img.copy()
    scale = max(0.8, w / 520.0)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    x = int(rng.integers(5, max(6, w - tw - 5)))
    y = int(rng.integers(th + 5, max(th + 6, h - 10)))
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 7, cv2.LINE_AA)
    cv2.putText(out, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3, cv2.LINE_AA)
    return out

def t_object(img, seed=0):
    """Paste an opaque coloured ellipse + rectangle (object insertion)."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    out = img.copy()
    cx, cy = int(rng.integers(w // 4, 3 * w // 4)), int(rng.integers(h // 4, 3 * h // 4))
    cv2.ellipse(out, (cx, cy), (w // 9, h // 11), 20, 0, 360, (30, 200, 240), -1, cv2.LINE_AA)
    cv2.rectangle(out, (cx + w // 10, cy), (cx + w // 10 + w // 8, cy + h // 7), (200, 40, 40), -1)
    return out

def t_removal(img, seed=0):
    """Remove a region by smoothing in content from elsewhere (crude inpainting)."""
    rng = np.random.default_rng(seed)
    h, w = img.shape[:2]
    out = img.copy()
    rw_, rh_ = w // 5, h // 6
    x, y = int(rng.integers(w // 6, w - rw_ - w // 6)), int(rng.integers(h // 6, h - rh_ - h // 6))
    sx, sy = int(rng.integers(0, w - 40)), int(rng.integers(0, h - 40))
    patch = cv2.resize(img[sy:sy + 40, sx:sx + 40], (rw_, rh_), interpolation=cv2.INTER_CUBIC)
    out[y:y + rh_, x:x + rw_] = cv2.GaussianBlur(patch, (0, 0), 5)
    return out

TRANSFORMS = {
    "jpeg_q90": (t_jpeg, {"quality": 90}), "jpeg_q70": (t_jpeg, {"quality": 70}),
    "jpeg_q50": (t_jpeg, {"quality": 50}),
    "resize_0.75": (t_resize, {"scale": 0.75}), "resize_0.5": (t_resize, {"scale": 0.5}),
    "crop_0.9": (t_crop, {"keep": 0.9}), "crop_0.7": (t_crop, {"keep": 0.7}),
    "blur_s1.0": (t_blur, {"sigma": 1.0}), "blur_s2.0": (t_blur, {"sigma": 2.0}),
    "brightness_+25": (t_brightness, {"beta": 25}), "brightness_-25": (t_brightness, {"beta": -25}),
    "contrast_1.25": (t_contrast, {"alpha": 1.25}), "contrast_0.8": (t_contrast, {"alpha": 0.8}),
    "noise_s5": (t_noise, {"sigma": 5}), "noise_s10": (t_noise, {"sigma": 10}),
    "rotate_1deg": (t_rotate, {"angle": 1.0}), "rotate_3deg": (t_rotate, {"angle": 3.0}),
    "screenshot_sim": (t_screenshot, {}),
    "text_overlay": (t_text, {}), "object_insert": (t_object, {}), "object_removal": (t_removal, {}),
}

def apply_transform(img, name):
    fn, kwargs = TRANSFORMS[name]
    return fn(img, **kwargs)


# --------------------------------------------------------------------------
# Metadata / ELA
# --------------------------------------------------------------------------
_STD_LUMA_Q = np.array([
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], dtype=np.float64)


def _estimate_jpeg_quality(pil_img):
    q = getattr(pil_img, "quantization", None)
    if not q or 0 not in q:
        return None
    table = np.array(q[0], dtype=np.float64)
    if table.size != 64:
        return None
    scale = float(np.mean((table * 100.0 - 50.0) / _STD_LUMA_Q))
    quality = (200 - scale) / 2 if scale <= 100 else 5000 / scale
    return int(round(max(1, min(100, quality))))


def _readable_exif(pil_img) -> dict:
    out = {}
    try:
        exif = pil_img.getexif()
        merged = dict(exif)
        try:
            merged.update(exif.get_ifd(0x8769))   # Exif sub-IFD (camera settings, dates)
        except Exception:
            pass
        for tag_id, value in merged.items():
            name = ExifTags.TAGS.get(tag_id, str(tag_id))
            if isinstance(value, bytes):
                value = value[:32].hex() + ("..." if len(value) > 32 else "")
            out[name] = str(value)[:120]
    except Exception:
        pass
    return out


def compute_ela(pil_img, quality: int = 90):
    """Error Level Analysis. Returns (ela_uint8_rgb_array, stats)."""
    rgb = pil_img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    diff = np.asarray(ImageChops.difference(rgb, Image.open(buf))).astype(np.float64)
    mx = float(diff.max())
    ela = np.clip(diff * (255.0 / mx if mx > 0 else 1.0), 0, 255).astype(np.uint8)
    return ela, {"max_error": mx, "mean_error": float(diff.mean()), "quality": quality}


def _open(source) -> Image.Image:
    if isinstance(source, Image.Image):
        return source
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(source))
    if isinstance(source, np.ndarray):
        return Image.fromarray(cv2.cvtColor(as_bgr(source), cv2.COLOR_BGR2RGB))
    return Image.open(source)


def analyze_image(source, reference=None, ela_out=None) -> dict:
    """Forensic analysis of a suspicious image.

    source:    path, bytes, PIL image or BGR array
    reference: optional path / BGR array of the registered original
    ela_out:   optional path where the ELA visualisation PNG is written
    """
    pil = _open(source)
    pil.load()
    fmt = pil.format or "N/A (in-memory array)"
    result = {"format": fmt, "mode": pil.mode, "width": pil.width, "height": pil.height,
              "exif": _readable_exif(pil), "jpeg_quality_estimate": _estimate_jpeg_quality(pil) if fmt == "JPEG" else None}
    obs = []
    if result["exif"]:
        obs.append(f"{len(result['exif'])} EXIF fields present.")
    else:
        obs.append("No EXIF metadata (common after screenshots, re-encoding or metadata stripping).")
    if result["jpeg_quality_estimate"]:
        obs.append(f"JPEG compression detected (estimated quality about {result['jpeg_quality_estimate']}).")

    ela, stats = compute_ela(pil)
    result["ela_stats"] = stats
    result["ela_path"] = None
    if ela_out is not None:
        Path(ela_out).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(ela).save(ela_out)
        result["ela_path"] = str(ela_out)
    obs.append("ELA is a visual indicator only; bright regions may reflect edges, texture or "
               "re-compression and do not prove manipulation.")

    if reference is not None:
        ref_bgr = cv2.imread(str(reference)) if isinstance(reference, (str, Path)) else as_bgr(reference)
        sus_bgr = as_bgr(np.asarray(pil.convert("RGB"))[..., ::-1].copy())
        rh, rw = ref_bgr.shape[:2]
        comp = {"reference_size": [rw, rh], "size_ratio_w": pil.width / rw, "size_ratio_h": pil.height / rh}
        if (pil.width, pil.height) == (rw, rh):
            comp["psnr_vs_original_db"] = psnr(sus_bgr, ref_bgr)
            obs.append(f"Same dimensions as the original; PSNR vs original = {comp['psnr_vs_original_db']:.1f} dB.")
        else:
            sx, sy = pil.width / rw, pil.height / rh
            if abs(sx - sy) < 0.02:
                obs.append(f"Uniformly rescaled to {sx * 100:.0f}% of the original size.")
            else:
                obs.append(f"Different aspect ratio (w x{sx:.2f}, h x{sy:.2f}): cropped or non-uniformly resized.")
            resized = cv2.resize(sus_bgr, (rw, rh), interpolation=cv2.INTER_CUBIC)
            comp["psnr_vs_original_db"] = psnr(resized, ref_bgr)
        result["comparison"] = comp
    result["observations"] = obs
    return result