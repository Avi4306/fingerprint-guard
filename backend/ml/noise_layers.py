"""
Differentiable distortions used as the attack simulator during training.

Each distortion maps a float tensor (B, 3, H, W) in [0, 1] to another tensor of the
same range and keeps gradients. A strength in [0, 1] maps to each distortion's own
parameter range.

JPEG and WebP are differentiable surrogates (DCT quantization with a straight-through
estimator), not bit-exact codecs. Phase 4 measures robustness against real codecs.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import torch
import torch.nn.functional as F

Tensor = torch.Tensor


def gaussian_blur(img: Tensor, sigma: float) -> Tensor:
    radius = max(1, int(math.ceil(3 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=img.device, dtype=img.dtype)
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    kernel = kernel / kernel.sum()
    channels = img.shape[1]
    pad = radius
    kx = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    ky = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    x = F.pad(img, (pad, pad, 0, 0), mode="replicate")
    x = F.conv2d(x, kx, groups=channels)
    x = F.pad(x, (0, 0, pad, pad), mode="replicate")
    return F.conv2d(x, ky, groups=channels)


def gaussian_noise(img: Tensor, std: float) -> Tensor:
    return (img + torch.randn_like(img) * std).clamp(0.0, 1.0)


def color_shift(img: Tensor, magnitude: float) -> Tensor:
    b = img.shape[0]
    shape = (b, 3, 1, 1)
    gain = 1.0 + (torch.rand(shape, device=img.device, dtype=img.dtype) * 2 - 1) * magnitude
    bias = (torch.rand(shape, device=img.device, dtype=img.dtype) * 2 - 1) * magnitude * 0.5
    contrast = 1.0 + (torch.rand((b, 1, 1, 1), device=img.device, dtype=img.dtype) * 2 - 1) * magnitude
    mean = img.mean(dim=(1, 2, 3), keepdim=True)
    out = (img - mean) * contrast + mean
    return (out * gain + bias).clamp(0.0, 1.0)


def sharpen(img: Tensor, amount: float) -> Tensor:
    return (img + amount * (img - gaussian_blur(img, 1.0))).clamp(0.0, 1.0)


def resize_roundtrip(img: Tensor, scale: float) -> Tensor:
    _, _, h, w = img.shape
    small = F.interpolate(
        img,
        size=(max(8, int(h * scale)), max(8, int(w * scale))),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)


def random_crop(img: Tensor, keep: float) -> Tensor:
    """Crop a random window with the given fraction of each side. Output is smaller."""
    _, _, h, w = img.shape
    ch = max(8, round(h * keep))
    cw = max(8, round(w * keep))
    top = random.randint(0, h - ch)
    left = random.randint(0, w - cw)
    return img[:, :, top : top + ch, left : left + cw]


def rotate(img: Tensor, degrees: float) -> Tensor:
    b = img.shape[0]
    angle = (torch.rand(b, device=img.device, dtype=img.dtype) * 2 - 1) * math.radians(degrees)
    cos, sin = torch.cos(angle), torch.sin(angle)
    zeros = torch.zeros_like(angle)
    theta = torch.stack(
        [torch.stack([cos, -sin, zeros], dim=1), torch.stack([sin, cos, zeros], dim=1)], dim=1
    )
    grid = F.affine_grid(theta, list(img.shape), align_corners=True)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def _solve_homography(src: Tensor, dst: Tensor) -> Tensor:
    """src, dst: (B, 4, 2). Returns (B, 3, 3) H such that dst ~ H @ src in homogeneous coordinates."""
    x, y = src[..., 0], src[..., 1]
    u, v = dst[..., 0], dst[..., 1]
    zeros, ones = torch.zeros_like(x), torch.ones_like(x)
    rows_u = torch.stack([x, y, ones, zeros, zeros, zeros, -u * x, -u * y], dim=-1)
    rows_v = torch.stack([zeros, zeros, zeros, x, y, ones, -v * x, -v * y], dim=-1)
    system = torch.cat([rows_u, rows_v], dim=1)
    rhs = torch.cat([u, v], dim=1).unsqueeze(-1)
    params = torch.linalg.solve(system, rhs).squeeze(-1)
    return torch.cat([params, ones[:, :1]], dim=1).reshape(-1, 3, 3)


def perspective(img: Tensor, magnitude: float) -> Tensor:
    """Random perspective warp. magnitude is the corner displacement in normalized coordinates."""
    b, _, h, w = img.shape
    base = torch.tensor(
        [[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]], device=img.device, dtype=img.dtype
    ).expand(b, 4, 2)
    jitter = (torch.rand(b, 4, 2, device=img.device, dtype=img.dtype) * 2 - 1) * magnitude
    # H maps output coordinates to input coordinates.
    H = _solve_homography(base, base + jitter)
    ys = torch.linspace(-1, 1, h, device=img.device, dtype=img.dtype)
    xs = torch.linspace(-1, 1, w, device=img.device, dtype=img.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    coords = torch.stack([gx, gy, torch.ones_like(gx)], dim=0).reshape(3, -1)
    mapped = H @ coords
    grid = (mapped[:, :2] / mapped[:, 2:3]).permute(0, 2, 1).reshape(b, h, w, 2)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=True)


def screenshot(img: Tensor, strength: float) -> Tensor:
    """Approximates a screenshot of a scaled display: slight color change, blur, rescale, sensor noise."""
    out = color_shift(img, 0.1 * strength)
    out = gaussian_blur(out, 0.5 + 0.5 * strength)
    out = resize_roundtrip(out, 1.0 - 0.3 * strength)
    return gaussian_noise(out, 0.005 + 0.01 * strength)


# ---------- JPEG / WebP surrogate ----------

_LUMA_Q = [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
]


def _dct_matrix(device, dtype) -> Tensor:
    n = torch.arange(8, device=device, dtype=dtype)
    k = n.view(-1, 1)
    mat = torch.cos((2 * n.view(1, -1) + 1) * k * math.pi / 16)
    mat[0] *= math.sqrt(1 / 8)
    mat[1:] *= math.sqrt(2 / 8)
    return mat


def _quant_table(quality: int, device, dtype) -> Tensor:
    q = min(max(int(quality), 1), 100)
    scale = 5000 / q if q < 50 else 200 - 2 * q
    base = torch.tensor(_LUMA_Q, device=device, dtype=dtype)
    return torch.clamp(torch.floor((base * scale + 50) / 100), 1, 255)


def _rgb_to_ycc(x: Tensor) -> Tensor:
    r, g, b = x.unbind(1)
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    return torch.stack([y, cb, cr], dim=1)


def _ycc_to_rgb(x: Tensor) -> Tensor:
    y, cb, cr = x.unbind(1)
    cb, cr = cb - 0.5, cr - 0.5
    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    return torch.stack([r, g, b], dim=1).clamp(0.0, 1.0)


def jpeg_approx(img: Tensor, quality: int, chroma_subsample: bool = False) -> Tensor:
    """
    Block-DCT quantization with a straight-through rounding step.
    Uses the luminance table for all channels, which is an approximation.
    chroma_subsample=True adds 4:2:0-style chroma downsampling, used as the WebP surrogate.
    """
    b, _, h, w = img.shape
    ycc = _rgb_to_ycc(img)
    if chroma_subsample:
        chroma = F.avg_pool2d(ycc[:, 1:], kernel_size=2, ceil_mode=True)
        chroma = F.interpolate(chroma, size=(h, w), mode="nearest")
        ycc = torch.cat([ycc[:, :1], chroma], dim=1)

    ph, pw = (-h) % 8, (-w) % 8
    x = F.pad(ycc * 255.0 - 128.0, (0, pw, 0, ph), mode="replicate")
    h2, w2 = h + ph, w + pw
    blocks = x.reshape(b, 3, h2 // 8, 8, w2 // 8, 8).permute(0, 1, 2, 4, 3, 5)

    dct = _dct_matrix(img.device, img.dtype)
    q = _quant_table(quality, img.device, img.dtype)
    coeffs = dct @ blocks @ dct.T
    scaled = coeffs / q
    quantized = scaled + (torch.round(scaled) - scaled).detach()
    recon = dct.T @ (quantized * q) @ dct

    x = recon.permute(0, 1, 2, 4, 3, 5).reshape(b, 3, h2, w2)[:, :, :h, :w]
    return _ycc_to_rgb((x + 128.0) / 255.0)


# ---------- Registry ----------

DISTORTIONS: dict[str, Callable[[Tensor, float], Tensor]] = {
    "identity": lambda x, s: x,
    "jpeg": lambda x, s: jpeg_approx(x, quality=round(90 - 60 * s)),
    "webp": lambda x, s: jpeg_approx(x, quality=round(85 - 60 * s), chroma_subsample=True),
    "blur": lambda x, s: gaussian_blur(x, 0.5 + 2.0 * s),
    "noise": lambda x, s: gaussian_noise(x, 0.01 + 0.06 * s),
    "resize": lambda x, s: resize_roundtrip(x, 1.0 - 0.6 * s),
    "crop": lambda x, s: random_crop(x, 1.0 - 0.4 * s),
    "rotate": lambda x, s: rotate(x, 15.0 * s),
    "perspective": lambda x, s: perspective(x, 0.2 * s),
    "color": lambda x, s: color_shift(x, 0.15 * s),
    "sharpen": lambda x, s: sharpen(x, 1.5 * s),
    "screenshot": screenshot,
}


def apply_distortion(name: str, img: Tensor, strength: float) -> Tensor:
    if name not in DISTORTIONS:
        raise KeyError(f"Unknown distortion: {name}")
    return DISTORTIONS[name](img, min(max(float(strength), 0.0), 1.0))
