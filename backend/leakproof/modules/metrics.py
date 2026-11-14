"""Image similarity metrics (PSNR, SSIM), optionally restricted to a validity mask."""
import cv2
import numpy as np


def _gray(img) -> np.ndarray:
    img = np.asarray(img)
    if img.ndim == 3:
        img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    return img.astype(np.float64)


def psnr(a, b, mask=None) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = (a - b) ** 2
    if mask is not None:
        m = np.asarray(mask) > 0
        if d.ndim == 3:
            d = d.mean(axis=2)
        if not m.any():
            return float("nan")
        mse = d[m].mean()
    else:
        mse = d.mean()
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def ssim_map(a, b) -> np.ndarray:
    """Standard SSIM (Gaussian window 11x11, sigma 1.5) on grayscale; returns the per-pixel map."""
    x, y = _gray(a), _gray(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2

    def f(z):
        return cv2.GaussianBlur(z, (11, 11), 1.5, borderType=cv2.BORDER_REFLECT)
    mx, my = f(x), f(y)
    sxx, syy, sxy = f(x * x) - mx * mx, f(y * y) - my * my, f(x * y) - mx * my
    return ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))


def ssim(a, b, mask=None) -> float:
    m = ssim_map(a, b)
    if mask is not None:
        v = cv2.erode((np.asarray(mask) > 0).astype(np.uint8), np.ones((11, 11), np.uint8)) > 0  # skip window edges
        return float(m[v].mean()) if v.any() else float("nan")
    return float(m[5:-5, 5:-5].mean())
