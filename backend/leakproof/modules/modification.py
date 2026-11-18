"""Reference-based modification analysis of an UNKNOWN suspicious image.

Nothing here knows which transformations were applied. Given the suspicious image and the
registered reference (issued copy if known, else the original) we
  1. align them (SIFT + RANSAC homography) and read the geometry off the homography,
  2. bring both to a common "working frame" and fit a global tone model,
  3. estimate blur, noise and compression from the aligned pair,
  4. look for localised differences (text / object insertion or removal),
and emit one finding per modification type with measurements and an evidence level:

  confirmed  - measured directly (geometry from the homography, format/quantisation tables)
  estimated  - parameter fitted from pixel data (tone, blur, noise, blockiness)
  suspected  - heuristic indicator only (text/object edits, screenshot, camera capture)
  not_detected / inconclusive

The final image alone cannot reveal the ORDER of operations, and not every modification is
detectable (a mild blur, light noise or tiny edit can stay below the measurement floor).
"""
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from leakproof.modules import alignment
from leakproof.modules.image_matching import load_bgr
from leakproof.modules.metrics import psnr, ssim, ssim_map

MAX_WORK = 1200            # cap the working frame (longest side) for speed
CONF = {"confirmed": 3, "estimated": 2, "suspected": 1, "inconclusive": 0, "not_detected": 0}

COMMON_SCREENS = {(1920, 1080), (1366, 768), (1536, 864), (1440, 900), (2560, 1440), (1280, 720),
                  (1280, 800), (1600, 900), (2880, 1800), (3840, 2160), (2560, 1600), (1680, 1050),
                  (1024, 768), (1440, 810), (2048, 1152), (1792, 1120), (1470, 956)}


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)


def working_frames(sus, ref, H, scale):
    """Return (ref_w, sus_w, mask_w, k). k = working-frame size relative to the reference."""
    rh, rw = ref.shape[:2]
    k = float(min(1.0, scale, MAX_WORK / max(rh, rw)))
    p = k / scale                                   # pre-shrink factor for the suspicious image
    ww, wh = max(8, int(round(rw * k))), max(8, int(round(rh * k)))
    ref_w = ref if k == 1.0 else cv2.resize(ref, (ww, wh), interpolation=cv2.INTER_AREA)
    sus_p = sus if p >= 0.999 else cv2.resize(sus, None, fx=p, fy=p, interpolation=cv2.INTER_AREA)
    Hp = H @ np.diag([1 / p, 1 / p, 1.0]) if p < 0.999 else H
    Hw = np.diag([k, k, 1.0]) @ Hp
    sus_w = cv2.warpPerspective(sus_p, Hw, (ww, wh), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.ones(sus_p.shape[:2], np.uint8), Hw, (ww, wh), flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
    return ref_w, sus_w, mask, k


def _robust_linear_fit(x, y, iters=8):
    """y ~ a*x + b with Tukey bisquare IRLS (robust to localised edits)."""
    A = np.stack([x, np.ones_like(x)], 1)
    w = np.ones_like(x)
    coef = np.array([1.0, 0.0])
    for _ in range(iters):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(A * sw[:, None], y * sw, rcond=None)
        r = y - A @ coef
        s = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
        u = r / (4.685 * s)
        w = np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0.0)
        if w.sum() < 10:
            break
    return float(coef[0]), float(coef[1]), float(np.sqrt(np.average(r ** 2, weights=w + 1e-9)))


def _unsaturated(mask, ref_w, sus_w, pad: int = 7):
    """Drop pixels that are clipped (near 0/255) in either image: a global tone change clips them,
    so their values say nothing about the true mapping and would look like local edits."""
    gs, gr = _gray(sus_w), _gray(ref_w)
    # clipping that a global brightness/contrast change can explain: the suspicious pixel is at the rail AND the
    # reference was already near that rail. A white overlay on a mid-tone area is NOT dropped (it is a real edit).
    bad = ((gs >= 250) & (gr >= 190)) | ((gs <= 4) & (gr <= 65)) | (gr >= 250) | (gr <= 4)
    bad = cv2.dilate(bad.astype(np.uint8), np.ones((pad, pad), np.uint8))
    return (mask > 0).astype(np.uint8) * (1 - bad)


def fit_tone(ref_w, sus_w, mask):
    """Global tone model on lightly blurred pixels: sus ~ a*ref + b (luminance) + per-channel gains."""
    mask = _unsaturated(mask, ref_w, sus_w)
    m = mask > 0
    if m.sum() < 500:
        return None
    rg, sg = cv2.GaussianBlur(_gray(ref_w), (0, 0), 3), cv2.GaussianBlur(_gray(sus_w), (0, 0), 3)
    m_e = cv2.erode(mask, np.ones((15, 15), np.uint8)) > 0
    if m_e.sum() < 500:
        m_e = m
    idx = np.flatnonzero(m_e.ravel())
    idx = idx[:: max(1, len(idx) // 20000)]
    a, b, rmse = _robust_linear_fit(rg.ravel()[idx], sg.ravel()[idx])
    chan = []
    for c in range(3):
        rc = cv2.GaussianBlur(ref_w[..., c].astype(np.float32), (0, 0), 3).ravel()[idx]
        sc = cv2.GaussianBlur(sus_w[..., c].astype(np.float32), (0, 0), 3).ravel()[idx]
        chan.append(_robust_linear_fit(rc, sc)[0])
    mean_shift = float(sg[m_e].mean() - rg[m_e].mean())
    mid_shift = a * 128 + b - 128
    return {"gain": a, "offset": b, "residual_rmse": rmse, "mean_shift": mean_shift,
            "mid_gray_shift": float(mid_shift), "channel_gains": [float(c) for c in chan]}


def _apply_tone(img_f, tone, invert=False):
    a, b = tone["gain"], tone["offset"]
    return (img_f - b) / a if invert else a * img_f + b


def estimate_blur(ref_w, sus_w, mask, tone):
    """Find the Gaussian blur (isotropic and per-axis) that best maps the reference onto the suspicious image."""
    m = cv2.erode(_unsaturated(mask, ref_w, sus_w), np.ones((21, 21), np.uint8)) > 0
    if m.sum() < 2000:
        return None
    rg = _tone_gray(ref_w, tone)
    sg = _gray(sus_w)

    def err(sx, sy):
        r = rg if (sx == 0 and sy == 0) else cv2.GaussianBlur(rg, (0, 0), sigmaX=max(sx, 1e-3), sigmaY=max(sy, 1e-3))
        return float(np.mean(np.abs(r - sg)[m]))

    grid = [0, 0.4, 0.7, 1.0, 1.4, 1.8, 2.4, 3.2, 4.5, 6.0]
    e = [err(s, s) for s in grid]
    i = int(np.argmin(e))
    sigma = grid[i]
    if 0 < i < len(grid) - 1:                      # parabolic refinement
        x0, x1, x2 = grid[i - 1], grid[i], grid[i + 1]
        y0, y1, y2 = e[i - 1], e[i], e[i + 1]
        den = (y0 - 2 * y1 + y2)
        if abs(den) > 1e-9:
            sigma = float(np.clip(x1 + 0.5 * ((x1 - x0) * (y0 - y2) / den) * 0 + 0.5 * (x2 - x0) * (y0 - y2) / (2 * den) * 1.0, x0, x2))
    improvement = 1 - min(e) / max(e[0], 1e-6)
    out = {"sigma": float(sigma), "improvement": float(improvement), "err_no_blur": e[0], "err_best": min(e),
           "directional": False, "sigma_x": float(sigma), "sigma_y": float(sigma)}
    if sigma >= 0.7:
        best = (min(e), sigma, sigma)
        for sx in (0.01, 0.5, 1, 1.5, 2, 3, 4.5, 6):
            for sy in (0.01, 0.5, 1, 1.5, 2, 3, 4.5, 6):
                v = err(sx, sy)
                if v < best[0]:
                    best = (v, sx, sy)
        hi, lo = max(best[1], best[2]), max(min(best[1], best[2]), 0.3)
        if hi / lo >= 2.0 and best[0] < 0.95 * min(e):
            out.update(directional=True, sigma_x=float(best[1]), sigma_y=float(best[2]))
    return out


def _tone_gray(ref_w, tone):
    g = _gray(ref_w)
    return _apply_tone(g, tone) if tone else g


def noise_sigma(gray, mask):
    """Robust noise estimate (Immerkaer Laplacian kernel, median-based so edges/texture barely matter)."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = np.abs(cv2.filter2D(gray, -1, k))
    m = cv2.erode(mask, np.ones((5, 5), np.uint8)) > 0
    if m.sum() < 500:
        return None
    return float(np.median(r[m]) / (0.6745 * 6.0))


def blockiness(gray):
    """JPEG 8x8 grid strength: boundary/non-boundary gradient ratio at the best grid phase (1.0 = none)."""
    g = gray.astype(np.float32)
    h, w = g.shape
    if h < 64 or w < 64:
        return 1.0, (0, 0)
    dx = np.abs(np.diff(g, axis=1)).mean(axis=0)
    dy = np.abs(np.diff(g, axis=0)).mean(axis=1)

    def ratio(d):
        ph = np.array([d[i::8].mean() for i in range(8)])
        j = int(np.argmax(ph))
        others = np.delete(ph, j).mean()
        return float(ph[j] / max(others, 1e-6)), j
    rx, jx = ratio(dx)
    ry, jy = ratio(dy)
    return (rx + ry) / 2, (jx, jy)


def periodic_peak(gray):
    """Strength of the strongest isolated periodic high-frequency component (moire / screen-grid indicator)."""
    g = gray.astype(np.float32)
    if min(g.shape) < 128:
        return 0.0
    c = g[: g.shape[0] // 2 * 2, : g.shape[1] // 2 * 2]
    c = cv2.resize(c, (512, 512), interpolation=cv2.INTER_AREA) if max(c.shape) > 512 else c
    hp = c - cv2.GaussianBlur(c, (0, 0), 2)
    win = np.outer(np.hanning(hp.shape[0]), np.hanning(hp.shape[1]))
    F = np.abs(np.fft.fftshift(np.fft.fft2(hp * win)))
    cy, cx = np.array(F.shape) // 2
    yy, xx = np.ogrid[: F.shape[0], : F.shape[1]]
    rad = np.hypot(yy - cy, xx - cx)
    band = (rad > 12) & (rad < min(cy, cx) * 0.9)
    vals = F[band]
    return float(vals.max() / (np.median(vals) + 1e-6))


# ---------------------------------------------------------------------------------------------
# localised differences (text / object insertion or removal)
# ---------------------------------------------------------------------------------------------
def local_differences(ref_w, sus_w, mask, tone, blur_sigma):
    """Compare the suspicious image with the tone/blur-matched reference and return alteration regions."""
    m = mask > 0
    rg = _tone_gray(ref_w, tone)
    if blur_sigma and blur_sigma >= 0.5:
        rg = cv2.GaussianBlur(rg, (0, 0), blur_sigma)
    sg = _gray(sus_w)
    s = 1.2                                      # compare at a slightly softened scale: kills JPEG/noise speckle
    diff = np.abs(cv2.GaussianBlur(rg, (0, 0), s) - cv2.GaussianBlur(sg, (0, 0), s))
    valid = cv2.erode(_unsaturated(mask, ref_w, sus_w, 9), np.ones((21, 21), np.uint8)) > 0
    if valid.sum() < 1000:
        return None
    floor = float(np.median(diff[valid]))
    p95 = float(np.percentile(diff[valid], 95))
    thr = max(18.0, 3.0 * p95, floor * 6)
    binary = ((diff > thr) & valid).astype(np.uint8)
    ksz = max(9, int(0.03 * max(binary.shape)) | 1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz)))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    # group fragments (letters of one word, pieces of one object) using a heavily closed copy of the mask,
    # but measure each group on the un-closed pixels
    big = max(15, int(0.06 * max(binary.shape)) | 1)
    grouped = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (big, big)))
    n, glab, _, _ = cv2.connectedComponentsWithStats(grouped, 8)
    lab = glab * binary
    stats = np.zeros((n, 5), np.int32)
    for i in range(1, n):
        ys, xs = np.nonzero(lab == i)
        if len(xs):
            stats[i] = [xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1, len(xs)]
    area_img = float(valid.sum())
    regions = []
    edges_s = cv2.Canny(np.clip(sg, 0, 255).astype(np.uint8), 80, 160)
    edges_r = cv2.Canny(np.clip(rg, 0, 255).astype(np.uint8), 80, 160)
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a / area_img < 0.0015 or min(w, h) < max(10, 0.015 * max(binary.shape)):
            continue                      # tiny, or a thin sliver (warp-edge / resampling artefact)
        comp = lab == i
        box = (slice(y, y + h), slice(x, x + w))
        e_s = float(edges_s[box][comp[box]].mean() / 255.0)
        e_r = float(edges_r[box][comp[box]].mean() / 255.0)
        sd_s, sd_r = float(sg[box][comp[box]].std()), float(rg[box][comp[box]].std())
        fill = a / float(w * h)
        # text-like: wide box of thin high-contrast strokes (edge dense, sparse fill)
        text_like = (e_s > 0.06 and fill < 0.8 and w >= 1.2 * h and h < 0.25 * binary.shape[0] and sd_s > 25)
        if text_like:
            kind = "text-like insertion (overlay of strokes)"
        elif sd_s < 0.7 * sd_r - 2 or e_s < 0.6 * e_r - 0.01:
            kind = ("region replaced by smoother/flatter content (inserted opaque object, or object removal / inpainting; "
                    "direction cannot be determined from pixels alone)")
        elif e_s > e_r * 1.3 + 0.02 or sd_s > sd_r * 1.4 + 5:
            kind = "new structure added over the reference (object / overlay insertion)"
        else:
            kind = "unclassified local difference"
        regions.append({"bbox": [int(x), int(y), int(w), int(h)], "area_fraction": float(a / area_img),
                        "mean_diff": float(diff[comp].mean()), "kind": kind,
                        "edge_density_suspicious": e_s, "edge_density_reference": e_r})
    regions.sort(key=lambda r: -r["area_fraction"])
    return {"diff": diff, "threshold": thr, "floor": floor, "binary": binary, "regions": regions[:8],
            "changed_fraction": float(binary[valid].mean())}


# ---------------------------------------------------------------------------------------------
# file-level information
# ---------------------------------------------------------------------------------------------
def file_info(file_bytes):
    info = {"format": None, "exif": {}, "jpeg_quality": None, "camera": None}
    if file_bytes is None:
        return info
    try:
        from leakproof.modules.image_forensics import _estimate_jpeg_quality, _readable_exif
        pil = Image.open(io.BytesIO(file_bytes))
        pil.load()
        info["format"] = pil.format
        info["exif"] = _readable_exif(pil)
        if pil.format == "JPEG":
            info["jpeg_quality"] = _estimate_jpeg_quality(pil)
        mk, md = info["exif"].get("Make"), info["exif"].get("Model")
        if mk or md:
            info["camera"] = f"{mk or ''} {md or ''}".strip()
    except Exception:
        pass
    return info


def _finding(ftype, status, confidence, summary, **measurements):
    return {"type": ftype, "status": status, "confidence": confidence, "summary": summary,
            "measurements": {k: v for k, v in measurements.items()}}


# ---------------------------------------------------------------------------------------------
# main entry point
# ---------------------------------------------------------------------------------------------
def analyze_modifications(suspicious, reference, original=None, file_bytes=None) -> dict:
    """Analyse `suspicious` against `reference` (issued copy or original; same pixel grid).

    `original` (optional) is only used to report PSNR/SSIM against the true original as well.
    Returns dict(aligned, findings, visuals-ready arrays, measurements, notes).
    """
    sus, ref = load_bgr(suspicious), load_bgr(reference)
    info = file_info(file_bytes)
    al = alignment.align(sus, ref)
    result = {"alignment": {k: al[k] for k in ("ok", "reason", "inliers", "inlier_ratio", "reproj_rmse", "geometry")},
              "file": info, "findings": [], "notes": [], "arrays": {}}
    result["alignment"]["geometry"] = al["geometry"]
    F = result["findings"]
    if not al["ok"]:
        result["notes"].append("Alignment failed: " + al["reason"] + ". Photometric and local analyses were skipped "
                               "because a reliable pixel-level comparison is impossible.")
        F.append(_finding("alignment", "inconclusive", "inconclusive",
                          "The suspicious image could not be registered to the reference.", reason=al["reason"]))
        _file_level_findings(F, info, sus, None, None)
        return result

    g = al["geometry"]
    rh, rw = ref.shape[:2]
    sh, sw = sus.shape[:2]
    scale = g["scale"]

    # ---- geometry (confirmed: measured from the homography, small reprojection error) ----
    rmse = al["reproj_rmse"] or 0.0
    geo_conf = "confirmed" if (al["inliers"] >= 30 and rmse < 1.5) else "estimated"
    vis = g["visible_fraction"]
    # a pure rotation on the same canvas also loses the corners: do not call that cropping
    expected_vis = None
    if abs(g["rotation_deg"]) >= 0.4 and abs(scale - 1) < 0.03:
        th = np.deg2rad(g["rotation_deg"])
        c, sn = np.cos(th), np.sin(th)
        cx, cy = rw / 2, rh / 2
        rect = np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]])
        rot = np.float32([[cx + (x - cx) * c - (y - cy) * sn, cy + (x - cx) * sn + (y - cy) * c] for x, y in rect])
        try:
            expected_vis = float(cv2.intersectConvexConvex(rot, rect)[0] / (rw * rh))
        except cv2.error:
            expected_vis = None
    if vis < 0.97 and expected_vis is not None and vis >= expected_vis - 0.03:
        F.append(_finding("cropping", "not_detected", geo_conf,
                          f"Visible area ({vis * 100:.0f}%) is explained by the rotation alone (corner loss), no extra crop.",
                          visible_fraction=vis, expected_for_rotation=expected_vis))
    elif vis < 0.97:
        x0, y0, x1, y1 = g["visible_bbox"]
        F.append(_finding("cropping", "detected", geo_conf,
                          f"Only {vis * 100:.0f}% of the original frame is visible; region "
                          f"x={x0:.0f}-{x1:.0f}, y={y0:.0f}-{y1:.0f} of the original is retained.",
                          visible_fraction=vis, visible_bbox=g["visible_bbox"], inliers=al["inliers"]))
    else:
        F.append(_finding("cropping", "not_detected", geo_conf, "Full original frame is visible.",
                          visible_fraction=vis))
    if abs(g["rotation_deg"]) >= 0.4:
        F.append(_finding("rotation", "detected", geo_conf,
                          f"Rotated by about {g['rotation_deg']:+.2f} degrees (positive = counter-clockwise).",
                          rotation_deg=g["rotation_deg"], reprojection_rmse_px=rmse))
    else:
        F.append(_finding("rotation", "not_detected", geo_conf, "No significant rotation.", rotation_deg=g["rotation_deg"]))
    if abs(scale - 1) >= 0.03:
        F.append(_finding("resizing", "detected", geo_conf,
                          f"Scaled to {scale * 100:.1f}% of the original resolution "
                          f"({sw}x{sh} px vs original {rw}x{rh}).", scale=scale, suspicious_size=[sw, sh],
                          reference_size=[rw, rh]))
    else:
        F.append(_finding("resizing", "not_detected", geo_conf, "Resolution matches the original.", scale=scale))
    ar_ref, ar_sus = rw / rh, sw / sh
    if g["perspective"] >= 0.02 or g["anisotropy"] >= 1.03:
        F.append(_finding("perspective", "detected", geo_conf,
                          f"Perspective / non-uniform distortion (perspective term {g['perspective']:.3f}, "
                          f"axis ratio {g['anisotropy']:.3f}); typical of photographing a screen or a non-uniform resize.",
                          perspective=g["perspective"], anisotropy=g["anisotropy"]))
    else:
        F.append(_finding("perspective", "not_detected", geo_conf, "No perspective distortion.",
                          perspective=g["perspective"]))
    if g["mirrored"]:
        F.append(_finding("mirroring", "detected", geo_conf, "Image appears mirrored.", mirrored=True))

    # ---- working frames and tone ----
    ref_w, sus_w, mask, k = working_frames(sus, ref, al["H"], scale)
    tone = fit_tone(ref_w, sus_w, mask)
    blur = estimate_blur(ref_w, sus_w, mask, tone) if tone else None
    if tone:
        a, mid = tone["gain"], tone["mid_gray_shift"]
        shift = tone["mean_shift"]
        if abs(a - 1) >= 0.06:
            F.append(_finding("contrast", "detected", "estimated",
                              f"Global contrast factor ~{a:.2f} ({'increased' if a > 1 else 'reduced'}).",
                              gain=a, offset=tone["offset"], fit_rmse=tone["residual_rmse"]))
        else:
            F.append(_finding("contrast", "not_detected", "estimated", "No global contrast change.", gain=a))
        # brightness is the mean-luminance shift not explained by... report the mean shift itself
        if abs(shift) >= 5:
            F.append(_finding("brightness", "detected", "estimated",
                              f"Mean luminance shifted by {shift:+.1f} grey levels ({'brighter' if shift > 0 else 'darker'}). "
                              "(A contrast change also moves the mean; see the contrast finding.)",
                              mean_shift=shift, mid_gray_shift=mid))
        else:
            F.append(_finding("brightness", "not_detected", "estimated", "No global brightness shift.", mean_shift=shift))
        cg = np.array(tone["channel_gains"])
        if cg.max() - cg.min() >= 0.10:
            F.append(_finding("colour_shift", "suspected", "suspected",
                              f"Colour channels were scaled unequally (B/G/R gains {cg[0]:.2f}/{cg[1]:.2f}/{cg[2]:.2f}); "
                              "consistent with a colour cast, filter, white-balance change or camera capture.",
                              channel_gains=cg.tolist()))
    if blur:
        s, imp = blur["sigma"], blur["improvement"]
        if s >= 0.8 and imp >= 0.15:
            kind = "directional (motion-like) blur" if blur["directional"] else "Gaussian-like blur"
            extra = (f" (sigma_x ~{blur['sigma_x']:.1f}, sigma_y ~{blur['sigma_y']:.1f})" if blur["directional"] else "")
            note = ("" if k == 1.0 else f" Measured at {k * 100:.0f}% working resolution.")
            F.append(_finding("blur", "detected", "estimated",
                              f"{kind} equivalent to sigma ~{s:.1f} px{extra}; matching the blurred reference reduces the "
                              f"residual error by {imp * 100:.0f}%." + note, sigma=s, improvement=imp,
                              directional=blur["directional"], sigma_x=blur["sigma_x"], sigma_y=blur["sigma_y"],
                              working_scale=k))
        else:
            F.append(_finding("blur", "not_detected", "estimated", "No measurable blur beyond resolution changes.",
                              sigma=s, improvement=imp))
    # noise
    nr = noise_sigma(_gray(ref_w), mask)
    ns = noise_sigma(_gray(sus_w), mask)
    if nr is not None and ns is not None:
        added = float(np.sqrt(max(0.0, ns ** 2 - nr ** 2)))
        if added >= 2.0 and ns > nr * 1.3:
            F.append(_finding("noise", "detected", "estimated",
                              f"Additional noise of about sigma {added:.1f} grey levels (reference {nr:.1f}, suspicious {ns:.1f}).",
                              added_sigma=added, ref_sigma=nr, sus_sigma=ns))
        else:
            F.append(_finding("noise", "not_detected", "estimated", "No significant additional noise.",
                              added_sigma=added, ref_sigma=nr, sus_sigma=ns))

    # compression / screenshot / camera / file level
    sus_gray_native = _gray(sus)
    # JPEG block-grid test: only meaningful when the pixel grid survived (no rescale / rotation). The baseline is the
    # SAME region of the reference, because some originals have a natural 8x8 structure (e.g. earlier JPEG origin).
    blk = None
    if abs(scale - 1) < 0.03 and abs(g["rotation_deg"]) < 0.4 and g["perspective"] < 0.02:
        x0, y0, x1, y1 = [int(round(v)) for v in g["visible_bbox"]]
        reg = _gray(ref)[max(0, y0):y1, max(0, x0):x1]
        bref = blockiness(reg)[0] if min(reg.shape) >= 64 else 1.0
        blk = (blockiness(sus_gray_native)[0], bref)
    _file_level_findings(F, info, sus, blk, g)

    # ---- localised differences ----
    loc = local_differences(ref_w, sus_w, mask, tone, blur["sigma"] if blur and blur["sigma"] >= 0.7 else 0)
    if loc:
        regs = loc["regions"]
        if regs:
            for r in regs:
                F.append(_finding("local_alteration", "suspected", "suspected",
                                  f"{r['kind']} at x={r['bbox'][0]}, y={r['bbox'][1]}, {r['bbox'][2]}x{r['bbox'][3]} px "
                                  f"(working frame), covering {r['area_fraction'] * 100:.1f}% of the overlap. "
                                  "Possible alteration, not confirmed.", **r))
        else:
            F.append(_finding("local_alteration", "not_detected", "estimated",
                              "No localised region differs from the tone/blur-matched reference beyond the noise floor "
                              "(small or subtle edits could still be missed).",
                              changed_fraction=loc["changed_fraction"], threshold=loc["threshold"]))

    # ---- screenshot / physical capture heuristics ----
    _capture_findings(F, info, sus, ref, g, al, tone, blur, ns, nr, sus_gray_native)

    # ---- full-resolution aligned images + metrics ----
    warped, wmask = al["warped"], al["mask"]
    metrics = {"visible_fraction": vis}
    def met(a, b, mk):
        return {"psnr": psnr(a, b, mk), "ssim": ssim(a, b, mk)}
    metrics["aligned_vs_reference"] = met(warped, ref, wmask)
    if original is not None:
        orig = load_bgr(original)
        if orig.shape == ref.shape:
            metrics["aligned_vs_original"] = met(warped, orig, wmask)
            metrics["reference_vs_original"] = met(ref, orig, None)
    if tone and (abs(tone["gain"] - 1) > 0.03 or abs(tone["offset"]) > 3):
        corr = np.clip(_apply_tone(warped.astype(np.float32), tone, invert=True), 0, 255).astype(np.uint8)
        metrics["aligned_tone_corrected_vs_reference"] = met(corr, ref, wmask)
    else:
        corr = warped
    result.update(metrics=metrics, tone=tone, blur=blur)
    result["arrays"] = {"warped": warped, "mask": wmask, "tone_corrected": corr,
                        "local": loc, "work_scale": k}
    result["notes"] += [
        "The order in which modifications were applied cannot be determined from the final image.",
        "Absence of a finding means 'not detected above the measurement floor', not 'not modified'.",
        "Findings marked 'estimated' are fitted parameters; 'suspected' findings are heuristic indicators.",
    ]
    return result


def _file_level_findings(F, info, sus, blk, g):
    """JPEG / metadata findings that do not need alignment. blk = (suspicious blockiness, same-region reference blockiness)."""
    if info["format"] == "JPEG":
        q = info["jpeg_quality"]
        F.append(_finding("jpeg_compression", "detected", "confirmed",
                          "File is JPEG-encoded" + (f" (quantisation tables imply quality ~{q})." if q else "."),
                          jpeg_quality=q))
    elif blk is not None:
        bsus, bref = blk
        if bsus >= 1.08 and bsus - bref >= 0.07:
            F.append(_finding("jpeg_compression", "suspected", "estimated",
                              f"8x8 block-grid artefacts in a lossless file (grid strength {bsus:.2f} vs {bref:.2f} in the same "
                              "region of the reference): the pixels were probably JPEG-compressed earlier and re-saved.",
                              blockiness=bsus, reference_blockiness=bref))
        else:
            F.append(_finding("jpeg_compression", "not_detected", "estimated",
                              "No JPEG block-grid signature above the reference baseline (light compression, e.g. quality >= 90, "
                              "is often undetectable).", blockiness=bsus, reference_blockiness=bref))
    else:
        F.append(_finding("jpeg_compression", "not_detected", "estimated",
                          "Block-grid test not applicable: rescaling/rotation destroys the 8x8 grid, so earlier JPEG "
                          "compression cannot be assessed."))
    if info["exif"]:
        F.append(_finding("metadata", "info", "confirmed", f"{len(info['exif'])} EXIF fields present."
                          + (f" Camera: {info['camera']}." if info["camera"] else ""), camera=info["camera"]))
    else:
        F.append(_finding("metadata", "info", "confirmed",
                          "No EXIF metadata (typical after screenshots, messaging apps or metadata stripping)."))


def _capture_findings(F, info, sus, ref, g, al, tone, blur, ns, nr, sus_gray):
    sh, sw = sus.shape[:2]
    quad = np.array(g["footprint_quad"], np.float32)
    foot_area = float(cv2.contourArea(quad.reshape(-1, 1, 2)))
    outside = float(np.clip(1.0 - foot_area / float(sw * sh), 0, 1)) if g["visible_fraction"] > 0.9 else None
    uniform = abs(g["rotation_deg"]) < 0.4 and g["perspective"] < 0.02 and g["anisotropy"] < 1.03
    screen_dims = (sw, sh) in COMMON_SCREENS or (sh, sw) in COMMON_SCREENS
    no_exif = not info["exif"]
    # screenshot: clean geometry, no camera, PNG/lossless, offset crop / UI chrome / screen resolution
    ind = []
    if uniform: ind.append("no rotation or perspective")
    if no_exif and not info["camera"]: ind.append("no camera EXIF")
    if info["format"] in ("PNG", "BMP", None): ind.append("lossless container")
    if screen_dims: ind.append("screen-sized dimensions")
    if outside is not None and outside > 0.03: ind.append(f"{outside * 100:.0f}% of the image lies outside the original (UI chrome / borders)")
    if 0.97 > g["visible_fraction"] >= 0.8 and uniform: ind.append("slight uniform crop")
    if abs(g["scale"] - 1) >= 0.03 and uniform: ind.append("uniform rescale")
    screen_specific = screen_dims or (outside or 0) > 0.03 or 0.97 > g["visible_fraction"] >= 0.8
    strong = uniform and no_exif and screen_specific      # a plain resize alone is NOT enough
    if strong and len(ind) >= 4:
        F.append(_finding("screenshot", "suspected", "suspected",
                          "Consistent with a screenshot or screen capture: " + "; ".join(ind) +
                          ". These are circumstantial and also fit an ordinary resize/crop and re-save.",
                          indicators=ind, outside_fraction=outside))
    else:
        F.append(_finding("screenshot", "not_detected", "suspected", "Insufficient screenshot indicators.", indicators=ind))

    # physical camera capture
    cap = []
    if g["perspective"] >= 0.02 or g["anisotropy"] >= 1.03: cap.append("perspective distortion")
    if info["camera"]: cap.append(f"camera EXIF ({info['camera']})")
    if outside is not None and outside > 0.08: cap.append(f"{outside * 100:.0f}% non-original surround (bezel/background)")
    if tone and (max(tone["channel_gains"]) - min(tone["channel_gains"])) >= 0.08: cap.append("colour cast")
    if ns is not None and nr is not None and ns > nr * 1.5 and ns - nr >= 1.5: cap.append("sensor-like noise increase")
    if blur and blur["sigma"] >= 1.0 and blur["improvement"] >= 0.12: cap.append("softness / defocus")
    pk = periodic_peak(sus_gray)
    pr = periodic_peak(_gray(ref))
    if pk > 3.0 * max(pr, 1.0) and pk > 40: cap.append(f"periodic pattern (possible moire; peak ratio {pk:.0f} vs {pr:.0f})")
    if len(cap) >= 3:
        F.append(_finding("physical_capture", "suspected", "suspected",
                          "Possible photograph of a displayed image: " + "; ".join(cap) +
                          ". Heuristic only; not validated on real camera photographs.", indicators=cap))
    else:
        F.append(_finding("physical_capture", "not_detected", "suspected",
                          "Fewer than three physical-capture indicators.", indicators=cap))
