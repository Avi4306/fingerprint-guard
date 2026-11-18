"""Evidence images: aligned view, reference-based reconstruction, heatmaps, highlighted regions
and the mandatory labelled 2x2 four-image comparison.

IMPORTANT: the "reconstruction" is a reference-based aligned view. Areas that the suspicious image does
not contain (cropped away) are FILLED FROM THE REGISTERED ORIGINAL; they are not recovered from the
suspicious image, and destroyed detail (blur, compression, noise) is not restored.
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from leakproof.modules.image_matching import load_bgr
from leakproof.modules.metrics import ssim_map
from leakproof.modules.watermark import embedding_change_visuals

CROPPED_TINT = (255, 140, 40)    # BGR light blue: area filled from the original
EDIT_COLOR = (0, 0, 255)         # red boxes: suspected local alteration
SOFT_COLOR = (0, 165, 255)       # orange: softened / blurred blocks


def _font(size):
    try:
        import matplotlib
        return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), size)
    except Exception:
        return ImageFont.load_default()


def sharpness_ratio_map(ref_gray, sus_gray, mask, block=32):
    """Per-pixel map of (suspicious gradient energy / reference gradient energy) in blocks; NaN where the
    reference has no texture or the area is outside the overlap."""
    def energy(g):
        gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
        return cv2.boxFilter(np.hypot(gx, gy), -1, (block, block))
    er, es = energy(ref_gray), energy(sus_gray)
    ratio = es / (er + 1e-3)
    ratio[(er < 8.0) | (cv2.erode(mask, np.ones((block, block), np.uint8)) == 0)] = np.nan
    return ratio


def heatmap(values, mask, vmax, base=None):
    """JET heat-map of `values` (0..vmax); pixels outside `mask` are shown as dark grey."""
    v = np.clip(values / max(vmax, 1e-6), 0, 1)
    img = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_JET)
    if base is not None:
        img = cv2.addWeighted(base, 0.35, img, 0.65, 0)
    img[mask == 0] = (70, 70, 70)
    return img


def _to_ref_frame_regions(local, k):
    out = []
    if not local:
        return out
    for r in local["regions"]:
        x, y, w, h = r["bbox"]
        out.append({"bbox": [int(x / k), int(y / k), int(w / k), int(h / k)], "kind": r["kind"]})
    return out


def _outline_text(img, text, org, scale, color, thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def build_visuals(analysis: dict, original, suspicious, issued=None, out_dir=None, prefix="inv") -> dict:
    """Create all evidence images. Returns {name: path} (and 'reconstruction_ok': bool).

    original / suspicious / issued: path or BGR array. `issued` None => recipient not determined.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    orig, sus = load_bgr(original), load_bgr(suspicious)
    arr = analysis.get("arrays") or {}
    paths = {}

    def save(name, img):
        p = out_dir / f"{prefix}_{name}.png"
        cv2.imwrite(str(p), img)
        paths[name] = str(p)

    save("original", orig)
    save("suspicious", sus)
    if issued is not None:
        iss = load_bgr(issued)
        save("issued", iss)
        if iss.shape == orig.shape:      # the invisible watermark itself, amplified so it can be seen
            res = np.clip(np.abs(iss.astype(np.int16) - orig.astype(np.int16)) * 25, 0, 255).astype(np.uint8)
            save("watermark_residual", res)
            for name, image in embedding_change_visuals(orig, iss).items():
                save(name, image)

    ok = analysis["alignment"]["ok"] and "warped" in arr
    paths["reconstruction_ok"] = bool(ok)
    if not ok:
        return paths

    warped, mask, corr = arr["warped"], arr["mask"], arr["tone_corrected"]
    k = arr["work_scale"]
    rh, rw = orig.shape[:2]
    ref = load_bgr(issued) if issued is not None else orig

    # --- aligned view: suspicious warped onto the original's grid (what we actually have) ---
    aligned = warped.copy()
    aligned[mask == 0] = (70, 70, 70)
    save("aligned", aligned)

    # --- reference-based reconstruction: tone-corrected aligned pixels + missing area FILLED FROM THE ORIGINAL ---
    mask = cv2.erode(mask, np.ones((9, 9), np.uint8))      # drop warp-edge pixels (interpolated / black fringe)
    m3 = (mask > 0)[..., None]
    recon = np.where(m3, corr, orig)
    save("reconstruction", recon)

    # --- heatmaps (suspicious vs reference, tone-corrected, softened to suppress JPEG/noise speckle) ---
    d = np.abs(cv2.GaussianBlur(_g(corr), (0, 0), 1.2) - cv2.GaussianBlur(_g(ref), (0, 0), 1.2))
    save("heatmap_diff", heatmap(d, mask, 60.0, base=None))
    sm = 1.0 - ssim_map(corr, ref)
    save("heatmap_ssim", heatmap(np.clip(sm, 0, 1), mask, 0.6))

    # --- annotated reconstruction: cropped area tint, softened blocks, suspected edits ---
    ann = recon.copy()
    tint = np.zeros_like(ann)
    tint[:] = CROPPED_TINT
    ann = np.where(m3, ann, cv2.addWeighted(ann, 0.55, tint, 0.45, 0))
    cnts, _ = cv2.findContours((mask == 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(ann, cnts, -1, CROPPED_TINT, max(2, rw // 300))
    t = max(2, rw // 250)
    for r in _to_ref_frame_regions(arr.get("local"), k):
        x, y, w, h = r["bbox"]
        cv2.rectangle(ann, (x, y), (x + w, y + h), EDIT_COLOR, t)
        _outline_text(ann, "suspected edit", (x, max(14, y - 6)), max(0.45, rw / 1600), EDIT_COLOR, 1)
    save("annotated", ann)

    # --- softness map: where the suspicious image has lost local detail relative to the reference ---
    sr = sharpness_ratio_map(_g(ref), _g(corr), mask)
    sv = np.where(np.isfinite(sr), np.clip(1.0 - sr, 0, 1), 0.0)          # 0 = as sharp as reference, 1 = no detail left
    smap = heatmap(sv, mask & np.isfinite(sr).astype(np.uint8), 1.0)
    smap[(mask > 0) & ~np.isfinite(sr)] = (110, 110, 110)                 # flat areas: no information
    save("softness_map", smap)

    # --- alignment overlay: where the suspicious image lands on the original ---
    g = analysis["alignment"]["geometry"]
    ov = orig.copy()
    quad = np.array(g["footprint_quad"], np.int32).reshape(-1, 1, 2)
    shade = ov.copy()
    cv2.fillPoly(shade, [quad], (0, 200, 0))
    ov = cv2.addWeighted(ov, 0.7, shade, 0.3, 0)
    cv2.polylines(ov, [quad], True, (0, 255, 0), max(2, rw // 200))
    _outline_text(ov, f"inliers {analysis['alignment']['inliers']}  rot {g['rotation_deg']:+.1f}deg  "
                      f"scale {g['scale']:.2f}  visible {g['visible_fraction'] * 100:.0f}%",
                  (8, 22), max(0.5, rw / 1400), (0, 255, 0), 1)
    save("alignment_overlay", ov)
    return paths


def _g(img):
    return cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# mandatory four-image comparison
# ---------------------------------------------------------------------------------------------
def _cell(img_bgr, w, h, bg=(245, 245, 245)):
    canvas = np.full((h, w, 3), bg, np.uint8)
    if img_bgr is None:
        return canvas
    ih, iw = img_bgr.shape[:2]
    s = min(w / iw, h / ih)
    r = cv2.resize(img_bgr, (max(1, int(iw * s)), max(1, int(ih * s))), interpolation=cv2.INTER_AREA)
    y0, x0 = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    canvas[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return canvas


def _placeholder(w, h, lines):
    img = Image.new("RGB", (w, h), (236, 236, 236))
    d = ImageDraw.Draw(img)
    f = _font(max(14, w // 28))
    y = h // 2 - 20 * len(lines)
    for ln in lines:
        tw = d.textlength(ln, font=f)
        d.text(((w - tw) / 2, y), ln, fill=(110, 40, 40), font=f)
        y += int(f.size * 1.5)
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def four_panel(paths: dict, labels: dict, out_path, cell_w=640, cell_h=460) -> str:
    """Render the 2x2 grid: original | recipient copy / reconstruction | suspicious. Every panel gets a title
    band; missing images become explicit placeholders (never silently omitted)."""
    def load(key):
        return cv2.imread(paths[key]) if key in paths and Path(paths[key]).exists() else None

    o, i, r, s = load("original"), load("issued"), load("annotated") if labels.get("annotate", True) else load("reconstruction"), load("suspicious")
    if r is None:
        r = load("reconstruction")
    if i is None:
        i = _placeholder(cell_w, cell_h, labels.get("issued_placeholder", ["RECIPIENT NOT DETERMINED", "recipient could not be", "reliably identified"]))
    if r is None:
        r = _placeholder(cell_w, cell_h, ["NO RECONSTRUCTION", "alignment to the original failed"])
    if o is None:
        o = _placeholder(cell_w, cell_h, ["NO MATCHING ORIGINAL", "image not recognised"])
    band = 78
    cells = []
    for img, title, sub in [(o, labels["t1"], labels["s1"]), (i, labels["t2"], labels["s2"]),
                            (r, labels["t3"], labels["s3"]), (s, labels["t4"], labels["s4"])]:
        body = _cell(img, cell_w, cell_h)
        head = Image.new("RGB", (cell_w, band), (30, 41, 59))
        d = ImageDraw.Draw(head)
        d.text((10, 6), title, fill=(255, 255, 255), font=_font(19))
        d.text((10, 36), sub, fill=(200, 215, 235), font=_font(13))
        d.text((10, 54), labels.get("extra", {}).get(title, ""), fill=(200, 215, 235), font=_font(13))
        cells.append(np.vstack([cv2.cvtColor(np.asarray(head), cv2.COLOR_RGB2BGR), body]))
    pad = 8
    row1 = np.hstack([cells[0], np.full((cells[0].shape[0], pad, 3), 255, np.uint8), cells[1]])
    row2 = np.hstack([cells[2], np.full((cells[2].shape[0], pad, 3), 255, np.uint8), cells[3]])
    grid = np.vstack([row1, np.full((pad, row1.shape[1], 3), 255, np.uint8), row2])
    cv2.imwrite(str(out_path), grid)
    return str(out_path)


def copy_comparison(original, copy_img, amplify: float = 25.0) -> dict:
    """Original vs recipient copy: PSNR, SSIM, the amplified invisible watermark and a difference heat-map."""
    from leakproof.modules.metrics import psnr, ssim
    o, c = load_bgr(original), load_bgr(copy_img)
    d = np.abs(o.astype(np.int16) - c.astype(np.int16))
    residual = np.clip(d * amplify, 0, 255).astype(np.uint8)
    heat = heatmap(d.mean(axis=2), np.ones(o.shape[:2], np.uint8), 12.0)
    return {"psnr": psnr(o, c), "ssim": ssim(o, c), "residual": residual, "heatmap": heat,
            "max_abs_diff": int(d.max()), "mean_abs_diff": float(d.mean())}
