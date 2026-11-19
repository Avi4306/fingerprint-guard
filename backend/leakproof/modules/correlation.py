"""Informed (non-blind) watermark detection against the KNOWN issued copies.

Blind extraction reads 64 bits out of a damaged image and then asks which recipient they match. Here we already hold every
issued copy, so we test the stronger hypothesis directly: "the suspicious image contains recipient k's exact watermark
pattern D_k = copy_k - original".

Model (luminance, after SIFT alignment into the original's frame):
    HP(W) ~ a * HP(G(O)) + sum_k c_k * HP(G(D_k))
G = the blur that best explains the suspicious image (estimated from the IMAGE CONTENT, which is much stronger than the
watermark), applied to BOTH the original and the candidate patterns, so blur / down-scaling / screen-photo softening only
weakens the match instead of destroying it.  HP removes slow tone changes (vignette, gamma, brightness).
c_k / a ("ratio") is the fraction of recipient k's watermark that is still present (1 = intact).  The coefficients of all
candidates are fitted JOINTLY so that recipients whose patterns overlap (they share ~half their bits) do not mask each other.

Significance: the null distribution is built from the SAME candidate patterns shifted by whole 8x8 blocks, which keeps the
carrier frequencies but scrambles which block carries which bit, i.e. "right kind of watermark, wrong recipient".  Local
edits (text, objects) are down-weighted by robust re-weighting.  Nothing here names anyone on its own: the pipeline still
requires a valid signed record.
"""
import cv2
import numpy as np

HP_SIGMA = 6.0                  # high-pass scale in working pixels (carriers have a 8-16 px period)
SIGMA_GRID = [0, 0.5, 1, 1.5, 2, 3, 4, 5.5, 7, 9, 12]
N_NULL = 24
MAX_SAMPLES = 220_000
MAX_CAND = 24
# decision thresholds (calibrated on the experiment suite; see run_experiments.py / CHANGELOG)
Z_ATTRIBUTE = 14.0
Z_GAP = 7.0
MIN_RATIO = 0.60          # a recipient is only named when most of THEIR pattern is present (unregistered marks reach ~0.45)
MIN_RATIO_GAP = 0.45      # ... and clearly ahead of every other recipient, in units of the fully-intact pattern
Z_PRESENT = 6.0


def _y(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)[..., 0].astype(np.float32)
    return img.astype(np.float32)


def _blur(x, s):
    return x if s <= 0 else cv2.GaussianBlur(x, (0, 0), s)


def _hp(x):
    return x - cv2.GaussianBlur(x, (0, 0), HP_SIGMA)


def _ls(X, y, w=None):
    if w is not None:
        sw = np.sqrt(w)[:, None]
        X, y = X * sw, y * sw[:, 0]
    G = X.T @ X + 1e-6 * np.eye(X.shape[1], dtype=np.float32) * max(1.0, float(np.trace(X.T @ X)) / X.shape[1])
    return np.linalg.solve(G, X.T @ y)


def correlate(warped_bgr, mask, original_bgr, copies: dict, seed: int = 7) -> dict:
    """warped_bgr/mask: suspicious image aligned into the original's frame (same size as original).
    copies: {recipient_id: copy_bgr (lossless issued copy)}. Returns ranked evidence (see module docstring)."""
    if not copies:
        return {"ok": False, "reason": "no candidates"}
    H0, W0 = original_bgr.shape[:2]
    if warped_bgr.shape[:2] != (H0, W0):
        return {"ok": False, "reason": "size mismatch"}
    s = 0.5 if max(H0, W0) > 900 else 1.0                      # carriers have a 16 px period, so 1/2 loses nothing
    rs = (lambda a, f=cv2.INTER_AREA: a if s == 1.0 else cv2.resize(a, None, fx=s, fy=s, interpolation=f))
    O = rs(_y(original_bgr))
    Wy = rs(_y(warped_bgr))
    h, w = O.shape
    m = rs(mask.astype(np.uint8), cv2.INTER_NEAREST) > 0
    D = {}
    for k, c in copies.items():
        c_bgr = c if c.shape[:2] == (H0, W0) else cv2.resize(c, (W0, H0), interpolation=cv2.INTER_AREA)
        D[k] = rs(_y(c_bgr) - _y(original_bgr))
    # drop exact clipping / unusable pixels
    sat = (Wy < 3) | (Wy > 252) | (O < 3) | (O > 252)
    rng = np.random.default_rng(seed)

    # 1) blur estimated from the content
    def samples_for(valid, n=MAX_SAMPLES):
        ys, xs = np.nonzero(valid)
        if len(ys) < 5000:
            return None
        if len(ys) > n:
            sel = rng.choice(len(ys), n, replace=False)
            ys, xs = ys[sel], xs[sel]
        return ys, xs

    best_s, best_e = 0, None
    y_full = _hp(Wy)
    for sg in SIGMA_GRID:
        er = int(max(9, 3 * sg + HP_SIGMA * 2))
        valid = cv2.erode((m & ~sat).astype(np.uint8), np.ones((er, er), np.uint8)) > 0
        smp = samples_for(valid, 60_000)
        if smp is None:
            continue
        ys, xs = smp
        x = _hp(_blur(O, sg))[ys, xs]
        yv = y_full[ys, xs]
        a = float(x @ yv / max(x @ x, 1e-6))
        e = float(np.mean((yv - a * x) ** 2))
        if best_e is None or e < best_e:
            best_s, best_e = sg, e
    if best_e is None:
        return {"ok": False, "reason": "too little overlapping area"}
    sg = best_s
    er = int(max(9, 3 * sg + HP_SIGMA * 2))
    valid = cv2.erode((m & ~sat).astype(np.uint8), np.ones((er, er), np.uint8)) > 0
    smp = samples_for(valid)
    if smp is None:
        return {"ok": False, "reason": "too little overlapping area"}
    ys, xs = smp

    # 2) regressors
    HO = _hp(_blur(O, sg))
    ids = list(D)
    HD = {k: _hp(_blur(D[k], sg)) for k in ids}

    def pick(img, dy=0, dx=0):
        return img[(ys + dy) % h, (xs + dx) % w]

    yv = y_full[ys, xs]
    if len(ids) > MAX_CAND:                                   # cheap pre-selection by single correlation
        sc = {k: abs(float(pick(HD[k]) @ yv)) / (np.linalg.norm(pick(HD[k])) + 1e-6) for k in ids}
        ids = sorted(ids, key=lambda k: -sc[k])[:MAX_CAND]
    X = np.stack([pick(HO)] + [pick(HD[k]) for k in ids], 1).astype(np.float32)

    # 3) robust weights: pixels in locally edited regions (text, objects) get low weight
    coef = _ls(X, yv)
    res_img = y_full - coef[0] * HO
    for j, k in enumerate(ids):
        res_img = res_img - coef[1 + j] * HD[k]
    energy = cv2.GaussianBlur(res_img ** 2, (0, 0), 8)
    e_s = energy[ys, xs]
    med = float(np.median(e_s)) + 1e-6
    wts = np.clip(1 - (e_s / (4.0 * med)) ** 2, 0, 1) ** 2 + 1e-3
    coef = _ls(X, yv, wts)
    a = float(coef[0])
    c = coef[1:]
    if a <= 1e-3:
        return {"ok": False, "reason": "no usable correspondence with the original (tone model failed)"}

    # 4) null: same candidates, shifted by whole 8x8 blocks (right carriers, wrong bits)
    null = []
    shifts = []
    max_dy = max(4, h // 8 - 2)
    max_dx = max(4, w // 8 - 2)
    total_possible = (max_dy - 1) * (max_dx - 1)
    target_shifts = min(N_NULL, max(1, total_possible))
    attempts = 0
    while len(shifts) < target_shifts and attempts < 200:
        attempts += 1
        dy = int(rng.integers(1, max_dy)) * 8
        dx = int(rng.integers(1, max_dx)) * 8
        if (dy, dx) not in shifts:
            shifts.append((dy, dx))
    for dy, dx in shifts:
        Xn = np.stack([X[:, 0]] + [pick(HD[k], dy, dx) for k in ids], 1)
        null.append(_ls(Xn, yv, wts)[1:])
    null = np.concatenate(null)
    mu, sd = float(np.mean(null)), float(np.std(null)) + 1e-9
    z = (c - mu) / sd
    order = np.argsort(-c)
    ranked = [{"recipient_id": ids[i], "coef": float(c[i]), "ratio": float(c[i] / a), "z": float(z[i])} for i in order]
    best = ranked[0]
    second = ranked[1] if len(ranked) > 1 else None
    z_gap = float((best["coef"] - second["coef"]) / (sd * np.sqrt(2))) if second else float(best["z"])
    ratio_gap = float((best["coef"] - second["coef"]) / a) if second else float(best["ratio"])
    return {"ok": True, "ratio_gap": ratio_gap, "blur_sigma_work": sg, "work_scale": s, "gain": a, "null_sigma": sd, "ranked": ranked,
            "best": best, "z_gap": z_gap, "samples": int(len(ys))}


def decide_corr(res: dict) -> dict:
    """Verdict suggestion from the correlation evidence (the pipeline fuses it with the blind result and the signature).
    Naming someone needs: high significance, a large share of THAT recipient's pattern present, and a clear lead."""
    if not res.get("ok"):
        return {"status": "NO_EVIDENCE", "recipient_id": None, "reason": res.get("reason", "")}
    b, rg = res["best"], res["ratio_gap"]
    info = {"z": b["z"], "z_gap": res["z_gap"], "ratio": b["ratio"], "ratio_gap": rg}
    if b["z"] >= Z_ATTRIBUTE and b["ratio"] >= MIN_RATIO:
        if res["z_gap"] >= Z_GAP and rg >= MIN_RATIO_GAP:
            return {"status": "ATTRIBUTED", "recipient_id": b["recipient_id"], **info}
        tied = [r["recipient_id"] for r in res["ranked"] if r["ratio"] >= MIN_RATIO and r["z"] >= Z_ATTRIBUTE
                and (b["coef"] - r["coef"]) / res["gain"] < MIN_RATIO_GAP]
        return {"status": "AMBIGUOUS", "recipient_id": None, "candidates": tied, **info}
    if b["z"] >= Z_PRESENT and b["ratio"] >= 0.15:     # significant AND a real share of some pattern (unmarked images: ratio ~ 0)
        return {"status": "WEAK", "recipient_id": None, **info}
    return {"status": "NOT_DETECTED", "recipient_id": None, **info}