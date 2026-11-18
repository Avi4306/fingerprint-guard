"""Image matching: pixel similarity, SIFT local features, ResNet18 embeddings.

Also provides SIFT+RANSAC geometric alignment of a suspicious image onto a registered
original, which lets the DCT watermark be read after crop / rotation / screenshot.

torch/torchvision are imported lazily: without them pixel + SIFT still work and
`resnet_available()` returns False.
"""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from leakproof.config import PATHS, RESNET_KNOWN_THRESHOLD, SIFT_KNOWN_INLIERS

_DEFAULT_THR = {"resnet": RESNET_KNOWN_THRESHOLD, "sift": SIFT_KNOWN_INLIERS, "pixel": 0.9}
RESNET_WEIGHTS = Path(os.getenv(
    "RESNET18_WEIGHTS_PATH",
    str(Path(__file__).resolve().parents[2] / "models" / "resnet18-f37072fd.pth"),
))


def thresholds(path=None) -> dict:
    """'Known image' decision thresholds. Calibrated values (tools/calibrate_thresholds.py) in
    registry/thresholds.json override the defaults, which are only placeholders."""
    out = {k: {"threshold": v, "calibrated": False} for k, v in _DEFAULT_THR.items()}
    f = Path(path or (PATHS.registry_dir / "thresholds.json"))
    try:
        for k, v in json.loads(f.read_text()).items():
            if k in out and "threshold" in v:
                out[k] = {**v, "calibrated": True}
    except Exception:
        pass
    return out
from leakproof.modules.watermark import as_bgr

SIFT_MAX_DIM = 800


def load_bgr(source) -> np.ndarray:
    if isinstance(source, (str, Path)):
        img = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"Cannot read image: {source}")
        return img
    return as_bgr(source)


# --------------------------------------------------------------------------
# 1. Pixel-level similarity
# --------------------------------------------------------------------------
def pixel_similarity(a, b, size: int = 64) -> float:
    """Zero-normalised cross-correlation of 64x64 grayscale thumbnails, in [-1, 1]."""
    def thumb(x):
        g = cv2.cvtColor(load_bgr(x), cv2.COLOR_BGR2GRAY)
        return cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float64).ravel()
    ta, tb = thumb(a), thumb(b)
    ta, tb = ta - ta.mean(), tb - tb.mean()
    denom = np.linalg.norm(ta) * np.linalg.norm(tb)
    return float(ta @ tb / denom) if denom > 0 else 0.0


# --------------------------------------------------------------------------
# 2. SIFT local features
# --------------------------------------------------------------------------
_sift_cache: dict = {}


def _sift_features(img_bgr, cache_key=None):
    if cache_key is not None and cache_key in _sift_cache:
        return _sift_cache[cache_key]
    h, w = img_bgr.shape[:2]
    scale = min(1.0, SIFT_MAX_DIM / max(h, w))
    small = cv2.resize(img_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else img_bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    kp, des = cv2.SIFT_create(nfeatures=2000).detectAndCompute(gray, None)
    out = (kp, des, scale)
    if cache_key is not None:
        _sift_cache[cache_key] = out
    return out


def match_homography_ex(feat_src, feat_dst, ratio: float = 0.75) -> dict:
    """SIFT ratio-test matching + RANSAC homography mapping src -> dst in FULL-resolution coordinates.

    Returns dict(H, inliers, good, inlier_ratio, reproj_rmse); H is None when it fails."""
    kp1, des1, s1 = feat_src
    kp2, des2, s2 = feat_dst
    out = {"H": None, "inliers": 0, "good": 0, "inlier_ratio": 0.0, "reproj_rmse": None}
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        return out
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des1, des2, k=2)
    good = [m for m, n in (p for p in pairs if len(p) == 2) if m.distance < ratio * n.distance]
    out["good"] = len(good)
    if len(good) < 4:
        return out
    src = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return out
    inl = inl.ravel().astype(bool)
    proj = cv2.perspectiveTransform(src, H).reshape(-1, 2)
    err = np.linalg.norm(proj - dst.reshape(-1, 2), axis=1)
    S1 = np.diag([s1, s1, 1.0])             # full-res -> SIFT-scale
    S2inv = np.diag([1 / s2, 1 / s2, 1.0])  # SIFT-scale -> full-res
    out.update(H=S2inv @ H @ S1, inliers=int(inl.sum()), inlier_ratio=float(inl.mean()),
               reproj_rmse=float(np.sqrt(np.mean(err[inl] ** 2)) / s2) if inl.any() else None)
    return out


def _match_homography(feat_src, feat_dst, ratio: float = 0.75):
    r = match_homography_ex(feat_src, feat_dst, ratio)
    return r["H"], r["inliers"], r["good"]


def sift_similarity(a, b, cache_key_b=None) -> dict:
    """Returns {'score': inliers / min(#keypoints), 'inliers': int}."""
    fa = _sift_features(load_bgr(a))
    fb = _sift_features(load_bgr(b), cache_key_b)
    _, inliers, _ = _match_homography(fa, fb)
    denom = max(1, min(len(fa[0]), len(fb[0])))
    return {"score": inliers / denom, "inliers": inliers}


def align_to_reference(suspicious, reference, min_inliers: int = 12):
    """Backwards-compatible wrapper: returns (warped_bgr, valid_mask, inliers) or None."""
    from leakproof.modules.alignment import align
    r = align(suspicious, reference, min_inliers=min_inliers)
    return (r["warped"], r["mask"], r["inliers"]) if r["ok"] else None


# --------------------------------------------------------------------------
# 3. ResNet18 embeddings
# --------------------------------------------------------------------------
def resnet_available() -> bool:
    try:
        import torch, torchvision  # noqa: F401
        return RESNET_WEIGHTS.is_file()
    except Exception:
        return False


class ResNetEmbedder:
    """ResNet18 (ImageNet weights) with the final fc layer removed -> 512-d L2-normalised vector."""

    def __init__(self, device: str = None):
        import torch
        from torchvision import models
        self.torch = torch
        if not RESNET_WEIGHTS.is_file():
            raise FileNotFoundError(f"Local ResNet-18 weights not found: {RESNET_WEIGHTS}")
        with RESNET_WEIGHTS.open("rb") as weights_file:
            digest = hashlib.file_digest(weights_file, "sha256").hexdigest()
        if digest != "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec":
            raise ValueError("Local ResNet-18 weights failed the expected SHA-256 check")
        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=None)
        state_dict = torch.load(RESNET_WEIGHTS, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict)
        model.fc = torch.nn.Identity()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.eval().to(self.device)
        self.preprocess = weights.transforms()

    def embed(self, image) -> np.ndarray:
        from PIL import Image
        rgb = cv2.cvtColor(load_bgr(image), cv2.COLOR_BGR2RGB)
        x = self.preprocess(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            v = self.model(x).squeeze(0).cpu().numpy().astype(np.float64)
        n = np.linalg.norm(v)
        return v / n if n > 0 else v


_embedder = None


def get_embedder() -> ResNetEmbedder:
    global _embedder
    if _embedder is None:
        _embedder = ResNetEmbedder()
    return _embedder


def _embedding_for(image_id, path, embeddings_dir, embedder) -> np.ndarray:
    """Load the stored embedding for an original, computing + caching it when missing."""
    f = Path(embeddings_dir) / f"{image_id}.npy" if embeddings_dir else None
    if f is not None and f.exists():
        return np.load(f)
    v = embedder.embed(path)
    if f is not None:
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, v)
    return v


def store_embedding(image_id, path, embeddings_dir=None) -> bool:
    """Compute and persist the ResNet embedding of a registered original. False if no torch."""
    if not resnet_available():
        return False
    _embedding_for(image_id, path, embeddings_dir or PATHS.embeddings, get_embedder())
    return True


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def find_matches(image, originals: dict, top_k: int = 3, method: str = "resnet",
                 embeddings_dir=None, embedder=None) -> list:
    """Rank registered originals by similarity to `image`.

    originals: {image_id: path_to_original}
    method:    'resnet' | 'sift' | 'pixel'
    Returns [{'image_id', 'score', 'method', 'known'(bool), ...}] best-first.
    """
    q = load_bgr(image)
    rows = []
    thr = thresholds()
    if method == "resnet":
        emb = embedder or get_embedder()
        qv = emb.embed(q)
        for iid, path in originals.items():
            v = _embedding_for(iid, path, embeddings_dir if embeddings_dir is not None else PATHS.embeddings, emb)
            s = float(qv @ v)
            rows.append({"image_id": iid, "score": s, "known": s >= thr["resnet"]["threshold"]})
    elif method == "sift":
        qf = _sift_features(q)
        for iid, path in originals.items():
            ref = load_bgr(path)
            rf = _sift_features(ref, cache_key=(str(path), Path(path).stat().st_mtime_ns))
            _, inl, _ = _match_homography(qf, rf)
            rows.append({"image_id": iid, "score": inl / max(1, min(len(qf[0]), len(rf[0]))),
                         "inliers": inl, "known": inl >= thr["sift"]["threshold"]})
    elif method == "pixel":
        for iid, path in originals.items():
            s = pixel_similarity(q, path)
            rows.append({"image_id": iid, "score": s, "known": s >= thr["pixel"]["threshold"]})
    else:
        raise ValueError(f"unknown method {method!r}")
    for r in rows:
        r["method"] = method
    rows.sort(key=lambda r: -r["score"])
    return rows[:top_k]


def compare_methods(image, originals: dict, top_k: int = 3, embeddings_dir=None) -> dict:
    """Run every available method. Returns {method: ranked_list}."""
    out = {"pixel": find_matches(image, originals, top_k, "pixel"),
           "sift": find_matches(image, originals, top_k, "sift")}
    if resnet_available():
        out["resnet"] = find_matches(image, originals, top_k, "resnet", embeddings_dir)
    return out
