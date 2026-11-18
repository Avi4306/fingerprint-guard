"""Reference-based registration: align a suspicious image to its registered original.

Uses SIFT + RANSAC homography and then decomposes the homography into human-readable
geometry: scale, rotation, perspective strength and visible overlap (crop estimate).
"""
import cv2
import numpy as np

from leakproof.modules.image_matching import _sift_features, load_bgr, match_homography_ex


def _jacobian(M, x, y):
    """Jacobian of the projective map M at (x, y)."""
    w = M[2, 0] * x + M[2, 1] * y + M[2, 2]
    X = (M[0, 0] * x + M[0, 1] * y + M[0, 2]) / w
    Y = (M[1, 0] * x + M[1, 1] * y + M[1, 2]) / w
    return np.array([[(M[0, 0] - M[2, 0] * X) / w, (M[0, 1] - M[2, 1] * X) / w],
                     [(M[1, 0] - M[2, 0] * Y) / w, (M[1, 1] - M[2, 1] * Y) / w]])


def decompose(H, sus_shape, ref_shape) -> dict:
    """Geometry of the suspicious image relative to the original.

    H maps suspicious -> reference pixels. We analyse M = H^-1 (reference -> suspicious) at the
    centre of the reference, so 'scale' means suspicious pixels per original pixel.
    """
    sh, sw = sus_shape[:2]
    rh, rw = ref_shape[:2]
    M = np.linalg.inv(H)
    M = M / M[2, 2]
    J = _jacobian(M, rw / 2, rh / 2)
    U, S, Vt = np.linalg.svd(J)
    R = U @ Vt
    if np.linalg.det(R) < 0:                      # reflection (mirrored image)
        mirrored = True
        R = U @ np.diag([1, -1]) @ Vt
    else:
        mirrored = False
    # cv2.getRotationMatrix2D(+theta) turns the picture counter-clockwise; its matrix has R10 = -sin(theta)
    rotation = float(-np.degrees(np.arctan2(R[1, 0], R[0, 0])))
    perspective = float(np.hypot(M[2, 0] * rw, M[2, 1] * rh))   # relative change of the projective divisor
    corners = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]).reshape(-1, 1, 2)
    quad = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    ref_rect = np.float32([[0, 0], [rw, 0], [rw, rh], [0, rh]])
    area_ref = float(rw * rh)
    try:
        inter_area, _ = cv2.intersectConvexConvex(quad.astype(np.float32), ref_rect)
    except cv2.error:
        inter_area = 0.0
    visible = float(np.clip(inter_area / area_ref, 0, 1))
    xs, ys = np.clip(quad[:, 0], 0, rw), np.clip(quad[:, 1], 0, rh)
    return {"scale": float(np.sqrt(S[0] * S[1])), "scale_major": float(S[0]), "scale_minor": float(S[1]),
            "anisotropy": float(S[0] / max(S[1], 1e-9)), "rotation_deg": rotation, "mirrored": mirrored,
            "perspective": perspective, "visible_fraction": visible,
            "footprint_quad": quad.tolist(),
            "visible_bbox": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]}


def align(suspicious, reference, min_inliers: int = 12) -> dict:
    """Warp `suspicious` onto the pixel grid of `reference`.

    Returns dict(ok, reason, inliers, inlier_ratio, reproj_rmse, H, warped, mask, geometry).
    `mask` is 1 where the warped image has real data (eroded to drop interpolated edges).
    """
    sus, ref = load_bgr(suspicious), load_bgr(reference)
    res = match_homography_ex(_sift_features(sus), _sift_features(ref))
    base = {"ok": False, "reason": "", "inliers": res["inliers"], "inlier_ratio": res["inlier_ratio"],
            "reproj_rmse": res["reproj_rmse"], "H": None, "warped": None, "mask": None, "geometry": None,
            "ref_shape": ref.shape[:2]}
    if res["H"] is None or res["inliers"] < min_inliers:
        base["reason"] = (f"only {res['inliers']} SIFT inliers (need {min_inliers}): "
                          "image too different, too small an overlap or too heavily degraded")
        return base
    H = res["H"]
    h, w = ref.shape[:2]
    warped = cv2.warpPerspective(sus, H, (w, h), flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.ones(sus.shape[:2], np.uint8), H, (w, h), flags=cv2.INTER_NEAREST)
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
    try:
        geom = decompose(H, sus.shape, ref.shape)
    except np.linalg.LinAlgError:
        base["reason"] = "degenerate homography"
        return base
    if geom["visible_fraction"] < 0.05 or not (0.1 < geom["scale"] < 10):
        base["reason"] = "implausible geometry estimate"
        return base
    base.update(ok=True, H=H, warped=warped, mask=mask, geometry=geom)
    return base
