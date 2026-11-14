"""End-to-end workflows used by the Streamlit app and the experiment scripts:
register -> issue watermarked copies -> sign records -> investigate a suspicious image."""
import io
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from leakproof.config import PATHS, Paths, WM_DELTA, WM_VERSION, PAYLOAD_BITS
from leakproof.modules.correlation import correlate, decide_corr
from leakproof.modules import alignment, crypto, image_forensics, image_matching, modification, visuals
from leakproof.modules.metrics import psnr as _psnr, ssim as _ssim
from leakproof.modules.fingerprint import generate_fingerprint, load_or_create_secret
from leakproof.modules.registry import Registry
from leakproof.modules.watermark import (as_bgr, decide, embed_watermark, extract_watermark,
                               psnr, rank_candidates)

ALGORITHMS = "fingerprint=HMAC-SHA256(64-bit);watermark=DCT-QIM-v3;hash=SHA-256;signature=Ed25519"
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _check_id(value: str, what: str):
    if not _ID_RE.match(value or ""):
        raise ValueError(f"{what} must be 1-64 characters: letters, digits, '_' or '-' only")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _decode(file_bytes: bytes) -> np.ndarray:
    """Decode upload bytes to BGR, honouring EXIF orientation and dropping alpha."""
    pil = ImageOps.exif_transpose(Image.open(io.BytesIO(file_bytes))).convert("RGB")
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def init_workspace(paths: Paths = PATHS):
    paths.ensure()
    crypto.load_or_create_keys(paths.private_key, paths.public_key)
    load_or_create_secret(paths.hmac_secret)
    return paths


# --------------------------------------------------------------------------
# Registration and issuing
# --------------------------------------------------------------------------
def issue_copy(image_id: str, recipient_id: str, paths: Paths = PATHS, delta: float = WM_DELTA) -> dict:
    """Create the watermarked copy for one recipient and store its signed record."""
    _check_id(recipient_id, "recipient_id")
    init_workspace(paths)
    reg = Registry(paths.issuance)
    meta = reg.get_image(image_id)
    if meta is None:
        raise ValueError(f"image '{image_id}' is not registered")
    original = _decode((paths.originals / meta["filename"]).read_bytes())

    fp = generate_fingerprint(recipient_id, image_id, load_or_create_secret(paths.hmac_secret))
    delta = meta.get("wm_delta", delta)                 # every copy of one image uses that image's strength
    marked = embed_watermark(original, fp, delta=delta)
    out_name = f"{image_id}__{recipient_id}.png"          # lossless so the mark is not damaged on save
    out_path = paths.watermarked / out_name
    cv2.imwrite(str(out_path), marked)

    record = {
        "image_id": image_id,
        "recipient_id": recipient_id,
        "fingerprint": fp,
        "image_hash": meta["sha256"],
        "copy_hash": crypto.sha256_file(out_path),
        "copy_file": out_name,
        "timestamp": _now(),
        "schema_version": 2,
        "algorithms": ALGORITHMS,
        "watermark_params": {"delta": delta, "payload_bits": PAYLOAD_BITS, "version": WM_VERSION},
    }
    signed = crypto.sign_record(record, crypto.load_private_key(paths.private_key))
    try:
        reg.add_issuance(signed)
    except ValueError:
        out_path.unlink(missing_ok=True)
        raise
    return signed          # exactly the stored, signed record (no extra fields)


def register_image(file_bytes: bytes, filename: str, image_id: str, recipients: list,
                   paths: Paths = PATHS, delta: float = WM_DELTA) -> list:
    """Register an original and issue one watermarked copy per recipient."""
    _check_id(image_id, "image_id")
    recipients = [r.strip() for r in recipients if r and r.strip()]
    if len(set(recipients)) != len(recipients):
        raise ValueError("Duplicate recipient IDs")
    for r in recipients:
        _check_id(r, "recipient_id")
    init_workspace(paths)
    img = _decode(file_bytes)                         # validates that it is a readable image
    from leakproof.modules.watermark import capacity_ok
    if not capacity_ok(img):
        raise ValueError("Image is too small to carry a watermark (use >= 256x256 pixels, ideally >= 512)")

    suffix = Path(filename).suffix.lower() or ".png"
    if suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
        suffix = ".png"
    stored = f"{image_id}{suffix}"
    reg = Registry(paths.issuance)
    if reg.get_image(image_id) is not None:               # check BEFORE touching the disk
        raise ValueError(f"image_id '{image_id}' is already registered")
    (paths.originals / stored).write_bytes(file_bytes)
    reg.add_image(image_id, {"filename": stored, "sha256": crypto.sha256_bytes(file_bytes),
                             "width": int(img.shape[1]), "height": int(img.shape[0]),
                             "wm_delta": delta, "wm_version": WM_VERSION, "registered_at": _now()})
    try:
        image_matching.store_embedding(image_id, paths.originals / stored, paths.embeddings)
    except Exception:
        pass                                          # embeddings are rebuilt lazily when needed
    return [issue_copy(image_id, r, paths, delta) for r in recipients]


# --------------------------------------------------------------------------
# Registry verification
# --------------------------------------------------------------------------
def verify_registry(paths: Paths = PATHS) -> list:
    """Verify every stored record. Returns [(record, ok, message)]."""
    pub = crypto.load_public_key(paths.public_key)
    return [(r, *crypto.verify_record(r, pub)) for r in Registry(paths.issuance).issuances()]


# --------------------------------------------------------------------------
# Investigation
# --------------------------------------------------------------------------
MAX_PIXELS = 60_000_000
MIN_SIDE = 64


def validate_upload(file_bytes: bytes) -> np.ndarray:
    """Decode and sanity-check an uploaded suspicious image (raises ValueError with a clear message)."""
    if not file_bytes:
        raise ValueError("The uploaded file is empty.")
    try:
        Image.MAX_IMAGE_PIXELS = MAX_PIXELS
        probe = Image.open(io.BytesIO(file_bytes))
        probe.verify()                                   # structural check (truncated / corrupt files)
        img = _decode(file_bytes)
    except Exception as exc:
        raise ValueError(f"The file is not a readable image ({type(exc).__name__}: {exc}).") from exc
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        raise ValueError(f"Image is too small ({w}x{h}); at least {MIN_SIDE}px per side is required.")
    if h * w > MAX_PIXELS:
        raise ValueError("Image is too large to analyse.")
    return img


def recover_fingerprint(sus_bgr, original_path, size, candidates: dict, delta: float = WM_DELTA, copy_paths: dict = None) -> dict:
    """Try direct extraction and SIFT-aligned extraction; return the better attempt.

    size: (width, height) of the registered original; candidates: {recipient_id: fingerprint_hex}.
    """
    attempts = [("direct", extract_watermark(sus_bgr, delta, expected_size=size))]
    aligned = image_matching.align_to_reference(sus_bgr, original_path)
    if aligned is not None:
        warped, mask, inl = aligned
        attempts.append((f"sift-aligned ({inl} inliers)",
                         extract_watermark(warped, delta, expected_size=size, mask=mask)))
    best = None
    # "is SOME watermark present?" must not depend on which attempt happened to match registered recipients best
    max_coh = max(ex["coherence"] for _, ex in attempts)
    for how, ex in attempts:
        ranked = rank_candidates(ex["bits"], candidates)
        row = {"alignment": how, "ranked": ranked, "n_attempts": len(attempts), "max_coherence": max_coh,
               "verdict": decide(ranked, n_attempts=len(attempts), coherence=max_coh),
               "recovered_hex": ex["hex"], "strength": ex["strength"], "coherence": ex["coherence"],
               "gains": ex["gains"], "usable_block_fraction": ex["usable_block_fraction"], "bits": ex["bits"],
               "aligned_inliers": aligned[2] if (aligned is not None and "sift" in how) else None}
        if best is None or ranked[0]["matched_bits"] > best["ranked"][0]["matched_bits"]:
            best = row
    # informed comparison against the KNOWN issued copies (much stronger than blind bit extraction for blur / screen photos)
    best["correlation"], best["corr_verdict"] = None, None
    if copy_paths and aligned is not None:
        try:
            orig = _decode(Path(original_path).read_bytes())
            copies = {rid: _decode(Path(cp).read_bytes()) for rid, cp in copy_paths.items() if Path(cp).exists()}
            res = correlate(aligned[0], aligned[1], orig, copies)
            best["correlation"], best["corr_verdict"] = res, decide_corr(res)
        except Exception as exc:                       # never let the extra detector break an investigation
            best["corr_verdict"] = {"status": "NO_EVIDENCE", "recipient_id": None, "reason": f"{type(exc).__name__}: {exc}"}
    return best


def fuse_verdicts(blind: dict, corr: dict) -> dict:
    """Combine the blind (bit extraction) verdict with the informed (known-copies) verdict. Two independent methods:
    agreement strengthens, disagreement withholds the name. Attribution still needs a valid signed record later."""
    if not corr or corr.get("status") in (None, "NO_EVIDENCE"):
        return blind
    b, c = blind["status"], corr["status"]
    out = dict(blind)
    out["informed"] = corr
    out["method"] = "blind"
    if c == "ATTRIBUTED":
        if b == "ATTRIBUTED":
            if blind["recipient_id"] == corr["recipient_id"]:
                out["method"] = "blind+informed"
            else:
                out.update(status="INCONCLUSIVE", recipient_id=None, method="conflict",
                           message="Two independent methods point to different recipients, so nobody is named.")
        else:
            out.update(status="ATTRIBUTED", recipient_id=corr["recipient_id"], method="informed",
                       message=f"Comparison with the issued copies matches '{corr['recipient_id']}' "
                               f"(about {corr['ratio'] * 100:.0f}% of that copy's watermark is present, z={corr['z']:.0f}).")
    elif c == "AMBIGUOUS" and b != "ATTRIBUTED":
        out.update(status="AMBIGUOUS", recipient_id=None, candidates=corr.get("candidates", []), method="informed",
                   message="Two or more recipients match equally well; none is named.")
    elif c == "AMBIGUOUS" and b == "ATTRIBUTED" and blind["recipient_id"] not in corr.get("candidates", []):
        out.update(status="INCONCLUSIVE", recipient_id=None, method="conflict",
                   message="Two independent methods disagree, so nobody is named.")
    elif c == "WEAK" and b == "NOT_DETECTED":
        out.update(status="INCONCLUSIVE", recipient_id=None, method="informed",
                   message="A partial watermark is present but too weak or too damaged to identify one recipient.")
    return out


def _evidence(status, item, detail):
    return {"status": status, "item": item, "detail": detail}


def investigate(file_bytes: bytes, filename: str, paths: Paths = PATHS, top_k: int = 3,
                delta: float = WM_DELTA, make_visuals: bool = True) -> dict:
    """Run the full investigation pipeline on one suspicious image."""
    t_start = time.perf_counter()
    init_workspace(paths)
    sus = validate_upload(file_bytes)                                       # 1-2. validity
    reg = Registry(paths.issuance)
    images = reg.images()
    if not images:
        raise ValueError("No images registered yet")
    now = datetime.now()
    stamp = now.strftime("%Y%m%d_%H%M%S")
    sha = crypto.sha256_bytes(file_bytes)
    inv_id = f"INV-{stamp}-{sha[:8].upper()}"
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(filename).name) or "upload"
    sus_path = paths.suspicious / f"{stamp}_{safe}"
    sus_path.write_bytes(file_bytes)
    originals = {iid: paths.originals / m["filename"] for iid, m in images.items()}
    timings = {}

    # 3. matching ----------------------------------------------------------------------------
    t = time.perf_counter()
    matches = image_matching.compare_methods(sus, originals, top_k, paths.embeddings)
    primary = "resnet" if "resnet" in matches else "sift"
    best_match = matches[primary][0] if matches[primary] else None
    timings["matching_s"] = time.perf_counter() - t

    # 4-6. alignment + watermark recovery against every plausible original -------------------------
    t = time.perf_counter()
    cand_ids = []
    for method in ("resnet", "sift", "pixel"):
        for row in matches.get(method, [])[:top_k]:
            if row["image_id"] not in cand_ids:
                cand_ids.append(row["image_id"])
    tried, wm_best = 0, None
    for iid in cand_ids:
        records = reg.issuances(iid)
        if not records:
            continue
        row = recover_fingerprint(sus, originals[iid], (images[iid]["width"], images[iid]["height"]),
                                  {r["recipient_id"]: r["fingerprint"] for r in records}, images[iid].get("wm_delta", delta),
                                  {r["recipient_id"]: paths.watermarked / r["copy_file"] for r in records if r.get("copy_file")})
        row["legacy_watermark"] = images[iid].get("wm_version") != WM_VERSION
        row["image_id"] = iid
        tried += 1
        def _key(r):   # an informed-comparison hit outranks bit counts; ties fall back to blind matched bits
            cv = r.get("corr_verdict") or {}
            return (cv.get("z", 0) if cv.get("status") == "ATTRIBUTED" else 0, r["ranked"][0]["matched_bits"])
        if wm_best is None or _key(row) > _key(wm_best):
            wm_best = row
    if wm_best is not None:   # re-apply the multiple-testing correction over EVERY image tried
        wm_best["verdict"] = decide(wm_best["ranked"], n_attempts=wm_best["n_attempts"] * max(1, tried),
                                    coherence=wm_best.get("max_coherence", wm_best["coherence"]))
        wm_best["verdict"] = fuse_verdicts(wm_best["verdict"], wm_best.get("corr_verdict"))
        wm_best["images_tried"] = tried
    timings["watermark_s"] = time.perf_counter() - t

    # 8. cryptographic verification (issuance data only) ------------------------------------------
    pub = crypto.load_public_key(paths.public_key)
    crypto_res = {"record": None, "ok": None, "message": "No record to verify", "original_hash_ok": None,
                  "copy_hash_ok": None, "registry_valid": 0, "registry_total": 0,
                  "scope_note": "Signature verification covers the issuance RECORD (who received which copy, hashes, "
                                "timestamp). It says nothing about whether the uploaded suspicious image was modified."}
    for rec, ok, _ in verify_registry(paths):
        crypto_res["registry_total"] += 1
        crypto_res["registry_valid"] += int(ok)

    # 9-10. combine evidence -------------------------------------------------------------------
    # An image counts as MATCHED only with geometric confirmation (SIFT + RANSAC). Deep-feature (ResNet18) or pixel
    # similarity alone can flag unrelated images that merely look alike, so it is never enough by itself.
    sift_top = (matches.get("sift") or [None])[0]
    resnet_top = (matches.get("resnet") or [None])[0]
    matched_img = sift_top["image_id"] if (sift_top and sift_top["known"]) else None
    similarity_only = bool(resnet_top and resnet_top["known"] and not matched_img)   # "looks similar", unconfirmed
    wm_v = wm_best["verdict"] if wm_best else None
    focus_img = None
    if wm_v and wm_v["status"] in ("ATTRIBUTED", "AMBIGUOUS", "INCONCLUSIVE"):
        focus_img = wm_best["image_id"]
    elif matched_img:
        focus_img = matched_img
    elif wm_best and wm_best.get("aligned_inliers"):
        focus_img = wm_best["image_id"]

    focus_rec = None
    if wm_v and wm_v["status"] == "ATTRIBUTED":
        focus_rec = next((r for r in reg.issuances(focus_img) if r["recipient_id"] == wm_v["recipient_id"]), None)
    if focus_rec:
        ok, msg = crypto.verify_record(focus_rec, pub)
        crypto_res.update(record=focus_rec, ok=ok, message=msg)
        cf = paths.watermarked / focus_rec["copy_file"]
        crypto_res["copy_hash_ok"] = (crypto.sha256_file(cf) == focus_rec["copy_hash"]) if cf.exists() else False
    if focus_img:
        of = originals[focus_img]
        crypto_res["original_hash_ok"] = (crypto.sha256_file(of) == images[focus_img]["sha256"]) if of.exists() else False

    evidence = []
    if wm_best is None or wm_v is None:
        verdict = {"status": "UNKNOWN_IMAGE", "recipient_id": None, "image_id": None, "confidence": "none",
                   "message": "No registered original matches this image. No reliable recipient attribution."}
    elif wm_v["status"] == "NOT_DETECTED" and not (matched_img or wm_best.get("aligned_inliers")):
        verdict = {"status": "UNKNOWN_IMAGE", "recipient_id": None, "image_id": None, "confidence": "none",
                   "message": "No registered original matches this image and no recipient watermark was found. "
                              "No reliable recipient attribution."}
    else:
        verdict = dict(wm_v)
        verdict["image_id"] = focus_img
        verdict["confidence"] = "none"
        if verdict["status"] == "NOT_DETECTED":
            verdict["message"] = (f"Visually matches '{focus_img}' but no recipient watermark could be recovered "
                                  "(heavy transformation, or an unmarked copy such as the original). The recipient "
                                  "could not be reliably identified.")
        elif verdict["status"] == "ATTRIBUTED":
            if crypto_res["ok"] is not True:
                verdict.update(status="INCONCLUSIVE", recipient_id=None, confidence="none",
                               message="The recovered fingerprint matches a stored record, but that record's digital signature "
                                       "is INVALID, so it can not be relied on as evidence. No attribution made.")
            else:
                confirmed = bool(matched_img == focus_img or (wm_best.get("aligned_inliers") or 0) >= 30)
                # (a statistically significant watermark + valid signed record is already strong; matching only raises confidence)
                verdict["confidence"] = "high" if confirmed else "moderate"
                if not confirmed:
                    verdict["message"] += " (Image-matching evidence did not independently confirm the original.)"
    # evidence ledger -------------------------------------------------------------------------
    if wm_best:
        wv = wm_best["verdict"]
        evidence.append(_evidence("confirmed" if wv["status"] == "ATTRIBUTED" else "inconclusive",
                                  "Watermark recovery",
                                  f"{wv.get('matched_bits')}/{wv.get('total_bits')} bits match recipient "
                                  f"'{wv.get('recipient_id') or wm_best['ranked'][0]['recipient_id']}' "
                                  f"(BRA {wv['bra']:.1f}%, corrected p={wv['p_value']:.1e}, margin {wv['margin']} bits, "
                                  f"{wm_best['alignment']}, {wm_best.get('images_tried', 1)} originals tested)."))
    if wm_best and wm_best.get("corr_verdict") and wm_best["corr_verdict"]["status"] != "NO_EVIDENCE":
        cv = wm_best["corr_verdict"]
        evidence.append(_evidence("confirmed" if cv["status"] == "ATTRIBUTED" else "inconclusive", "Informed comparison with issued copies",
                                  f"{cv['status'].replace('_', ' ').title()}: z={cv.get('z', 0):.0f}, share of watermark present "
                                  f"{cv.get('ratio', 0) * 100:.0f}%, lead over runner-up {cv.get('ratio_gap', 0) * 100:.0f}%."))
    if similarity_only:
        evidence.append(_evidence("inconclusive", "AI similarity only",
                                  f"ResNet18 rates '{resnet_top['image_id']}' as similar ({resnet_top['score']:.3f}) but SIFT geometric "
                                  "matching does not confirm it, so it is NOT treated as a match."))
    if best_match:
        evidence.append(_evidence("estimated" if (best_match["image_id"] == matched_img) else "inconclusive", "AI / feature matching",
                                  f"Top {primary.upper()} match: {best_match['image_id']} (score {best_match['score']:.3f}). "
                                  "Similarity supports but never proves origin."))
    if crypto_res["ok"] is not None:
        evidence.append(_evidence("confirmed" if crypto_res["ok"] else "inconclusive", "Signed issuance record",
                                  crypto_res["message"]))
    if wm_best and wm_best.get("legacy_watermark"):
        evidence.append(_evidence("inconclusive", "Watermark version",
                                  f"'{wm_best['image_id']}' was registered with an older watermark layout; recovery is unreliable. "
                                  "Re-register the image and re-issue its copies."))
    evidence.append(_evidence("confirmed" if crypto_res["registry_valid"] == crypto_res["registry_total"] else "inconclusive",
                              "Registry integrity",
                              f"{crypto_res['registry_valid']}/{crypto_res['registry_total']} issuance records verify."))

    # 7. modification analysis + visuals ------------------------------------------------------------
    t = time.perf_counter()
    modif, vis, four = None, {}, None
    attributed = verdict["status"] == "ATTRIBUTED"
    issued_path = (paths.watermarked / focus_rec["copy_file"]) if (attributed and focus_rec) else None
    if focus_img:
        ref_path = issued_path if issued_path and issued_path.exists() else originals[focus_img]
        modif = modification.analyze_modifications(sus, ref_path, original=originals[focus_img], file_bytes=file_bytes)
        if make_visuals:
            vis = visuals.build_visuals(modif, originals[focus_img], sus, issued=issued_path if (issued_path and issued_path.exists()) else None,
                                        out_dir=paths.heatmaps, prefix=f"{stamp}_{Path(safe).stem}")
            four = _make_four_panel(vis, verdict, focus_img, modif, paths, stamp, safe)
    timings["modification_s"] = time.perf_counter() - t
    forensics = image_forensics.analyze_image(
        file_bytes, reference=_decode(originals[focus_img].read_bytes()) if focus_img else None,
        ela_out=paths.heatmaps / f"{stamp}_{Path(safe).stem}_ela.png")
    timings["total_s"] = time.perf_counter() - t_start

    return {"investigation_id": inv_id, "generated_at": _now(), "suspicious_name": Path(filename).name,
            "suspicious_path": str(sus_path), "suspicious_sha256": sha, "verdict": verdict, "matches": matches,
            "primary_method": primary, "watermark": wm_best, "crypto": crypto_res, "forensics": forensics,
            "modification": modif, "visuals": vis, "four_panel": four, "evidence": evidence,
            "focus_image_id": focus_img, "timings": timings}


def _make_four_panel(vis, verdict, focus_img, modif, paths, stamp, safe):
    rid = verdict.get("recipient_id")
    ok = vis.get("reconstruction_ok")
    m = (modif or {}).get("metrics", {})
    metric_txt = ""
    if "aligned_vs_reference" in m:
        a = m["aligned_vs_reference"]
        metric_txt = f"overlap vs {'issued copy' if rid else 'original'}: PSNR {a['psnr']:.1f} dB, SSIM {a['ssim']:.3f}"
    if rid:
        t2, s2 = f"2. RECIPIENT-SPECIFIC IMAGE: {rid}", f"issued copy for recipient_id: {rid}  (image_id: {focus_img})"
        ph = None
    else:
        t2, s2 = "2. RECIPIENT-SPECIFIC IMAGE: NOT DETERMINED", "no recipient could be reliably identified"
        ph = ["RECIPIENT NOT DETERMINED", "the recipient could not be", "reliably identified"]
    labels = {
        "t1": "1. ACTUAL ORIGINAL IMAGE", "s1": f"registered original  |  image_id: {focus_img}",
        "t2": t2, "s2": s2,
        "t3": "3. REFERENCE-BASED RECONSTRUCTION" if ok else "3. RECONSTRUCTION UNAVAILABLE",
        "s3": ("BLUE = filled from the ORIGINAL (not recovered)  |  RED box = suspected edit"
               if ok else "alignment to the original failed"),
        "t4": "4. UPLOADED SUSPICIOUS IMAGE", "s4": "as received (unmodified by the system)",
        "extra": {"3. REFERENCE-BASED RECONSTRUCTION": metric_txt},
        "issued_placeholder": ph or [],
    }
    return visuals.four_panel(vis, labels, paths.heatmaps / f"{stamp}_{Path(safe).stem}_four_panel.png")