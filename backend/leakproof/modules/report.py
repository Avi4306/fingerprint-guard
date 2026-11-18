"""PDF investigation report (ReportLab), including the mandatory four-image visual comparison."""
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Flowable, Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

REPORT_SECTIONS = (
    "overview",
    "visual_comparison",
    "supporting_evidence",
    "watermark_statistics",
    "matching",
    "modifications",
    "cryptography",
    "metadata_forensics",
    "confidence_limitations",
    "next_steps",
)


class _SectionMarker(Flowable):
    def __init__(self, section: str):
        super().__init__()
        self.section = section

    def wrap(self, _width, _height):
        return 0, 0

    def draw(self):
        return None

LIMITATIONS = [
    "AI/feature similarity indicates visual similarity; it never independently proves image origin or a recipient.",
    "A recovered fingerprint identifies an ISSUED COPY, not necessarily the person who leaked it (copies can be shared).",
    "Watermark recovery depends on the type and severity of the transformations; heavy blur, strong resizing combined "
    "with other edits, or photographing a screen can destroy it. In that case no recipient is named.",
    "Modification findings are reference-based measurements on the final image. The ORDER of operations cannot be "
    "determined, absence of a finding does not prove an image is unmodified, and small or subtle edits can be missed.",
    "'Estimated' findings are fitted parameters; 'suspected' findings (text/object edits, screenshot, camera capture) "
    "are heuristic indicators and are never confirmed by this system.",
    "ELA is a visual indicator only and cannot conclusively establish manipulation.",
    "The reconstructed view is a reference-based alignment. Pixels outside the overlap are filled from the registered "
    "original, and detail destroyed by blur, compression, noise or resizing is NOT recovered.",
    "A valid digital signature proves the integrity and authenticity of the issuance RECORD under the signing-key "
    "assumption; it does not show that the suspicious image is unmodified or that every recorded fact is true.",
]
VERDICT_COLORS = {"ATTRIBUTED": "#1b7f3b", "AMBIGUOUS": "#b26a00", "INCONCLUSIVE": "#b26a00",
                  "NOT_DETECTED": "#8a1c1c", "UNKNOWN_IMAGE": "#555555"}
VERDICT_TITLES = {"ATTRIBUTED": "ATTRIBUTED", "AMBIGUOUS": "AMBIGUOUS", "INCONCLUSIVE": "INCONCLUSIVE",
                  "NOT_DETECTED": "WATERMARK NOT DETECTED", "UNKNOWN_IMAGE": "UNKNOWN IMAGE"}


def _p(text, style):
    return Paragraph(escape(str(text)), style)


def _table(rows, col_widths=None, header=True, style=None):
    t = Table(rows, colWidths=col_widths, repeatRows=1 if header else 0)
    ts = [("GRID", (0, 0), (-1, -1), 0.4, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8),
          ("VALIGN", (0, 0), (-1, -1), "TOP")]
    if header:
        ts += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8ecf1")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(ts + (style or [])))
    return t


def _img(path, max_w, max_h, max_px=1000, quality=80):
    """Embed a down-scaled JPEG copy: full-resolution PNG evidence images make reports tens of MB."""
    import io
    from PIL import Image as PILImage
    with PILImage.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((max_px, max_px))
        w, h = im.size
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality, optimize=True)
    buf.seek(0)
    s = min(max_w / w, max_h / h)
    return Image(buf, width=w * s, height=h * s)


def _wrap_rows(rows, style):
    return [[Paragraph(escape(str(c)), style) for c in r] for r in rows]


def _format_metric(value, precision=1):
    if value in ("Infinity", float("inf")):
        return "inf"
    if value in ("-Infinity", float("-inf")):
        return "-inf"
    if not isinstance(value, (int, float)):
        return "n/a"
    return f"{value:.{precision}f}"


def explain_four_panel(r: dict) -> list:
    """Plain-language explanation of how the four images support (or fail to support) the conclusion."""
    v, mod = r["verdict"], r.get("modification") or {}
    m = mod.get("metrics", {})
    out = []
    rid, iid = v.get("recipient_id"), v.get("image_id")
    if iid is None:
        return ["No registered original could be matched to the uploaded image, so panels 1-3 are unavailable. "
                "The recipient could not be reliably identified."]
    if "reference_vs_original" in m:
        a = m["reference_vs_original"]
        out.append(f"Panels 1 and 2: the recipient-specific copy differs from the registered original only by the invisible "
                   f"watermark (PSNR {_format_metric(a.get('psnr'))} dB, SSIM {_format_metric(a.get('ssim'), 4)}), i.e. the copies look identical to the eye "
                   f"but carry different fingerprints (see the amplified watermark residual below).")
    elif not rid:
        out.append("Panel 2: no recipient copy is shown because the recipient could not be reliably identified.")
    al = (mod.get("alignment") or {})
    g = al.get("geometry")
    if g:
        out.append(f"Panels 3 and 4: the uploaded image was registered onto the original with {al['inliers']} SIFT inliers "
                   f"(reprojection RMSE {al['reproj_rmse']:.2f} px): scale {g['scale'] * 100:.0f}%, rotation "
                   f"{g['rotation_deg']:+.1f} deg, {g['visible_fraction'] * 100:.0f}% of the original frame visible. "
                   f"Panel 3 is this aligned view; blue areas are filled from the registered original and were NOT "
                   f"recovered from the uploaded image. Red boxes mark suspected local edits.")
        if "aligned_vs_reference" in m:
            a = m["aligned_vs_reference"]
            out.append(f"Similarity of the uploaded image to the {'issued copy' if rid else 'original'} over the overlapping "
                       f"area: PSNR {_format_metric(a.get('psnr'))} dB, SSIM {_format_metric(a.get('ssim'), 3)}"
                       + (f" (after correcting the estimated tone change: PSNR {_format_metric(m['aligned_tone_corrected_vs_reference'].get('psnr'))} dB, "
                          f"SSIM {_format_metric(m['aligned_tone_corrected_vs_reference'].get('ssim'), 3)})." if "aligned_tone_corrected_vs_reference" in m else "."))
    else:
        out.append("Panel 3 is unavailable because the uploaded image could not be aligned to the original "
                   f"({al.get('reason', 'unknown reason')}).")
    if v["status"] == "ATTRIBUTED":
        wm = (r.get("watermark") or {}).get("verdict") or {}
        crypto_ok = (r.get("crypto") or {}).get("ok") is True
        if {"matched_bits", "total_bits", "p_value"} <= wm.keys():
            conclusion = (
                f"The recovered fingerprint matches {wm['matched_bits']}/{wm['total_bits']} bits "
                f"for recipient '{rid}' (corrected p-value {wm['p_value']:.1e})."
            )
        else:
            conclusion = "The investigation record attributes this result by exact-copy evidence; watermark ranking details are unavailable."
        conclusion += " The signed issuance record verifies." if crypto_ok else " Cryptographic verification was not confirmed."
        out.append(f"Conclusion: {conclusion} Panels 1 and 3 provide the image comparison.")
    else:
        out.append(f"Conclusion: {v['message']} Panel 2 therefore does not name a recipient.")
    return out


def _group_findings(findings):
    groups = {"confirmed": [], "estimated": [], "suspected": [], "not_detected": [], "inconclusive": []}
    for f in findings:
        if f["status"] == "info":
            continue
        if f["status"] == "inconclusive":
            groups["inconclusive"].append(f)
        elif f["status"] == "not_detected":
            groups["not_detected"].append(f)
        else:
            groups.get(f["confidence"], groups["suspected"]).append(f)
    return groups


MEANING = {
    "ATTRIBUTED": ("The leaked image carries the watermark of the copy issued to {r}. That identifies the COPY, not the person: it "
                   "does not by itself show that {r} leaked it.",
                   ["Preserve the evidence: the leaked file as received (keep its SHA-256), this report and the signed issuance record.",
                    "Check the delivery and access logs for {r}'s copy: when it was issued, downloaded, opened or forwarded.",
                    "Speak to {r} first. Ask who else could reach the copy, and whether the device, account or screen was shared or compromised.",
                    "Consider other explanations: a stolen or infected device, shared credentials, an authorised onward share, a photographed screen.",
                    "Look for corroboration (who else had access, when the leak first appeared, other leaks) before drawing conclusions.",
                    "Involve HR / legal before any accusation or disciplinary step."]),
    "AMBIGUOUS": ("More than one recipient's watermark fits equally well, so nobody is identified.",
                  ["Do not act against any individual on this result.", "Retry with a higher-quality or less-edited version of the leak if one exists.",
                   "Review how the candidate copies were issued; identical fingerprints should not occur."]),
    "INCONCLUSIVE": ("Some watermark evidence exists but it cannot be tied to one recipient (damage, a conflicting signal or an invalid record).",
                     ["Treat this as a weak lead only, not as attribution.", "Look for a better copy of the leaked image (original upload, earlier version).",
                      "Verify the registry signatures; an invalid record blocks attribution by design."]),
    "NOT_DETECTED": ("The image matches a registered original but no recipient watermark survived (heavy editing, or an unmarked copy).",
                     ["The origin is known but the recipient is not: do not point at anyone.", "Search for less-processed versions of the leak.",
                      "Consider tracing by other means (access logs, who received that original)."]),
    "UNKNOWN_IMAGE": ("No registered original matches this image.", ["Check whether the image was registered in this workspace.",
                                                                      "It may be unrelated, or too heavily changed to match."]),
}


def next_steps(verdict: dict) -> tuple:
    """(meaning, [recommended steps]) for a verdict, with {r} filled with the recipient when there is one."""
    m, steps = MEANING.get(verdict.get("status"), MEANING["INCONCLUSIVE"])
    r = verdict.get("recipient_id") or "the recipient"
    return m.format(r=r), [x.format(r=r) for x in steps]


def generate_report(
    results: dict,
    out_path,
    *,
    sections: list[str] | tuple[str, ...] | None = None,
    concise: bool = False,
) -> str:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9, leading=12)
    small = ParagraphStyle("small", parent=body, fontSize=8, leading=10)
    cell = ParagraphStyle("cell", parent=body, fontSize=7.5, leading=9.5)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], spaceBefore=10, spaceAfter=4)
    doc = SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title=f"LeakProof Investigation Report {results.get('investigation_id', '')}")
    W = A4[0] - 3.6 * cm
    r = results
    v = r["verdict"]
    mod = r.get("modification") or {}
    vis = r.get("visuals") or {}
    selected_sections = set(REPORT_SECTIONS if sections is None else sections)
    if selected_sections - set(REPORT_SECTIONS):
        raise ValueError("Unknown investigation report section")
    s = []

    # ---- 1. header and verdict --------------------------------------------------------------
    s.append(_SectionMarker("overview"))
    s.append(Paragraph("1. Investigation metadata and verdict", h2))
    s += [Paragraph("LeakProof - Image Investigation Report", ss["Title"]),
          _table([["Investigation ID", r["investigation_id"]], ["Generated (UTC)", r["generated_at"]],
                  ["Suspicious file", r["suspicious_name"]], ["Suspicious SHA-256", r["suspicious_sha256"]],
                  ["Identified original", v.get("image_id") or "none (no registered original identified)"],
                  ["Copy issued to", v.get("recipient_id") or "NOT DETERMINED - recipient could not be reliably identified"]],
                 [3.6 * cm, W - 3.6 * cm], header=False,
                 style=[("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold")]),
          Spacer(1, 6)]
    col = VERDICT_COLORS.get(v["status"], "#333333")
    s.append(Paragraph(f'<font color="{col}"><b>Verdict: {VERDICT_TITLES.get(v["status"], v["status"])}'
                       f'{"  (evidence score: " + v["confidence"] + ")" if v.get("confidence") not in (None, "none") else ""}</b></font>',
                       ss["Heading2"]))
    s.append(_p(v.get("message", ""), body))
    s.append(Spacer(1, 4))

    # ---- 2. four-image visual comparison ---------------------------------------------------------
    s.append(_SectionMarker("visual_comparison"))
    s.append(Paragraph("2. Visual comparison: original, recipient copy, reconstruction, suspicious image", h2))
    if r.get("four_panel") and Path(r["four_panel"]).exists():
        s.append(_img(r["four_panel"], W, 11 * cm if concise else 15.5 * cm,
                      max_px=1000 if concise else 1400, quality=85))
    else:
        s.append(_p("No registered original could be identified, so the four-image comparison is unavailable. "
                    "The uploaded image is shown below; the recipient could not be reliably identified.", body))
        if Path(r["suspicious_path"]).exists():
            s.append(_img(r["suspicious_path"], 9 * cm, 7 * cm))
    s.append(Spacer(1, 4))
    rid, iid = v.get("recipient_id"), v.get("image_id")
    recon_ok = bool(vis.get("reconstruction_ok"))
    caps = [["Panel", "Image", "Description"],
            ["1", "ACTUAL ORIGINAL IMAGE", f"Registered original, image_id: {iid}" if iid else "No registered original identified"],
            ["2", "RECIPIENT-SPECIFIC IMAGE", (f"Exact watermarked copy issued to recipient_id: {rid}" if rid else
                                               "NOT DETERMINED - the recipient could not be reliably identified")],
            ["3", "REFERENCE-BASED RECONSTRUCTION" if recon_ok else "RECONSTRUCTION UNAVAILABLE",
             ("Suspicious image aligned to the original; areas outside the overlap are filled from the original (not recovered)"
              if recon_ok else "Alignment to the original failed")],
            ["4", "UPLOADED SUSPICIOUS IMAGE", f"As received: {r['suspicious_name']}"]]
    s.append(_table(_wrap_rows(caps, cell), [1.2 * cm, 5.6 * cm, W - 6.8 * cm]))
    s.append(Spacer(1, 4))
    s.append(_p("Image 3 is a REFERENCE-BASED RECONSTRUCTION / ALIGNMENT. It is not an exact recovery of destroyed original "
                "pixels: regions outside the overlap are filled from the registered original and lost detail is not restored.",
                ParagraphStyle("warn", parent=small, textColor=colors.HexColor("#8a1c1c"))))
    s.append(Spacer(1, 4))
    for line in explain_four_panel(r):
        s.append(_p("- " + line, body))
    m = mod.get("metrics", {})
    if m:
        rows = [["Comparison", "PSNR (dB)", "SSIM"]]
        for key, label in [("reference_vs_original", "Recipient copy vs original (watermark visibility)"),
                           ("aligned_vs_original", "Suspicious (aligned, overlap) vs original"),
                           ("aligned_vs_reference", "Suspicious (aligned, overlap) vs " + ("issued copy" if v.get("recipient_id") else "original")),
                           ("aligned_tone_corrected_vs_reference", "  ... after estimated tone correction")]:
            if key in m:
                rows.append([
                    label,
                    _format_metric(m[key].get("psnr")),
                    _format_metric(m[key].get("ssim"), 4),
                ])
        if "visible_fraction" in m:
            rows.append(["Visible fraction of the original frame", f"{m['visible_fraction'] * 100:.0f}%", ""])
        s += [Spacer(1, 4), _table(rows, [10 * cm, 3 * cm, 3 * cm])]

    # heat-maps / alignment
    tiles = [(k, cap) for k, cap in [("heatmap_diff", "Difference heat-map (red = large difference)"),
                                     ("heatmap_ssim", "Structural dissimilarity (1 - SSIM)"),
                                     ("softness_map", "Softness map (red = detail lost)"),
                                     ("alignment_overlay", "Alignment: footprint of the suspicious image on the original"),
                                     ("watermark_residual", "Invisible watermark (original vs copy, x25 amplified)")]
             if k in vis and Path(vis[k]).exists()]
    if tiles:
        s.append(Spacer(1, 6))
        cw = (W - 0.4 * cm) / 2
        flow = []
        for k, cap in tiles:
            flow.append([_img(vis[k], cw - 0.2 * cm, 4.3 * cm), _p(cap, small)])
        grid = []
        for i in range(0, len(flow), 2):
            row = flow[i:i + 2]
            grid.append([Table([[c[0]], [c[1]]], colWidths=[cw]) for c in row] + ([""] if len(row) == 1 else []))
        t = Table(grid, colWidths=[cw, cw])
        t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        s.append(t)
    embedding = r.get("embedding_visuals") or {}
    s.append(Paragraph("Watermark embedding pixel-change visualization", ss["Heading3"]))
    if embedding:
        s.append(_p(
            f"Black/white mask threshold: a pixel is white when any channel differs by more than "
            f"{embedding.get('threshold', 1)} intensity level. The grayscale map shows the actual "
            f"maximum channel difference; the amplified map uses x{embedding.get('amplification', 8)}. "
            f"{embedding.get('note', '')}",
            small,
        ))
        names = [
            ("original", "Original image"),
            ("watermarked", "Watermarked image"),
            ("pixel_change_mask", "Binary pixel-change mask"),
            ("pixel_difference_intensity", "Grayscale difference intensity"),
            ("pixel_difference_amplified", "Amplified grayscale difference"),
        ]
        cells = []
        cw = (W - 0.4 * cm) / 2
        for key, label in names:
            path = embedding.get("images", {}).get(key)
            if path and Path(path).exists():
                cells.append(Table(
                    [[_img(path, cw - 0.2 * cm, 5 * cm if concise else 6 * cm)],
                     [_p(label, small)]],
                    colWidths=[cw],
                ))
        if cells:
            grid = []
            for i in range(0, len(cells), 2):
                row = cells[i:i + 2]
                grid.append(row + ([""] if len(row) == 1 else []))
            s.append(Table(grid, colWidths=[cw, cw]))
        missing = [
            label for key, label in names
            if key in embedding.get("missing_images", [])
        ]
        if missing:
            s.append(_p("Unavailable: " + ", ".join(missing) + ".", small))
    else:
        s.append(_p("Unavailable: no matched issued copy with source and pixel-difference evidence was recorded.", body))
    s.append(PageBreak())

    # ---- 3. summary of confirmed / estimated / inconclusive --------------------------------------------
    s.append(_SectionMarker("supporting_evidence"))
    s.append(Paragraph("3. Supporting evidence and findings", h2))
    ev_rows = [["Evidence", "Level", "Detail"]] + [[e["item"], e["status"].upper(), e["detail"]] for e in r["evidence"]]
    if len(ev_rows) > 1:
        s.append(_table(_wrap_rows(ev_rows, cell), [3.6 * cm, 2.2 * cm, W - 5.8 * cm],
                        style=[("BACKGROUND", (1, i), (1, i), colors.HexColor({"CONFIRMED": "#d9f0e0", "ESTIMATED": "#fff2cc",
                                                                             "INCONCLUSIVE": "#f6d6d6"}.get(ev_rows[i][1], "#ffffff")))
                               for i in range(1, len(ev_rows))]))
    else:
        s.append(_p("Unavailable: no supporting findings were retained for this investigation.", body))
    s.append(_p("CONFIRMED = statistically or cryptographically established. ESTIMATED = supporting but not decisive. "
                "INCONCLUSIVE = could not be established.", small))

    # ---- 4. watermark ---------------------------------------------------------------------------------
    s.append(_SectionMarker("watermark_statistics"))
    s.append(Paragraph("4. Watermark recovery statistics and recipient rankings", h2))
    wm = r.get("watermark")
    if wm and "evaluations" in wm:
        evaluations = wm.get("evaluations") or []
        if not evaluations:
            s.append(_p("No watermark comparison was possible.", body))
        for evaluation in evaluations:
            source_title = evaluation.get("source_title", evaluation.get("source_id", "Unavailable"))
            source_kind = (
                "Attributed source"
                if evaluation.get("source_id") == r.get("focus_image_id")
                else "Candidate source (not attributed)"
            )
            s.append(_p(
                f"{source_kind}: '{source_title}'. Source outcome: "
                f"{evaluation.get('outcome', 'not recorded')}. Extraction: "
                f"{evaluation.get('extraction_method', 'not recorded')}. "
                f"Vote strength {evaluation.get('strength', 0):.2f}, "
                f"vote coherence {evaluation.get('coherence', 0):.2f}, usable blocks "
                f"{evaluation.get('usable_block_fraction', 0) * 100:.0f}%. "
                "Recovered payload bits are not retained; listed values are comparisons against registered recipient fingerprints.",
                body,
            ))
            rows = [["Recipient", "Matched bits", "Bit recovery accuracy", "Binomial p-value (uncorrected)"]]
            ranked = evaluation.get("ranked", [])
            for item in (ranked[:5] if concise else ranked):
                rows.append([
                    item["recipient_id"],
                    f"{item['matched_bits']}/{item['total_bits']}",
                    f"{item['bra']:.1f}%",
                    f"{item['p_value']:.2e}",
                ])
            if len(rows) > 1:
                s.append(_table(rows, [4.5 * cm, 3.5 * cm, 4 * cm, 4.5 * cm]))
            else:
                s.append(_p("No registered-recipient ranking was retained.", small))
            verdict = evaluation.get("verdict") or {}
            if verdict.get("p_value") is not None and verdict.get("margin") is not None:
                s.append(_p(
                    f"Decision statistics: best corrected p-value {verdict['p_value']:.2e}, "
                    f"margin to runner-up {verdict['margin']} bits. Chance level is about 50% (32/64 bits).",
                    small,
                ))
            if concise and len(ranked) > 5:
                s.append(_p(f"Showing 5 of {len(ranked)} ranked recipients.", small))
    elif wm:
        s.append(_p(f"Tested against original '{wm['image_id']}' ({wm.get('images_tried', 1)} candidate originals tried). Extraction: "
                    f"{wm.get('alignment', 'not recorded')}. "
                    + (f"Recovered payload: {wm['recovered_hex']}. " if wm.get("recovered_hex") else
                       "Recovered payload bits are not retained in the investigation record. ")
                    + f"Vote strength {wm.get('strength', 0):.2f}, "
                    f"vote coherence {wm.get('coherence', 0):.2f}, usable blocks {wm.get('usable_block_fraction', 0) * 100:.0f}%. "
                    f"p-values are Bonferroni-corrected for the number of candidates and extraction attempts.", body))
        rows = [["Recipient", "Matched bits", "Bit recovery accuracy", "Binomial p-value (uncorrected)"]]
        ranked = wm.get("ranked", [])
        for x in (ranked[:5] if concise else ranked):
            rows.append([x["recipient_id"], f"{x['matched_bits']}/{x['total_bits']}", f"{x['bra']:.1f}%", f"{x['p_value']:.2e}"])
        s.append(_table(rows, [4.5 * cm, 3.5 * cm, 4 * cm, 4.5 * cm]))
        vv = wm.get("verdict") or {}
        if vv.get("p_value") is not None and vv.get("margin") is not None:
            s.append(_p(f"Decision statistics: best corrected p-value {vv['p_value']:.2e}, margin to runner-up {vv['margin']} bits. "
                        "Chance level is about 50% (32/64 bits).", small))
        if concise and len(ranked) > 5:
            s.append(_p(f"Showing 5 of {len(ranked)} ranked candidates.", small))
    else:
        s.append(_p("No watermark comparison was possible.", body))

    # ---- 5. AI matching -------------------------------------------------------------------------------
    s.append(_SectionMarker("matching"))
    s.append(Paragraph("5. Pixel, SIFT and ResNet source matching", h2))
    available_matches = False
    for method, rows_ in r["matches"].items():
        if not rows_:
            continue
        available_matches = True
        data = [["Rank", "Original image", "Score", "Threshold*", "Above threshold?"]]
        shown = rows_[:3] if concise else rows_
        for i, x in enumerate(shown, 1):
            extra = f" ({x['inliers']} inliers)" if "inliers" in x else ""
            threshold = (
                (
                    f"{x['threshold']:g} inliers"
                    if method == "sift"
                    else f"{x['threshold']:.3f}"
                )
                + ("" if x.get("calibrated", False) else "*")
                if x.get("threshold") is not None
                else "n/a"
            )
            data.append([
                i,
                x["image_id"],
                f"{x['score']:.3f}{extra}",
                threshold,
                "yes" if x["known"] else "no",
            ])
        s.append(KeepTogether([_p(f"{method.upper()}" + (" (primary)" if method == r["primary_method"] else ""), body),
                               _table(data, [1.0 * cm, 5.2 * cm, 3.8 * cm, 3.0 * cm, 2.2 * cm]), Spacer(1, 3)]))
    if not available_matches:
        s.append(_p("Unavailable: no pixel, SIFT or ResNet match results were retained.", body))
    elif any(
        x.get("threshold") is not None and not x.get("calibrated", False)
        for rows_ in r["matches"].values()
        for x in rows_
    ):
        s.append(_p("* Default threshold; not calibrated for this registered-image set.", small))

    # ---- 6. modifications ----------------------------------------------------------------------------
    s.append(_SectionMarker("modifications"))
    s.append(Paragraph("6. Detected and suspected modifications", h2))
    if not mod:
        s.append(_p("Not performed: no registered original was identified.", body))
    else:
        al = mod["alignment"]
        if al["ok"]:
            g = al["geometry"]
            s.append(_p(f"Reference alignment: {al['inliers']} inliers, inlier ratio {al['inlier_ratio']:.2f}, reprojection RMSE "
                        f"{al['reproj_rmse']:.2f} px; scale {g['scale']:.3f}, rotation {g['rotation_deg']:+.2f} deg, perspective term "
                        f"{g['perspective']:.3f}, visible fraction {g['visible_fraction']:.2f}.", body))
        else:
            s.append(_p("Alignment failed: " + al["reason"], body))
        groups = _group_findings(mod["findings"])
        for key, title in [("confirmed", "CONFIRMED (measured directly)"), ("estimated", "ESTIMATED (fitted parameters)"),
                           ("suspected", "SUSPECTED (heuristic indicators - possible, not confirmed)"),
                           ("inconclusive", "INCONCLUSIVE")]:
            findings = groups[key][:5] if concise else groups[key]
            if findings:
                rows = [[title, ""]] + [[f["type"].replace("_", " "), f["summary"]] for f in findings]
                s.append(_table(_wrap_rows(rows, cell), [3.2 * cm, W - 3.2 * cm],
                                style=[("SPAN", (0, 0), (1, 0))]))
                s.append(Spacer(1, 4))
        nd = [f["type"].replace("_", " ") for f in groups["not_detected"]]
        if nd:
            s.append(_p("Not detected above the measurement floor: " + ", ".join(nd) + ".", small))
        for n in (mod.get("notes", [])[:3] if concise else mod.get("notes", [])):
            s.append(_p("- " + n, small))

    # ---- 7. crypto ----------------------------------------------------------------------------------
    s.append(_SectionMarker("cryptography"))
    s.append(Paragraph("7. Cryptographic verification and issuance record", h2))
    c = r["crypto"]
    status = "VALID" if c["ok"] else ("INVALID" if c["ok"] is False else "n/a")
    s.append(_p(f"Issuance record signature (Ed25519): {status} - {c['message']}", body))
    s.append(_p(c["scope_note"], small))
    if c.get("record"):
        rec = c["record"]
        keys = [k for k in ("image_id", "recipient_id", "fingerprint", "image_hash", "copy_hash", "timestamp",
                            "schema_version", "algorithms") if k in rec]
        if concise:
            keys = keys[:5]
        s.append(_table(_wrap_rows([["Field", "Value"]] + [[k, str(rec[k])] for k in keys], cell), [3.5 * cm, W - 3.5 * cm]))
    registry = (
        f"Registry-wide: {c['registry_valid']}/{c['registry_total']} records verify."
        if c.get("registry_total") is not None
        else "Registry-wide verification was not recorded."
    )
    s.append(_p(f"Stored original hash intact: {c.get('original_hash_ok')}   Issued copy hash intact: {c.get('copy_hash_ok')}   "
                f"{registry}", body))

    # ---- 8. forensics (ELA / EXIF) ------------------------------------------------------------------------
    s.append(_SectionMarker("metadata_forensics"))
    s.append(Paragraph("8. Metadata, ELA and EXIF analysis", h2))
    f = r["forensics"]
    if f.get("available"):
        s.append(_p(f"Format {f['format']}, mode {f['mode']}, {f['width']} x {f['height']} px. ELA max/mean error "
                    f"{f['ela_stats']['max_error']:.1f} / {f['ela_stats']['mean_error']:.2f}.", body))
    else:
        s.append(_p(f"Unavailable: {f.get('reason', 'forensic metadata was not recorded')}", body))
    observations = f.get("observations", [])
    for o in (observations[:3] if concise else observations):
        s.append(_p("- " + o, small))
    if f.get("exif"):
        max_exif = 6 if concise else 12
        s.append(_table(_wrap_rows([["EXIF tag", "Value"]] + [[k, v_] for k, v_ in list(f["exif"].items())[:max_exif]], cell),
                        [5 * cm, W - 5 * cm]))
    if f.get("ela_path") and Path(f["ela_path"]).exists():
        s += [Spacer(1, 4), _img(f["ela_path"], 8 * cm, 6 * cm), _p("ELA visualisation (indicator only, not proof).", small)]

    # ---- 9. confidence and limitations --------------------------------------------------------------------
    s.append(_SectionMarker("confidence_limitations"))
    s.append(Paragraph("9. Confidence, limitations and interpretation", h2))
    s.append(_p(
        "The stored evidence score is not a calibrated probability: an exact-copy verdict uses a "
        "100% exact-match score, a watermark attribution uses bit-recovery accuracy, and inconclusive "
        "results use zero. Interpret it only alongside the evidence and decision statistics above.",
        small,
    ))
    t = r.get("timings", {})
    if t:
        s.append(_p("Processing time: " + ", ".join(f"{k.replace('_s', '')} {x:.1f}s" for k, x in t.items()), small))
    for l in (LIMITATIONS[:3] if concise else LIMITATIONS):
        s.append(_p("- " + l, small))
    # ---- 10. what the result means and what to do next -------------------------------------------------------
    s.append(_SectionMarker("next_steps"))
    meaning, steps = next_steps(v)
    s.append(Paragraph("10. Recommended next steps", h2))
    s.append(_p(meaning, body))
    for x in (steps[:3] if concise else steps):
        s.append(_p("- " + x, small))
    filtered = []
    current_section = None
    for item in s:
        if isinstance(item, _SectionMarker):
            current_section = item.section
        elif current_section in selected_sections:
            filtered.append(item)
    if not filtered:
        raise ValueError("At least one report section must be selected")
    doc.build(filtered)
    return str(out_path)