"""Downloadable PDF report of one analysis (findings, measurements, uncertainty, limitations, guidance, disclaimer)."""
from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

LIMITATIONS = [
    "Developed and tested on one public dataset (PTB-XL, Germany); performance elsewhere may be lower.",
    "Signals rebuilt from images lose detail; scans and phone photos are less accurate than digital ECGs.",
    "Five broad categories only; many conditions (e.g. most arrhythmias) are not assessed.",
    "Probabilities are calibrated on development data and may not match your population.",
    "Explanations show what the model relied on, not proof of a finding.",
    "Clinical wording and urgency rules have not yet been reviewed by a cardiologist.",
]


def build_report(result: dict, status: dict, folder: Path) -> bytes:
    ss = getSampleStyleSheet()
    h, p, small = ss["Heading2"], ss["BodyText"], ss["BodyText"].clone("small", fontSize=8, leading=10)
    it, u = result.get("interpretation") or {}, result.get("urgency") or {}
    el = [Paragraph("CardioLens ECG analysis report (research prototype)", ss["Title"]),
          Paragraph(f"Analysis {status['analysis_id'][:8]} · generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC", small),
          Spacer(1, 6),
          Paragraph(f"<b>Important:</b> {it.get('disclaimer', '')}", p), Spacer(1, 6)]
    if u:
        col = {"emergency": "#b00020", "prompt": "#b26a00", "routine": "#1f4e79"}[u["level"]]
        el += [Paragraph("Guidance", h), Paragraph(f'<font color="{col}"><b>{u["level"].upper()}</b></font>: {u["advice"]}', p),
               Paragraph(u["no_reassurance"], p)]
    el += [Paragraph("ECG findings", h)]
    if status["status"] != "complete":
        el.append(Paragraph(f"<b>Not assessed.</b> {status.get('reason') or ''}", p))
    else:
        el += [Paragraph(f"<b>{it['headline']}</b>", p), Paragraph(it["summary"], p)]
        for f in it["findings"]:
            el.append(Paragraph(f"<b>{f['title']}</b> (model probability {f['probability']:.0%}). {f['explanation']} "
                                f"<i>What it does not mean:</i> {f['not_meaning']}", p))
        a = result.get("assessment") or {}
        if a:
            el.append(Paragraph(f"Model uncertainty: {a['uncertainty']:.2f} (abstains above the 90th percentile of "
                                f"development cases){' - this ECG is among the uncertain cases' if a.get('abstain') else ''}.", p))
    rows = [["Measurement", "Value", "Usual range", "Note"]]
    for m in it.get("measurements", []):
        if m["key"] != "flags":
            rows.append([m["label"], "-" if m["value"] is None else f"{m['value']:g} {m['unit']}", m["reference"],
                         Paragraph(m["note"], small)])
    if len(rows) > 1:
        t = Table(rows, colWidths=[3.5 * cm, 2.6 * cm, 3 * cm, 7.5 * cm])
        t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                               ("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        el += [Paragraph("Measurements", h), t]
    if (folder / "waveforms.png").exists():
        el += [Paragraph("Reconstructed ECG", h), Image(str(folder / "waveforms.png"), width=17 * cm, height=15.5 * cm)]
    el += [Paragraph("Limitations", h)] + [Paragraph("• " + x, small) for x in [result.get("notice")] + LIMITATIONS if x]
    el += [Paragraph("Recommended follow-up", h),
           Paragraph("Discuss this report with a qualified clinician, who can review the original ECG together with "
                     "your symptoms and history. Do not change any treatment based on this report.", p),
           Spacer(1, 6), Paragraph(f"Content: {it.get('review_status', '')} Urgency rules: {u.get('review_status', '')}", small)]
    buf = BytesIO()
    SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm, topMargin=1.5 * cm,
                      bottomMargin=1.5 * cm, title="CardioLens report").build(el)
    return buf.getvalue()
