"""End-to-end ECG image digitisation used by the notebook and the backend.

image correction -> waveform mask -> layout -> lead boxes -> per-lead traces in paper mm (Milestone 3)
-> calibration (mm -> s and mV, measured on the page) -> 12-lead signal on a uniform time grid (Milestone 4).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from src.digitization.calibration import estimate_calibration
from src.digitization.layout_detection import detect_layout
from src.digitization.lead_detection import detect_leads
from src.digitization.segmentation import waveform_mask
from src.digitization.waveform_tracing import trace_box
from src.preprocessing.image_cleaning import preprocess_image
from src.preprocessing.quality_assessment import image_quality_metrics
from src.preprocessing.signal_cleaning import STANDARD_LEADS

MAX_GAP_S = 0.04        # a longer untraced stretch could hide a QRS complex: lead marked invalid
MAX_GAP_FRACTION = 0.1


def box_to_signal(box: dict, row_cal: dict, fs: float) -> dict:
    """One traced box -> samples on the record's time grid (``t0_s`` .. ``t1_s``) in mV.

    Missing segments (columns without trace ink, from ``trace_box``) are filled linearly; ``valid`` = continuity
    check passed (longest gap <= ``MAX_GAP_S``, missing share <= ``MAX_GAP_FRACTION``). The baseline is the trace
    median (a printout carries no absolute DC level).
    """
    i0, i1 = int(round(box["t0_s"] * fs)), int(round(box["t1_s"] * fs))
    grid = np.arange(i0, i1) / fs
    gap_s, gap_frac = box["max_gap_mm"] * row_cal["s_per_mm"], 1 - box["coverage"]
    out = {"i0": i0, "values": np.full(len(grid), np.nan, np.float32), "gap_fraction": gap_frac,
           "max_gap_s": gap_s, "valid": False}
    if len(box["time_mm"]) < 10 or not np.isfinite(row_cal["s_per_mm"]) or not np.isfinite(row_cal["mm_per_mv"]):
        return out
    t = box["t0_s"] + box["time_mm"] * row_cal["s_per_mm"]
    t, k = np.unique(t, return_index=True)
    v = box["amp_mm"][k] / row_cal["mm_per_mv"]
    out.update(values=np.interp(grid, t, v).astype(np.float32),
               valid=bool(gap_s <= MAX_GAP_S and gap_frac <= MAX_GAP_FRACTION))
    return out


def reconstruct_signal(leads: list[dict], calibration: dict, fs: float = 500.0, duration_s: float = 10.0
                       ) -> tuple[np.ndarray, dict]:
    """Traced lead boxes + calibration -> ``[duration_s * fs, 12]`` float32 mV in ``STANDARD_LEADS`` order.

    Samples a lead was not printed for are NaN (a 3x4 page shows each lead for 2.5 s only; II also has a 10 s
    rhythm strip, which takes precedence). Leads failing the continuity check are left NaN and reported. An
    inverted print ("-aVR") is turned back into aVR.
    Returns the signal and ``{lead: {"valid", "gap_fraction", "max_gap_s", "seconds"}}`` for every traced box.
    """
    n = int(round(duration_s * fs))
    sig = np.full((n, len(STANDARD_LEADS)), np.nan, np.float32)
    names = [l.upper() for l in STANDARD_LEADS]
    report = {}
    for b in sorted(leads, key=lambda b: b["t1_s"] - b["t0_s"]):  # longest box (rhythm strip) written last
        r = box_to_signal(b, calibration["rows"][b["row"]], fs)
        name, sign = (b["lead"][1:], -1) if b["lead"].startswith("-") else (b["lead"], 1)
        report[f"{b['lead']} r{b['row']}c{b['col']}"] = {k: r[k] for k in ("valid", "gap_fraction", "max_gap_s")} | {
            "seconds": b["t1_s"] - b["t0_s"]}
        if not r["valid"]:
            continue
        j, i0 = names.index(name.upper()), r["i0"]
        vals = sign * r["values"][: max(0, n - i0)]
        sig[i0:i0 + len(vals), j] = vals
    return sig, report


def digitize_image(path_or_img, px_per_mm: float = 10.0, page: str | None = None, keep_images: bool = False,
                   fs: float = 500.0) -> dict:
    """Run the image pipeline and reconstruct the signal (``out["signal"]``: [10 s * fs, 12] mV, NaN = not printed
    or failed continuity; ``out["calibration"]``; ``out["lead_report"]``). ``status``: "ok", or no_grid / no_layout / needs_page (abstain, no leads), or
    scale_check (leads returned but row length disagrees with the layout: timing/amplitude untrustworthy).

    ``page`` ("limb"/"chest") is needed only for single-column 6x1 pages, whose lead identity is not printed in
    a machine-readable way. With ``keep_images`` the corrected image and masks are returned for visualisation.
    """
    img, info = preprocess_image(path_or_img if isinstance(path_or_img, np.ndarray) else Path(path_or_img), px_per_mm)
    out = {"info": info, "quality": image_quality_metrics(img), "status": "ok", "layout": None, "leads": []}
    if keep_images:
        out["image"] = img
    if not info["grid_found"]:
        out["status"] = "no_grid"
        return out
    mask, minfo = waveform_mask(img, px_per_mm)
    info.update(minfo)
    lay = detect_layout(mask, px_per_mm)
    out["layout"] = lay
    if keep_images:
        out["mask"] = mask
    if lay["layout"] is None:
        out["status"] = "no_layout"
        return out
    if not lay["scale_ok"]:
        out["status"] = "scale_check"  # traces are still returned for inspection, but flagged
    boxes = detect_leads(lay, mask.shape, px_per_mm, page)
    if not boxes:
        out["status"] = "needs_page"  # 6x1 page: limb or chest page must be given
        return out
    out["leads"] = [{**box, **trace_box(mask, box, px_per_mm)} for box in boxes]
    out["calibration"] = estimate_calibration(mask, lay, boxes, px_per_mm)
    duration = max(b["t1_s"] for b in boxes)
    out["signal"], out["lead_report"] = reconstruct_signal(out["leads"], out["calibration"], fs, duration)
    return out
