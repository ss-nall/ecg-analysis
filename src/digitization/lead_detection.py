"""Lead identification: map detected rows/columns to lead names with a layout template.

Lead names are taken from the layout's standard print order, not read from the page (no OCR engine is used).
``6x1`` pages exist as a limb page and a chest page; which one cannot be told from geometry, so the caller must
give ``page`` ("limb" / "chest"). Without it no boxes are returned (identity unknown, the caller abstains).
Each box also carries its time window in seconds *within the printed record*, used for evaluation.
"""
from __future__ import annotations

TEMPLATES = {
    # rows of (lead, start_s, end_s); rhythm strip = full 10 s
    "3x4+1": [[("I", 0, 2.5), ("aVR", 2.5, 5), ("V1", 5, 7.5), ("V4", 7.5, 10)],
              [("II", 0, 2.5), ("aVL", 2.5, 5), ("V2", 5, 7.5), ("V5", 7.5, 10)],
              [("III", 0, 2.5), ("aVF", 2.5, 5), ("V3", 5, 7.5), ("V6", 7.5, 10)],
              [("II", 0, 10)]],
    "3x4": [[("I", 0, 2.5), ("aVR", 2.5, 5), ("V1", 5, 7.5), ("V4", 7.5, 10)],
            [("II", 0, 2.5), ("aVL", 2.5, 5), ("V2", 5, 7.5), ("V5", 7.5, 10)],
            [("III", 0, 2.5), ("aVF", 2.5, 5), ("V3", 5, 7.5), ("V6", 7.5, 10)]],
    # Schiller (D2) Cabrera order, 5 s at 50 mm/s; "-aVR" is printed inverted
    "6x1:limb": [[(l, 0, 5)] for l in ["aVL", "I", "-aVR", "II", "aVF", "III"]],
    "6x1:chest": [[(l, 0, 5)] for l in ["V1", "V2", "V3", "V4", "V5", "V6"]],
    "12x1": [[(l, 0, 10)] for l in ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]],
}


def detect_leads(layout: dict, img_shape: tuple[int, int], px_per_mm: float, page: str | None = None) -> list[dict]:
    """One box per printed lead segment: lead, row, col, x0/x1 (trace columns), y (baseline), y0/y1 (search band).

    The search band spans to the neighbouring baselines, because large QRS complexes cross into the next row;
    tracing keeps to the right trace by continuity.
    """
    name = layout["layout"]
    tmpl = TEMPLATES.get(f"{name}:{page}" if name == "6x1" else name)
    if tmpl is None:  # unsupported layout, or a 6x1 page without its page type: lead identity unknown
        return []
    rows = layout["rows"]
    ys = [r["y"] for r in rows]
    boxes = []
    for i, r in enumerate(rows):
        y0 = ys[i - 1] if i else max(0, int(r["y"] - 25 * px_per_mm))
        y1 = ys[i + 1] if i + 1 < len(ys) else min(img_shape[0], int(r["y"] + 25 * px_per_mm))
        segs = tmpl[i]
        span, start = r["x_end"] - r["x_start"], segs[0][1]
        total = segs[-1][2] - start
        for j, (lead, t0, t1) in enumerate(segs):
            boxes.append({"lead": lead, "row": i, "col": j,
                          "x0": int(round(r["x_start"] + (t0 - start) / total * span)),
                          "x1": int(round(r["x_start"] + (t1 - start) / total * span)),
                          "y": r["y"], "y0": int(y0), "y1": int(y1), "t0_s": t0, "t1_s": t1})
    return boxes


def printed_view(x, fs: float, lead_names: list[str], layout: str = "3x4+1"):
    """What a printed page of ``layout`` keeps of a full recording ``x [samples, leads]``: other samples become NaN.

    The same gaps a reconstruction of that page has, without any digitisation error (Experiment B', notebook 19).
    """
    import numpy as np
    out = np.full(np.shape(x), np.nan, dtype=np.float32)
    for row in TEMPLATES[layout]:
        for lead, t0, t1 in row:
            if lead in lead_names:
                j = lead_names.index(lead)
                out[int(t0 * fs):int(t1 * fs), j] = np.asarray(x)[int(t0 * fs):int(t1 * fs), j]
    return out


def printed_copies(signals, fs: float, band_hz: tuple[float, float], layout: str = "3x4+1"):
    """Cleaned ``[n, samples, 12]`` mV records -> what the app's model input would be for a page of ``layout``.

    Same steps as ``clean_ecg`` on a reconstructed page: gaps from ``printed_view``, ``fill_nans``, band-pass.
    Used to train and validate with the printed-layout gaps (Experiment B').
    """
    import numpy as np
    from src.preprocessing.signal_cleaning import bandpass, fill_nans
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    out = np.stack([fill_nans(printed_view(x, fs, leads, layout))[0] for x in signals])
    return bandpass(out.transpose(1, 0, 2), fs, *band_hz).transpose(1, 0, 2).astype(np.float32)  # filter along time
