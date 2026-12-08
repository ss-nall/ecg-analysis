"""Pixel-to-time and pixel-to-voltage calibration, measured on the page itself.

Time: each row prints a known duration (its layout template: 10 s for 3x4+1 rows, 5 s for Schiller 6x1 rows), so
seconds per mm = row duration / measured row length. This also absorbs grid-scale errors (a photo whose grid was
read 4 % too coarse gives 4 % longer rows, and the same 4 % is divided out).
Voltage: the 1 mV calibration pulse height, minus the ink line width (the pulse's edge runs include the stroke).
Measured on the same scaled image, so the same scale error cancels. Without a pulse the gain is *assumed* to be the
standard 10 mm/mV corrected by the row-length scale, and flagged (``gain_source = "assumed"``).
The pulse width (0.2 s by convention) is used only as a cross-check of the time scale, not to set it.
"""
from __future__ import annotations

import numpy as np

STANDARD_SPEEDS = (12.5, 25.0, 50.0)   # mm/s
STANDARD_GAINS = (2.5, 5.0, 10.0, 20.0)  # mm/mV
PULSE_S = 0.2


def line_thickness_mm(mask: np.ndarray, rows: list[dict], px_per_mm: float) -> float:
    """Median vertical ink thickness along the rows, from columns holding exactly one thin run (flat trace)."""
    band = int(4 * px_per_mm)
    th = []
    for r in rows:
        sub = mask[max(0, r["y"] - band): r["y"] + band, r["x_start"]:r["x_end"]:5]
        for col in sub.T:
            e = np.flatnonzero(np.diff(np.r_[0, col.astype(np.int8), 0])).reshape(-1, 2)
            if len(e) == 1 and e[0, 1] - e[0, 0] <= 1.5 * px_per_mm:
                th.append(e[0, 1] - e[0, 0])
    return float(np.median(th) / px_per_mm) if th else np.nan


def _snap(v: float, options: tuple, tol: float = 0.1) -> float | None:
    """Nearest standard value within ``tol`` (relative), else None."""
    if not np.isfinite(v):
        return None
    best = min(options, key=lambda o: abs(v / o - 1))
    return best if abs(v / best - 1) <= tol else None


def estimate_calibration(mask: np.ndarray, layout: dict, boxes: list[dict], px_per_mm: float,
                         default_gain: float = 10.0, expected_row_mm: float = 250.0) -> dict:
    """Per-row conversion factors plus page-level nominal paper speed and gain.

    Returns ``rows`` (list aligned with ``layout["rows"]``: ``s_per_mm``, ``mm_per_mv``, ``gain_source``), the
    nominal ``paper_speed_mm_s`` / ``gain_mm_per_mv`` (snapped to a standard value, None if none fits), the
    measured ``line_mm``, and ``pulse_width_s`` (should be ~0.2 s; a large deviation means the time scale is wrong).
    """
    thick = line_thickness_mm(mask, layout["rows"], px_per_mm)
    t = thick if np.isfinite(thick) else 0.0
    scale = layout["row_length_mm"] / expected_row_mm  # page-scale error (1 = grid read correctly)
    out_rows, speeds, gains, widths = [], [], [], []
    for i, r in enumerate(layout["rows"]):
        own = [b for b in boxes if b["row"] == i]
        dur = (max(b["t1_s"] for b in own) - min(b["t0_s"] for b in own)) if own else np.nan
        s_per_mm = dur / r["length_mm"] if r["length_mm"] > 0 else np.nan
        p = r["pulse"]
        if p:
            mm_per_mv, src = p["height_mm"] - t, "pulse"
            widths.append((p["width_mm"] - t) * s_per_mm)
        else:
            mm_per_mv, src = default_gain * scale, "assumed"
        out_rows.append({"s_per_mm": s_per_mm, "mm_per_mv": mm_per_mv, "gain_source": src})
        speeds.append(1 / s_per_mm / scale if s_per_mm else np.nan)  # speed on correctly scaled paper
        gains.append(mm_per_mv / scale)
    measured = [g for g, r in zip(gains, out_rows) if r["gain_source"] == "pulse"]
    return {"rows": out_rows, "line_mm": thick, "page_scale": scale,
            "paper_speed_mm_s": _snap(float(np.nanmedian(speeds)), STANDARD_SPEEDS) if speeds else None,
            "gain_mm_per_mv": _snap(float(np.median(measured)), STANDARD_GAINS) if measured else None,
            "gain_source": "pulse" if measured else "assumed",
            "pulse_width_s": float(np.median(widths)) if widths else np.nan}
