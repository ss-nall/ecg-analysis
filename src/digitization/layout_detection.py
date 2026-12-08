"""ECG layout detection from the waveform mask: trace rows, their horizontal extent and calibration pulses.

Supported layouts are those present in the available data (others return ``layout = None`` = abstain):
  * ``3x4+1``: 3 rows x 4 columns of 2.5 s plus one 10 s rhythm strip (ECG-Image-Database D0 / D1).
  * ``6x1``: 6 full-width rows, one lead each (D2 Schiller pages: limb page or chest page).
  * ``12x1`` and ``3x4`` are recognised by row count but not validated on available data.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.signal import find_peaks

LAYOUT_BY_ROWS = {4: "3x4+1", 6: "6x1", 3: "3x4", 12: "12x1"}


def detect_rows(mask: np.ndarray, px_per_mm: float, min_coverage: float = 0.25, band_mm: float = 6.0) -> list[int]:
    """Baseline y (px) of each trace row: rows where ink is present across most of the chart width.

    Coverage counts the columns with ink within +-``band_mm``/2 of y (wide enough for baseline wander). Text lines
    are narrow or gappy and fall below ``min_coverage`` of the best row; trace rows run the full chart width.
    """
    band = max(3, int(band_mm * px_per_mm))
    near = cv2.dilate(mask.astype(np.uint8), np.ones((band, 1), np.uint8))
    cov = near.mean(axis=1)
    cov = np.convolve(cov, np.ones(band) / band, mode="same")
    edge = int(10 * px_per_mm)  # image borders, frame lines and photo edges are not trace rows
    cov[:edge] = cov[-edge:] = 0
    peaks, _ = find_peaks(cov, height=min_coverage * cov.max(), distance=int(12 * px_per_mm))
    return [int(p) for p in peaks if edge + 2 * px_per_mm < p < len(cov) - edge - 2 * px_per_mm]


def row_extent(mask: np.ndarray, y: int, px_per_mm: float, gap_mm: float = 6.0,
               band_mm: float = 10.0) -> tuple[int, int]:
    """First and last x of the longest run of trace columns within +-``band_mm`` of baseline ``y`` (gaps <
    ``gap_mm`` bridged). The band is wide because baselines wander; rows are ~35 mm apart.

    Not a trace-following walk: in 3x4 layouts the trace jumps vertically at every column boundary (a new lead
    starts at its own level), so continuity cannot define a row. Ink fragments next to a row end can lengthen it;
    ``detect_layout``'s length check then flags the image.
    """
    band = int(band_mm * px_per_mm)
    cols = mask[max(0, y - band): y + band].any(axis=0).astype(np.uint8)
    k = int(gap_mm * px_per_mm) | 1
    cols = cv2.morphologyEx(cols.reshape(1, -1), cv2.MORPH_CLOSE, np.ones((1, k), np.uint8)).ravel()
    edges = np.flatnonzero(np.diff(np.r_[0, cols, 0]))
    runs = edges.reshape(-1, 2)
    if not len(runs):
        return 0, 0
    a, b = runs[np.argmax(runs[:, 1] - runs[:, 0])]
    return int(a), int(b)


def find_calibration_pulse(mask: np.ndarray, y: int, x_start: int, px_per_mm: float) -> dict | None:
    """Rectangular 1 mV pulse at the left of a row, found as two vertical edges 7-13 mm tall, 2-12 mm apart,
    with equal heights and level tops (a QRS complex rarely matches both). Works when the pulse touches the trace.

    Returns its x-range (px) and height/width in mm (height mm = printed gain in mm/mV), or None.
    """
    pm = px_per_mm
    y0, x0 = max(0, int(y - 14 * pm)), max(0, int(x_start - 3 * pm))
    sub = mask[y0:int(y + 2 * pm), x0:int(x_start + 22 * pm)]
    if sub.size == 0:
        return None
    length, top = np.zeros(sub.shape[1]), np.zeros(sub.shape[1])
    for x in range(sub.shape[1]):
        e = np.flatnonzero(np.diff(np.r_[0, sub[:, x].astype(np.int8), 0])).reshape(-1, 2)
        if len(e):
            k = np.argmax(e[:, 1] - e[:, 0])
            length[x], top[x] = e[k, 1] - e[k, 0], e[k, 0]
    tall = (length >= 7 * pm) & (length <= 13.5 * pm)
    g = np.flatnonzero(np.diff(np.r_[0, tall.astype(np.int8), 0])).reshape(-1, 2)  # groups of tall columns
    for i in range(len(g) - 1):
        a, b = g[i], g[i + 1]
        gap = b[0] - a[1]
        ha, hb = length[a[0]:a[1]].max(), length[b[0]:b[1]].max()
        ta, tb = top[a[0]:a[1]].min(), top[b[0]:b[1]].min()
        if 2 * pm <= gap + (a[1] - a[0]) <= 12 * pm and abs(ha - hb) <= 0.15 * max(ha, hb) and abs(ta - tb) <= pm:
            # x1 = centre of the falling edge: where the trace (and t = 0) starts, not the stroke's outer side
            return {"x0": int(x0 + a[0]), "x1": int(x0 + (b[0] + b[1]) // 2), "y_top": int(y0 + min(ta, tb)),
                    "height_mm": float(max(ha, hb) / pm), "width_mm": float((b[1] - a[0]) / pm)}
    return None


def _is_trace_row(mask: np.ndarray, row: dict, px_per_mm: float, max_flat_share: float = 0.995,
                  max_thick_mm: float = 1.5) -> bool:
    """A real trace row is thin (median ink per column <= ``max_thick_mm``) and not ruler-straight (it leaves the
    baseline at every QRS and T wave). Rejects paper edges, frames, grid lines and textured background."""
    band = int(4 * px_per_mm)
    sub = mask[max(0, row["y"] - band): row["y"] + band, row["x_start"]:row["x_end"]]
    has = sub.any(axis=0)
    if has.sum() < 10:
        return False
    if np.median(sub.sum(axis=0)[has]) > max_thick_mm * px_per_mm:
        return False
    idx = np.arange(sub.shape[0])[:, None]
    top = np.where(sub, idx, sub.shape[0]).min(axis=0)[has]
    bot = np.where(sub, idx, -1).max(axis=0)[has]
    mid = (top + bot) / 2
    flat = ((bot - top) <= px_per_mm) & (np.abs(mid - np.median(mid)) <= 0.5 * px_per_mm)
    return bool(flat.mean() < max_flat_share)


def detect_layout(mask: np.ndarray, px_per_mm: float, expected_row_mm: float = 250.0,
                  row_tolerance: float = 0.08) -> dict:
    """Rows, their extents and calibration pulses, the layout name (None = unsupported, abstain) and a scale check.

    ``scale_ok`` is False when the median row length is more than ``row_tolerance`` away from ``expected_row_mm``:
    then the grid scale (or the rows) is wrong and amplitudes/timing must not be trusted.
    """
    rows = []
    for y in detect_rows(mask, px_per_mm):
        a, b = row_extent(mask, y, px_per_mm)
        pulse = find_calibration_pulse(mask, y, a, px_per_mm)
        start = pulse["x1"] if pulse and pulse["x1"] < b else a  # the signal starts at the pulse's falling edge
        rows.append({"y": y, "x_start": int(start), "x_end": b, "length_mm": (b - start) / px_per_mm, "pulse": pulse})
    rows = [r for r in rows if _is_trace_row(mask, r, px_per_mm)]
    if rows:  # header text, QR codes and footers make short "rows"; trace rows share the longest length
        longest = max(r["length_mm"] for r in rows)
        rows = [r for r in rows if r["length_mm"] >= 0.6 * longest]
    lengths = [r["length_mm"] for r in rows]
    # standard printouts give every row the same paper length: 250 mm (10 s at 25 mm/s or 5 s at 50 mm/s)
    scale_ok = bool(rows) and abs(np.median(lengths) / expected_row_mm - 1) <= row_tolerance
    return {"rows": rows, "n_rows": len(rows), "layout": LAYOUT_BY_ROWS.get(len(rows)),
            "row_length_mm": float(np.median(lengths)) if rows else np.nan, "scale_ok": scale_ok}
