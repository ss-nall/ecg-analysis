"""Waveform extraction: one vertical position per pixel column, following the trace by continuity.

Output is in paper millimetres (time_mm, amp_mm, baseline = median); conversion to seconds and millivolts
needs paper speed and gain and belongs to reconstruction (Milestone 4).
"""
from __future__ import annotations

import numpy as np


def _runs(col: np.ndarray) -> np.ndarray:
    e = np.flatnonzero(np.diff(np.r_[0, col.astype(np.int8), 0]))
    return e.reshape(-1, 2)  # [start, end) per run


def trace_box(mask: np.ndarray, box: dict, px_per_mm: float, edge_mm: float = 0.6) -> dict:
    """Trace one lead box. Returns time_mm (from the box's left edge, increasing), amp_mm, coverage (share of
    columns with trace ink) and max_gap_mm (longest stretch of columns without it: a missing waveform segment).

    Per column the ink run nearest to the previous point is chosen, so lead labels, neighbouring rows and specks
    are skipped. A thin run gives its centre. A tall run is a stroke: if the previous point lies inside it, the
    trace continues to its end in the current direction of travel; otherwise its near end and far end are both
    emitted (half a pixel apart). This keeps QRS peaks at full height without zigzag. Columns showing the same
    stroke again (strokes are several px wide) are skipped; past 1 mm the value reached is held. ``edge_mm`` at
    both ends is skipped, and so is a tall stroke before the first point (column-separator ticks).
    """
    e = int(edge_mm * px_per_mm)
    y0, y1 = box["y0"], box["y1"]
    sub = mask[y0:y1]
    thick = px_per_mm  # ~1 mm: longer runs are strokes, not line thickness
    prev, last, direction = box["y"] - y0, None, 0  # direction: -1 up the image, +1 down
    t, ys, n_cols, missing = [], [], 0, []
    for x in range(box["x0"] + e, box["x1"] - e):
        n_cols += 1
        r = _runs(sub[:, x]) if 0 <= x < mask.shape[1] else np.zeros((0, 2), int)
        if not len(r):
            missing.append(x)
            continue
        dist = np.where(prev < r[:, 0], r[:, 0] - prev, np.where(prev >= r[:, 1], prev - r[:, 1] + 1, 0))
        if dist.min() > 15 * px_per_mm:  # nothing plausible near the trace: leave a gap
            missing.append(x)
            continue
        a, b = r[np.argmin(dist)]
        if not t and b - a > thick:  # a tall stroke before any trace point is the column-separator tick
            continue
        if b - a <= thick:
            y = (a + b - 1) / 2
            direction = np.sign(y - prev) or direction
            t.append(x); ys.append(y); prev = y
        elif last is not None and min(b, last[1]) - max(a, last[0]) > 0.8 * (b - a):
            if t and x - t[-1] >= px_per_mm:  # same stroke for > 1 mm (thick blob): hold, so no false gap
                t.append(x); ys.append(prev)
        elif a <= prev <= b - 1:  # slanted stroke continuing through this column: go on in the same direction
            y = (a if direction < 0 else b - 1) if direction else (a if prev - a > b - 1 - prev else b - 1)
            direction = np.sign(y - prev) or direction
            t.append(x); ys.append(y); prev = y
        else:  # a new stroke starting away from the previous point: emit its near end, then its far end
            near, far = (a, b - 1) if abs(a - prev) <= abs(b - 1 - prev) else (b - 1, a)
            t += [x, x + 0.5]; ys += [near, far]; prev = far
            direction = np.sign(far - near)
        last = (a, b)
    t, ys = np.asarray(t, float), np.asarray(ys, float)
    amp = -(ys - np.median(ys)) / px_per_mm if len(ys) else ys
    m = np.asarray(missing)  # longest run of consecutive columns without trace ink
    runs = np.diff(np.flatnonzero(np.diff(np.r_[-2, m, -2]) != 1)) if len(m) else np.zeros(1)
    return {"time_mm": (t - box["x0"]) / px_per_mm, "amp_mm": amp, "coverage": 1 - len(m) / max(n_cols, 1),
            "max_gap_mm": float(runs.max()) / px_per_mm}


def fill_gaps(v: np.ndarray) -> np.ndarray:
    """Linear interpolation over NaN gaps (edges held)."""
    ok = np.isfinite(v)
    return np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok]) if ok.any() else v
