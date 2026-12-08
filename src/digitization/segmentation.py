"""Waveform pixel segmentation: separate trace ink from grid lines, paper and small specks.

Works on images corrected by ``preprocess_image`` (illumination-normalised, ``px_per_mm`` known).
Grid ink is coloured (red/pink), trace ink is black/blue/grey, so ``255 - max(B, G, R)`` keeps the trace and
drops a coloured grid. Where the grid is dark too (photos, dark tints, black-and-white scans), the trace is still the
darkest ink, and the grid is made of long straight lines; ``waveform_mask`` uses these in a checked cascade.
Text is not removed here: tracing follows trace continuity, which skips labels (see waveform_tracing).
"""
from __future__ import annotations

import cv2
import numpy as np

from src.preprocessing.image_cleaning import darkness


def _grid_lines(m: np.ndarray, px_per_mm: float, h_mm: float, v_mm: float) -> np.ndarray:
    """Pixels on straight horizontal lines >= ``h_mm`` or vertical lines >= ``v_mm`` long: grid, not ECG."""
    m = m.astype(np.uint8)
    h = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((1, int(h_mm * px_per_mm)), np.uint8))
    v = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((int(v_mm * px_per_mm), 1), np.uint8))
    return (h | v).astype(bool)


def _solid_blobs(m: np.ndarray, px_per_mm: float, min_mm: float = 2.0) -> np.ndarray:
    """Solid ink areas at least ``min_mm`` thick (redaction boxes, QR codes, logos): a trace is < 1 mm thick."""
    k = int(min_mm * px_per_mm)
    core = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    return cv2.dilate(core, np.ones((5, 5), np.uint8)).astype(bool)


def _hysteresis(d: np.ndarray, high: float, low_ratio: float = 0.5) -> np.ndarray:
    """Pixels >= ``high``, plus pixels >= ``low_ratio * high`` connected to them (keeps faint, thin trace parts)."""
    weak = (d >= low_ratio * high).astype(np.uint8)
    n, lab = cv2.connectedComponents(weak, connectivity=8)
    has_strong = np.zeros(n, bool)
    has_strong[np.unique(lab[d >= high])] = True
    has_strong[0] = False
    return has_strong[lab]


def _despeckle(m: np.ndarray, min_px: float) -> np.ndarray:
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    return keep[lab]


def waveform_mask(img: np.ndarray, px_per_mm: float, min_thr: int = 70, max_ink_frac: float = 0.03,
                  min_area_mm2: float = 0.3) -> tuple[np.ndarray, dict]:
    """Boolean mask of trace pixels and the stage that produced it.

    A trace covers ~1-2% of a chart; a grid that leaks into the mask covers 5-12%. Stages, first one whose ink
    fraction is below ``max_ink_frac`` wins:
      1. ``colour``: dark ink by ``255 - max(B,G,R)`` above Otsu, with hysteresis so faint thin stretches of trace
         that touch dark ones are kept (drops coloured grids), minus very long straight
         lines (>= 60 mm horizontal / 20 mm vertical; an ECG baseline is never that long and straight).
      2. ``darkest``: a second Otsu within the dark ink (the trace is darker than a grid darkened by a photo or
         tinted dark), with hysteresis down to the stage-1 threshold when the grid is faint (scans print the trace
         unevenly), minus the same long lines.
      3. ``geometry``: for black-and-white scans whose grid is as black as the trace: a small opening removes the
         thinner grid lines, then shorter straight lines (25 mm / 12 mm) go. Short flat stretches of trace can be
         lost; tracing bridges such gaps.
    Solid ink blobs (redaction boxes, QR codes) are removed first in every stage.
    """
    d = darkness(img)
    otsu, _ = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    min_px = min_area_mm2 * px_per_mm ** 2
    m = _hysteresis(d, max(min_thr, otsu))
    m &= ~_solid_blobs(m, px_per_mm)
    m1 = _despeckle(m & ~_grid_lines(m, px_per_mm, 60, 20), min_px)
    if m1.mean() <= max_ink_frac:
        return m1, {"mask_stage": "colour", "ink_frac": float(m1.mean())}
    t2, _ = cv2.threshold(d[m].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU) if m.any() else (255, 0)
    # hysteresis keeps faint trace parts touching dark ones, but only where the grid is faint (stage-1 ink just
    # over the limit, e.g. scans): with a dark grid (photos, green grid) it reconnects grid fragments to the trace
    cands = [_hysteresis(d, t2, low_ratio=max(min_thr, otsu) / max(t2, 1))] if m.mean() <= 2 * max_ink_frac else []
    for m2 in (*cands, d >= t2):
        m2 = m2 & ~_solid_blobs(m2, px_per_mm)
        m2 = _despeckle(m2 & ~_grid_lines(m2, px_per_mm, 60, 20), min_px)
        if m2.mean() <= max_ink_frac:
            return m2, {"mask_stage": "darkest", "ink_frac": float(m2.mean())}
    base = m if m1.mean() <= m2.mean() * 2 else m2  # black-and-white: stage 2 cannot separate, use stage 1 ink
    k = max(3, int(round(0.3 * px_per_mm)))  # grid lines are thinner than the trace: an opening removes them
    thick = cv2.morphologyEx(base.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).astype(bool)
    m3 = _despeckle(thick & ~_grid_lines(thick, px_per_mm, 25, 12), min_px)
    return m3, {"mask_stage": "geometry", "ink_frac": float(m3.mean())}


def lead_masks(mask: np.ndarray, boxes: list[dict]) -> np.ndarray:
    """Integer label image: pixel = 1 + index of the lead box it belongs to (0 = none). For visualisation."""
    out = np.zeros(mask.shape, np.int16)
    for i, b in enumerate(boxes):
        sl = (slice(b["y0"], b["y1"]), slice(b["x0"], b["x1"]))
        out[sl][mask[sl] & (out[sl] == 0)] = i + 1
    return out
