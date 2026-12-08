"""ECG image correction shared by the notebook and the backend.

``preprocess_image``: load (image or PDF) -> paper boundary + perspective correction -> rotation correction
-> illumination / shadow normalisation -> grid detection -> rescale so that 1 mm of ECG paper = ``px_per_mm`` px.
Every step is reported in ``info`` so a failed step is visible, never silent. Classical OpenCV only: the
ECG-Image-Database ships no pixel or box annotations to train a learned model on.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

WORK_MAX_SIDE = 2400  # analysis resolution cap; keeps 4000-7000 px photos/scans fast


def load_image(path: str | Path, pdf_dpi: int = 200) -> np.ndarray:
    """BGR uint8 image. PDFs: first page rendered with PyMuPDF."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        import pymupdf
        with pymupdf.open(path) as doc:
            pix = doc[0].get_pixmap(dpi=pdf_dpi, alpha=False)
        img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"unreadable image: {path.name}")
    return img


def _resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def find_paper_quads(img: np.ndarray, min_frac: float = 0.2, max_frac: float = 0.97,
                     border_frac: float = 0.5, max_contrast: float = 0.5) -> list[tuple[str, np.ndarray]]:
    """Candidate corners (tl, tr, br, bl) of the printed ECG chart area (grid region); [] when it fills the frame.

    The region is the largest area dense in thin dark lines (grid + trace), so it works on any background: wood, a
    white wall or a monitor bezel (brightness alone fails when paper and background are both white). When it covers
    more than ``border_frac`` of the image border, or the outside is nearly as line-dense as the inside
    (``max_contrast``), the chart fills the frame (render, scan): no candidates.
    Two candidates: a 4-corner polygon fit (perspective) and the minimum-area rectangle (robust when a corner is
    cut off by a white header or QR code, or corners are curled). ``preprocess_image`` keeps the one whose
    rectified grid is most regular.
    """
    small = _resize_max(img, 1200)
    s = img.shape[0] / small.shape[0]
    gray = small.min(axis=2)  # min channel: red grid and black trace are both dark
    lines = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((7, 7), np.uint8)).astype(np.float32)
    k = max(small.shape[:2]) // 30 | 1
    dens = cv2.blur(lines, (k, k))
    _, region = cv2.threshold(cv2.normalize(dens, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    region = cv2.morphologyEx(region, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(region)
    if n < 2:
        return []
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    reg = lab == i
    frac = reg.mean()
    border = np.r_[reg[0], reg[-1], reg[:, 0], reg[:, -1]].mean()
    contrast = dens[~reg].mean() / max(dens[reg].mean(), 1e-6)  # background vs chart line density
    if not min_frac <= frac <= max_frac or border > border_frac or contrast > max_contrast:
        return []
    cnt = max(cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
              key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    quads = []
    for eps in (0.01, 0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            quads.append(("polygon", approx[:, 0, :].astype(np.float32)))
            break
    quads.append(("rectangle", cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32)))
    return [(name, _order_corners(q * s)) for name, q in quads]


def _order_corners(q: np.ndarray) -> np.ndarray:
    s, d = q.sum(1), np.diff(q, axis=1)[:, 0]
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], dtype=np.float32)


def warp_quad(img: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """Perspective-correct the quadrilateral to an upright rectangle."""
    tl, tr, br, bl = quad
    w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)


def darkness(img: np.ndarray) -> np.ndarray:
    """255 - max(B, G, R): coloured grid ink scores low, black/blue trace ink scores high."""
    return 255 - img.max(axis=2)


def estimate_skew(img: np.ndarray, max_deg: float = 6.0, step: float = 0.1) -> float:
    """Rotation (degrees) that makes grid lines and traces horizontal: maximises row-profile sharpness."""
    small = _resize_max(img, 900)
    g = 255 - cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = g.shape
    best, best_a = -1.0, 0.0
    for a in np.arange(-max_deg, max_deg + 1e-9, step):
        m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
        prof = cv2.warpAffine(g, m, (w, h), flags=cv2.INTER_LINEAR).sum(1)
        score = float(np.square(np.diff(prof)).sum())
        if score > best:
            best, best_a = score, a
    return float(best_a)


def rotate(img: np.ndarray, deg: float) -> np.ndarray:
    if abs(deg) < 1e-6:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def normalise_illumination(img: np.ndarray) -> np.ndarray:
    """Divide each channel by its local paper colour: removes shadows, vignetting and uneven scans."""
    k = max(15, (min(img.shape[:2]) // 40) | 1)
    out = np.empty_like(img)
    for c in range(3):
        ch = img[..., c]
        bg = cv2.medianBlur(cv2.dilate(ch, np.ones((7, 7), np.uint8)), k)
        out[..., c] = np.clip(ch.astype(np.float32) / np.maximum(bg, 1) * 255, 0, 255).astype(np.uint8)
    return cv2.medianBlur(out, 3)  # light denoise; keeps 1-px trace edges


def _lattice_scores(profiles: list[np.ndarray], cand: np.ndarray, max_mult: int) -> np.ndarray:
    """Mean autocorrelation at multiples of each candidate period, averaged over the row and column profiles."""
    score = np.zeros_like(cand)
    for prof in profiles:
        p = prof - cv2.GaussianBlur(prof.reshape(1, -1), (0, 0), 25).ravel()  # remove slow trends
        p = p - p.mean()
        ac = np.correlate(p, p, "full")[len(p) - 1:]
        ac = ac / max(ac[0], 1e-9)
        n = int(max(1, min(max_mult, len(ac) / cand[-1] / 2)))
        score += np.mean([np.interp(cand * k, np.arange(len(ac)), ac, right=0) for k in range(1, n + 1)], 0)
    return score / len(profiles)


def _best_period(score: np.ndarray, cand: np.ndarray) -> tuple[float, float]:
    """Smallest candidate scoring >= 90% of the best, so multiples (2x, 3x) are not chosen."""
    if score.max() <= 0:
        return float("nan"), 0.0
    i = int(np.flatnonzero(score >= 0.9 * score.max())[0])
    return float(cand[i]), float(score[i])


def grid_period_px(img: np.ndarray, paper_mm: tuple[float, float] = (200, 450)) -> tuple[float, float]:
    """Large-square (5 mm) grid period in px, sub-pixel, from the autocorrelation of row and column ink profiles.

    Candidates are limited to periods for which the image width spans ``paper_mm`` millimetres of paper, and each
    is scored by how well the lattice of its multiples fits (many multiples = sub-pixel precision). The 1 mm lattice
    is measured first: every grid line lies on it, so where it is visible the 5 mm period is exactly 5x it. This
    matters for grids whose heavy lines barely differ from the fine ones (multiples of 1 mm then all look alike).
    Falls back to the 5 mm lattice when fine lines are not visible (some scans). Returns (period_px, score).
    """
    g = (255 - img.min(axis=2)).astype(np.float32)  # all ink (grid + trace)
    profiles = [g.mean(0), g.mean(1)]
    w = img.shape[1]
    major = np.arange(5 * w / paper_mm[1], 5 * w / paper_mm[0], 0.02)
    minor = major / 5
    if not len(major):
        return float("nan"), 0.0
    p_major, s_major = _best_period(_lattice_scores(profiles, major, 40), major)
    p_minor, s_minor = _best_period(_lattice_scores(profiles, minor, 200), minor)
    if s_minor >= 0.5 * s_major and s_minor > 0:
        return 5 * p_minor, s_minor
    return p_major, s_major


def _correct(img: np.ndarray, quad: np.ndarray | None) -> tuple[np.ndarray, dict]:
    if quad is not None:
        img = warp_quad(img, quad)
    rot = estimate_skew(img)
    img = normalise_illumination(rotate(img, rot))
    period, strength = grid_period_px(img)
    return img, {"rotation_deg": rot, "grid_period_px": period, "grid_strength": strength}


def preprocess_image(path_or_img, px_per_mm: float = 10.0, pdf_dpi: int = 200) -> tuple[np.ndarray, dict]:
    """Full correction chain. Returns the corrected BGR image at ``px_per_mm`` and a step report.

    Load -> chart boundary candidates (none, polygon, rectangle) -> each: perspective warp, rotation correction,
    illumination normalisation, grid measurement -> keep the candidate with the most regular grid -> rescale.
    """
    img = load_image(path_or_img, pdf_dpi) if isinstance(path_or_img, (str, Path)) else path_or_img
    info = {"orig_h": img.shape[0], "orig_w": img.shape[1]}
    img = _resize_max(img, WORK_MAX_SIDE)
    best = None
    for name, q in [("none", None), *find_paper_quads(img)]:
        out, step = _correct(img, q)
        if best is None or step["grid_strength"] > best[1]["grid_strength"]:
            best = (out, step, name)
    img, step, name = best
    info.update(step, paper_found=name != "none", paper_quad=name)
    period, strength = step["grid_period_px"], step["grid_strength"]
    info["grid_found"] = bool(np.isfinite(period) and strength > 0.01)  # weak grids are checked again by layout length
    src_px_per_mm = period / 5 if info["grid_found"] else np.nan
    info["src_px_per_mm"] = src_px_per_mm
    if info["grid_found"]:
        s = px_per_mm / src_px_per_mm
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    info["px_per_mm"] = px_per_mm if info["grid_found"] else np.nan
    return img, info
