"""Signal- and image-level quality metrics, the full-dataset quality scan and the exclusion rules."""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import signal as sps

from src.data.wfdb_loader import load_record

FLAT_STD_MV = 0.01  # a lead with std below 10 µV carries no usable ECG


def signal_quality_metrics(x: np.ndarray, fs: float) -> dict:
    """Quality descriptors for one record ``x`` of shape ``[n_samples, n_leads]`` in mV.

    - ``nan_frac``: share of NaN samples.
    - ``n_flat_leads``: leads with std < 10 µV (missing/disconnected).
    - ``max_abs_mv``: largest absolute amplitude.
    - ``baseline_wander_mv``: median over leads of the std of the < 0.5 Hz component.
    - ``powerline_ratio``: median share of spectral power within ±1 Hz of 50 and 60 Hz.
    """
    nan_frac = float(np.isnan(x).mean())
    x = np.nan_to_num(x)
    std = x.std(0)
    out = {"nan_frac": nan_frac, "n_flat_leads": int((std < FLAT_STD_MV).sum()),
           "max_abs_mv": float(np.abs(x).max())}
    sos = sps.butter(2, 0.5, "lowpass", fs=fs, output="sos")
    out["baseline_wander_mv"] = float(np.median(sps.sosfiltfilt(sos, x, axis=0).std(0)))
    f, p = sps.welch(x, fs=fs, nperseg=min(len(x), int(2 * fs)), axis=0)
    band = (np.abs(f - 50) <= 1) | (np.abs(f - 60) <= 1)
    out["powerline_ratio"] = float(np.median(p[band].sum(0) / np.maximum(p.sum(0), 1e-12)))
    return out


def image_quality_metrics(img_bgr: np.ndarray, max_side: int = 1024) -> dict:
    """Brightness, contrast and sharpness (variance of Laplacian) on a downscaled grey image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    s = max_side / max(gray.shape)
    if s < 1:
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return {"brightness": float(gray.mean()), "contrast": float(gray.std()),
            "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var())}


def _scan_one(job: tuple[str, str, str, str]) -> dict:
    dataset, record_id, root, rel_path = job
    row = {"dataset": dataset, "record_id": record_id, "rel_path": rel_path}
    try:
        x, meta = load_record(Path(root) / rel_path)
        row.update(fs=meta["fs"], n_samples=len(x), **signal_quality_metrics(x, meta["fs"]))
    except Exception as e:  # kept as a row: unreadable records are logged, never dropped silently
        row["read_error"] = f"{type(e).__name__}: {e}"
    return row


def scan_signal_quality(cfg: dict, signals: pd.DataFrame, rebuild: bool = False) -> pd.DataFrame:
    """Quality metrics for every record in ``signals`` (inventory rows), cached as ``signal_quality.csv``."""
    out = cfg["paths"]["metadata_dir"] / "signal_quality.csv"
    if out.exists() and not rebuild:
        return pd.read_csv(out, low_memory=False)
    jobs = [(r.dataset, r.record_id, str(cfg["datasets"][r.dataset]["root"]), r.rel_path) for r in signals.itertuples()]
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        rows = list(ex.map(_scan_one, jobs, chunksize=64))
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


def quality_status(q: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Add ``quality_status`` (ok / flagged / excluded) and ``quality_reasons``.

    Excluded = no usable ECG. Flagged = usable but suspicious; kept, so models see real-world noise.
    """
    checks = [  # (reason, mask, excludes)
        ("unreadable", q.read_error.notna() if "read_error" in q else pd.Series(False, q.index), True),
        ("all_nan", q.nan_frac >= 1, True),
        (f">={rules['exclude_min_flat_leads']}_flat_leads", q.n_flat_leads >= rules["exclude_min_flat_leads"], True),
        ("some_flat_leads", q.n_flat_leads.between(1, rules["exclude_min_flat_leads"] - 1), False),
        ("has_nan", q.nan_frac.between(0, 1, inclusive="neither"), False),
        (f"max_abs>{rules['flag_max_abs_mv']}mV", q.max_abs_mv > rules["flag_max_abs_mv"], False),
        (f"wander>{rules['flag_baseline_wander_mv']}mV", q.baseline_wander_mv > rules["flag_baseline_wander_mv"], False),
        (f"powerline>{rules['flag_powerline_ratio']}", q.powerline_ratio > rules["flag_powerline_ratio"], False),
    ]
    flags = pd.DataFrame({name: mask.fillna(False).astype(bool) for name, mask, _ in checks})
    excluded = flags[[name for name, _, excl in checks if excl]].any(axis=1)
    out = q.copy()
    out["quality_reasons"] = flags.dot(flags.columns + ";").str.rstrip(";")
    out["quality_status"] = np.where(excluded, "excluded", np.where(flags.any(axis=1), "flagged", "ok"))
    return out
