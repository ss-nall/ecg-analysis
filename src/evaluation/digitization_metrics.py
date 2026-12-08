"""Evaluation of image digitisation against the paired WFDB signals.

Two levels per lead box: the scale-free agreement of the raw trace (``r``: image processing, layout and lead
identity, Milestone 3) and the calibrated reconstruction in mV and seconds (``rec_*``: Milestone 4, see
``reconstruction_metrics.compare_leads``).
"""
from __future__ import annotations

import numpy as np

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from scipy.signal import detrend


def trace_vs_signal(time_mm: np.ndarray, amp_mm: np.ndarray, truth: np.ndarray, fs: float, t0_s: float,
                    speed_mm_s: float, max_lag_s: float = 0.1) -> dict:
    """Best Pearson r between the trace and ``truth`` (1-D, same lead, whole record) over lags of +-``max_lag_s``.

    The trace is placed at ``t0_s + time_mm / speed_mm_s`` and interpolated onto the signal's samples. Both windows
    are linearly detrended (no band-pass: on a 2.5 s window its start-up transients would dominate).
    Returns r, lag_s and n_samples compared.
    """
    ok = np.isfinite(amp_mm)
    if ok.sum() < 10:
        return {"r": np.nan, "lag_s": np.nan, "n": 0}
    t = t0_s + time_mm[ok] / speed_mm_s
    i0, i1 = int(np.ceil(t[0] * fs)), int(np.floor(t[-1] * fs))
    lag_n = int(max_lag_s * fs)
    i0, i1 = max(i0, lag_n), min(i1, len(truth) - lag_n)
    if i1 - i0 < fs * 0.5:
        return {"r": np.nan, "lag_s": np.nan, "n": 0}
    tr = detrend(np.interp(np.arange(i0, i1) / fs, t, amp_mm[ok]))
    n = i1 - i0
    win = np.lib.stride_tricks.sliding_window_view(truth.astype(np.float64), n)[i0 - lag_n:i0 + lag_n + 1]
    x = np.arange(n) - (n - 1) / 2  # closed-form linear detrend of every lagged window at once
    win = win - win.mean(1, keepdims=True) - np.outer(win @ x / (x @ x), x)
    r = (win @ tr) / np.maximum(np.linalg.norm(win, axis=1) * np.linalg.norm(tr), 1e-12)
    k = int(np.argmax(r))
    return {"r": float(r[k]), "lag_s": (k - lag_n) / fs, "n": n}


EXPECTED_LAYOUT = {"D0": "3x4+1", "D1": "3x4+1", "D2": "6x1"}


def _candidates(truth: np.ndarray, lead_names: list[str], cabrera: bool) -> dict[str, np.ndarray]:
    """Every lead of the paired record, plus inverted aVR where the format prints it (Cabrera, D2)."""
    c = {n.upper(): truth[:, i] for i, n in enumerate(lead_names)}
    if cabrera:
        c["-AVR"] = -c["AVR"]
    return c


def _median(v: list) -> float:
    return float(np.median(v)) if v else np.nan


def evaluate_image_job(job: dict) -> list[dict]:
    """Digitise one image and compare every lead box with the paired signal.

    For each box: ``r`` against the lead the layout assigned, and ``best_lead`` = the lead (of all 12) that the
    trace matches best in the same time window. ``lead_identified`` = assigned lead within 0.05 of the best
    (``lead_top1`` = strictly best). Speed (mm/s) comes from the layout's box duration, so ``r`` measures image
    processing, not calibration. ``rec_*`` compare the calibrated reconstruction (mV, s) with the same lead.
    """
    from src.data.wfdb_loader import load_record
    from src.digitization.reconstruction import box_to_signal, digitize_image
    from src.evaluation.reconstruction_metrics import compare_leads

    truth, meta = load_record(job["record_path"])
    cands = _candidates(truth, meta["lead_names"], cabrera=job["subset"] == "D2")
    base = {k: job[k] for k in ("subset", "record_id", "variant", "split")}
    try:
        page = job.get("page") if isinstance(job.get("page"), str) else None  # NaN after pandas
        res = digitize_image(job["image_path"], px_per_mm=job["px_per_mm"], page=page, fs=meta["fs"])
    except Exception as e:  # logged, never dropped
        return [{**base, "status": f"error: {type(e).__name__}: {e}"}]
    info, lay = res["info"], res["layout"] or {}
    img_row = {**base, "status": res["status"], "paper_quad": info.get("paper_quad"),
               "rotation_deg": info.get("rotation_deg"), "grid_period_px": info.get("grid_period_px"),
               "grid_strength": info.get("grid_strength"), "src_px_per_mm": info.get("src_px_per_mm"),
               "mask_stage": info.get("mask_stage"), "ink_frac": info.get("ink_frac"),
               "layout": lay.get("layout"), "n_rows": lay.get("n_rows"), "row_length_mm": lay.get("row_length_mm"),
               "layout_correct": lay.get("layout") == EXPECTED_LAYOUT.get(job["subset"]),
               "pulse_height_mm": _median([r["pulse"]["height_mm"] for r in lay.get("rows", []) if r["pulse"]]),
               **{f"img_{k}": v for k, v in res["quality"].items()}}
    cal = res.get("calibration")
    if cal:
        img_row.update({f"cal_{k}": cal[k] for k in ("paper_speed_mm_s", "gain_mm_per_mv", "gain_source",
                                                     "pulse_width_s", "line_mm", "page_scale")})
    if not res["leads"]:
        return [img_row]
    rows = []
    fs = meta["fs"]
    for b in res["leads"]:
        speed = (b["x1"] - b["x0"]) / job["px_per_mm"] / (b["t1_s"] - b["t0_s"])
        scores = {n: trace_vs_signal(b["time_mm"], b["amp_mm"], s, fs, b["t0_s"], speed)["r"] for n, s in cands.items()}
        own = (b["lead"] or "").upper()
        best = max(scores, key=lambda n: -np.inf if np.isnan(scores[n]) else scores[n])
        r_own = scores.get(own, np.nan)
        seg = box_to_signal(b, cal["rows"][b["row"]], fs)
        rec = {f"rec_{k}": v for k, v in compare_leads(seg["values"], cands[own], fs, seg["i0"]).items()}             if own in cands else {}
        rows.append({**img_row, **rec, "rec_valid": seg["valid"], "rec_gap_fraction": seg["gap_fraction"],
                     "rec_max_gap_s": seg["max_gap_s"], "mm_per_mv": cal["rows"][b["row"]]["mm_per_mv"],
                     "gain_source": cal["rows"][b["row"]]["gain_source"],
                     "lead": b["lead"], "row": b["row"], "col": b["col"], "coverage": b["coverage"],
                     "r": r_own, "best_lead": best, "best_r": scores[best], "lead_top1": best == own,
                     # near-identical leads (II/aVF/III, I/aVL) can edge each other out: within 0.05 of the best
                     "lead_identified": bool(r_own >= scores[best] - 0.05)})
    return rows


def build_eval_jobs(cfg: dict, images: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Images of a seeded random sample of records per subset, from the configured split only.

    Records used while developing the pipeline (``digitization.dev_records``) are excluded, and the test split is
    never touched here. D2 page type (limb / chest) comes from the file name (``l``/``p`` variants).
    """
    dc = cfg["digitization"]
    root = Path(cfg["datasets"]["ecg_image_db"]["root"])
    sp = splits[splits.dataset == "ecg_image_db"][["record_id", "split"]]
    im = images.merge(sp, on="record_id")
    im = im[(im.split == dc["eval_split"]) & ~im.record_id.isin(dc["dev_records"])]
    recs = (im[["subset", "record_id"]].drop_duplicates()
            .groupby("subset", group_keys=False)
            .apply(lambda g: g.sample(min(dc["eval_records_per_subset"], len(g)), random_state=dc["seed"])))
    im = im[im.record_id.isin(recs.record_id)]
    return pd.DataFrame({
        "subset": im.subset, "record_id": im.record_id, "variant": im.variant.astype(str).str.zfill(2), "split": im.split,
        "image_path": [str(root / p) for p in im.rel_path],
        "record_path": [str(root / s / r / r) for s, r in zip(im.subset, im.record_id)],
        "page": [("limb" if str(v).startswith("l") else "chest") if s == "D2" else None for s, v in zip(im.subset, im.variant)],
        "px_per_mm": dc["px_per_mm"]})


def evaluate_digitization(cfg: dict, jobs: pd.DataFrame, rebuild: bool = False) -> pd.DataFrame:
    """Run ``evaluate_image_job`` on every job in parallel; cached as ``digitization_eval.csv``."""
    out = cfg["paths"]["metadata_dir"] / "digitization_eval.csv"
    if out.exists() and not rebuild:
        return pd.read_csv(out, low_memory=False)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        rows = [r for rs in ex.map(evaluate_image_job, jobs.to_dict("records"), chunksize=2) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df
