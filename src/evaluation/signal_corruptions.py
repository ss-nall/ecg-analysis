"""Controlled input failures for testing out-of-distribution detection and quality rejection.

Each corruption is applied to the *raw* recording, which then goes through the normal pipeline (``clean_ecg``,
``extract_features``), as a faulty input would in deployment. Some are expected to be harmless after cleaning
(baseline wander, mains hum) and serve as controls: rejecting them would be a false alarm.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LIMB_REVERSAL = [0, 2, 1, 4, 3, 5]  # LA/RA swap: I -> -I, II <-> III, aVR <-> aVL (leads I, II, III, aVR, aVL, aVF)
KINDS = {
    "noise_0db": "white noise at the signal's own power (SNR 0 dB)",
    "flat_chest_leads": "V1-V6 disconnected (zero)",
    "limb_reversal": "left/right arm electrodes swapped",
    "gain_x10": "amplitude 10x too large (unit / gain error)",
    "gain_x0.1": "amplitude 10x too small",
    "time_x2": "sampling rate misread: twice as fast",
    "random_walk": "not an ECG: random walk, 1 mV std",
    "baseline_wander": "control: 0.2 Hz, 1 mV wander (removed by cleaning)",
    "powerline_50hz": "control: 50 Hz, 0.3 mV mains hum (meant to be filtered; only partly removed, see 15.1)",
}


def corrupt(x: np.ndarray, fs: float, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Corrupted copy of a raw record ``x [samples, 12]`` (mV, standard lead order)."""
    x = np.nan_to_num(np.asarray(x, np.float64)).copy()
    t = np.arange(len(x))[:, None] / fs
    if kind == "noise_0db":
        return x + rng.normal(size=x.shape) * x.std(0, keepdims=True)
    if kind == "flat_chest_leads":
        x[:, 6:] = 0.0
        return x
    if kind == "limb_reversal":
        y = x.copy()
        y[:, :6] = x[:, LIMB_REVERSAL]
        y[:, 0] = -x[:, 0]
        return y
    if kind == "gain_x10":
        return x * 10
    if kind == "gain_x0.1":
        return x * 0.1
    if kind == "time_x2":
        y = x[::2]
        return np.concatenate([y, y])[:len(x)]
    if kind == "random_walk":
        w = np.cumsum(rng.normal(size=x.shape), 0)
        w -= w.mean(0)
        return w / w.std(0, keepdims=True)
    if kind == "baseline_wander":
        return x + np.sin(2 * np.pi * 0.2 * t + rng.uniform(0, 2 * np.pi, 12))
    if kind == "powerline_50hz":
        return x + 0.3 * np.sin(2 * np.pi * 50 * t)
    raise ValueError(kind)


def _job(args):
    from src.data.wfdb_loader import load_record
    from src.features.ecg_measurements import extract_features
    from src.preprocessing.quality_assessment import signal_quality_metrics
    from src.preprocessing.signal_cleaning import clean_ecg, standardise_leads
    path, kinds, input_fs, duration, band, seed = args
    raw, meta = load_record(path)
    raw, _ = standardise_leads(np.asarray(raw, np.float32), meta["lead_names"])
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    rng = np.random.default_rng(seed)
    out = {}
    for k in kinds:
        x = raw if k == "none" else corrupt(raw, meta["fs"], k, rng)
        q = signal_quality_metrics(x, meta["fs"])
        s500, _ = clean_ecg(x, meta["fs"], leads, 500, duration, band)
        s100, _ = clean_ecg(x, meta["fs"], leads, input_fs, duration, band)
        out[k] = (s100, extract_features(s500, 500), q)
    return out


def build_corruption_set(cfg: dict, paths: list, ecg_ids, kinds=("none", *KINDS), seed: int = 0, workers: int = 4,
                         rebuild: bool = False) -> dict:
    """``{kind: {"signals": [n, input_fs*duration, 12], "features": DataFrame, "quality": DataFrame}}`` for the
    given raw PTB-XL records, every corruption applied to each. Cached in ``data/processed/corruptions/``."""
    from concurrent.futures import ProcessPoolExecutor
    d = cfg["paths"]["data_dir"] / "processed" / "corruptions"
    if d.exists() and not rebuild and all((d / f"{k}.npy").exists() for k in kinds):
        return {k: {"signals": np.load(d / f"{k}.npy"), "features": pd.read_csv(d / f"{k}_features.csv", keep_default_na=False, na_values=[""]),
                    "quality": pd.read_csv(d / f"{k}_quality.csv")} for k in kinds}
    pre = cfg["preprocessing"]
    jobs = [(p, kinds, cfg["model"]["input_fs"], pre["duration_s"], tuple(pre["bandpass_hz"]), seed + i) for i, p in enumerate(paths)]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_job, jobs, chunksize=8))
    d.mkdir(parents=True, exist_ok=True)
    out = {}
    for k in kinds:
        sig = np.stack([r[k][0] for r in res]).astype(np.float32)
        feats = pd.DataFrame([r[k][1] for r in res]).assign(ecg_id=list(ecg_ids))
        qual = pd.DataFrame([r[k][2] for r in res]).assign(ecg_id=list(ecg_ids))
        np.save(d / f"{k}.npy", sig); feats.to_csv(d / f"{k}_features.csv", index=False); qual.to_csv(d / f"{k}_quality.csv", index=False)
        out[k] = {"signals": sig, "features": feats, "quality": qual}
    return out
