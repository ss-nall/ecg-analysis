"""Cleaned model-input signals for a whole dataset, built once and cached as one float32 array.

Every record goes through ``clean_ecg`` (the same function the backend uses) at ``model.input_fs``. The index file
lists every record with its split, targets and whether it is used for modelling, and why not, so nothing is
dropped silently.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src.data.label_mapping import SUPERCLASSES


def _load_clean(args):
    from src.data.wfdb_loader import load_record
    from src.preprocessing.signal_cleaning import clean_ecg
    path, fs_out, duration, band = args
    x, meta = load_record(path)
    y, info = clean_ecg(x, meta["fs"], meta["lead_names"], fs_out, duration, band)
    return y, info["n_nan_filled"], len(info["missing_leads"])


def build_ptbxl_cache(cfg: dict, splits: pd.DataFrame, excluded: pd.DataFrame, rebuild: bool = False
                      ) -> tuple[np.ndarray, pd.DataFrame]:
    """``(signals [n, input_fs * duration_s, 12] mV, index)`` for PTB-XL; index row i describes signals[i].

    Records are used only if they have at least one superclass label and are not quality-excluded. Unused records
    are kept in the index with ``unused_reason`` (they are not loaded into the array).
    """
    out = cfg["paths"]["data_dir"] / "processed"
    sig_file, idx_file = out / f"ptbxl_{cfg['model']['input_fs']}hz.npy", out / f"ptbxl_{cfg['model']['input_fs']}hz_index.csv"
    if sig_file.exists() and idx_file.exists() and not rebuild:
        idx = pd.read_csv(idx_file)
        return np.load(sig_file, mmap_mode="r"), idx
    t = pd.read_csv(cfg["paths"]["metadata_dir"] / "targets_ptbxl.csv")
    sp = splits[splits.dataset == "ptbxl"][["rel_path", "split"]]
    idx = t.merge(sp, left_on="filename_hr", right_on="rel_path", how="left").drop(columns="rel_path")
    ex = set(excluded[excluded.dataset == "ptbxl"].rel_path)
    idx["unused_reason"] = np.select([idx.filename_hr.isin(ex), idx.label_status != "labelled", idx.split.isna()],
                                     ["quality_excluded", "no_superclass_label", "no_split"], "")
    used = idx[idx.unused_reason == ""].reset_index(drop=True)
    pre = cfg["preprocessing"]
    jobs = [(cfg["datasets"]["ptbxl"]["root"] / p, cfg["model"]["input_fs"], pre["duration_s"], tuple(pre["bandpass_hz"]))
            for p in used.filename_hr]
    n = int(cfg["model"]["input_fs"] * pre["duration_s"])
    sig = np.zeros((len(used), n, 12), np.float32)
    nan_filled, missing = np.zeros(len(used), int), np.zeros(len(used), int)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex_:
        for i, (y, nf, ml) in enumerate(ex_.map(_load_clean, jobs, chunksize=32)):
            sig[i], nan_filled[i], missing[i] = y, nf, ml
    used["n_nan_filled"], used["n_missing_leads"] = nan_filled, missing
    used["row"] = np.arange(len(used))
    index = pd.concat([used, idx[idx.unused_reason != ""].assign(row=-1)], ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    np.save(sig_file, sig)
    index[["ecg_id", "patient_id", "strat_fold", "filename_hr", "split", *SUPERCLASSES, "label_status", "unused_reason",
           "n_nan_filled", "n_missing_leads", "row"]].to_csv(idx_file, index=False)
    return np.load(sig_file, mmap_mode="r"), pd.read_csv(idx_file)


def load_model_splits(cfg: dict, splits_wanted=("train", "val"), printed: bool = False) -> dict:
    """Normalised model inputs per split: ``x_<split>`` tensor ``[n, 12, samples]``, ``y_<split>`` targets,
    ``ids_<split>`` ecg ids, plus ``stats`` (training-split lead statistics). Training code asks for train/val only.
    ``printed``: also ``x_<split>_printed``, the same records as a printed 3x4 page would give them (``printed_copies``)."""
    from src.models.train import to_input
    from src.preprocessing.normalization import load_stats
    m = cfg["paths"]["metadata_dir"]
    sig, idx = build_ptbxl_cache(cfg, pd.read_csv(m / "splits.csv"), pd.read_csv(m / "excluded_records.csv"))
    stats = load_stats(cfg["paths"]["artifacts_dir"] / "preprocessing" / "lead_stats.json")
    used = idx[idx.row >= 0]
    out = {"stats": stats}
    for sp in splits_wanted:
        r = used[used.split == sp]
        out[f"x_{sp}"], out[f"y_{sp}"] = to_input(sig[r.row.values], stats), r[SUPERCLASSES].values.astype(np.float32)
        out[f"ids_{sp}"] = r.ecg_id.values
        if printed:
            from src.digitization.lead_detection import printed_copies
            out[f"x_{sp}_printed"] = to_input(printed_copies(sig[r.row.values], cfg["model"]["input_fs"],
                                                             tuple(cfg["preprocessing"]["bandpass_hz"])), stats)
    return out
