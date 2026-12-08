"""Milestone 2 unit tests: cleaning, quality rules, normalisation and leakage-safe splits (synthetic data)."""
import numpy as np
import pandas as pd

from src.data.dataset_split import build_splits, fold_to_split, leakage_report
from src.preprocessing.normalization import fit_lead_stats, normalize
from src.preprocessing.quality_assessment import quality_status, signal_quality_metrics
from src.preprocessing.signal_cleaning import STANDARD_LEADS, clean_ecg

RULES = {"exclude_min_flat_leads": 6, "flag_max_abs_mv": 10, "flag_baseline_wander_mv": 0.5, "flag_powerline_ratio": 0.3}


def _ecg(fs, seconds, rng):
    t = np.arange(int(fs * seconds)) / fs
    return np.stack([np.sin(2 * np.pi * 1.2 * t + i) for i in range(12)], 1) + 0.01 * rng.standard_normal((len(t), 12))


def test_clean_ecg_resamples_pads_reorders_and_fills():
    rng = np.random.default_rng(0)
    x = _ecg(1000, 5, rng)  # D2-like: 1000 Hz, 5 s
    x[100:120, 2] = np.nan
    names = [n.upper() for n in STANDARD_LEADS][::-1]  # PTB-XL style 'AVR', reversed order
    y, info = clean_ecg(x[:, ::-1], 1000, names)
    assert y.shape == (5000, 12) and y.dtype == np.float32 and not np.isnan(y).any()
    assert info["n_valid_samples"] == 2500 and info["n_nan_filled"] == 20 and info["missing_leads"] == []
    assert np.abs(y[2500:]).max() == 0  # zero padding after the real signal
    assert np.corrcoef(y[500:2000, 0], clean_ecg(x[:, :1], 1000, ["I"])[0][500:2000, 0])[0, 1] > 0.999


def test_clean_ecg_removes_wander_and_mains_and_marks_missing_lead():
    rng = np.random.default_rng(1)
    fs = 500
    t = np.arange(fs * 10) / fs
    noisy = _ecg(fs, 10, rng) + 1.0 * np.sin(2 * np.pi * 0.15 * t)[:, None] + 0.3 * np.sin(2 * np.pi * 50 * t)[:, None]
    y, info = clean_ecg(noisy[:, 1:], fs, STANDARD_LEADS[1:])
    q = signal_quality_metrics(y[:, 1:], fs)
    assert q["baseline_wander_mv"] < 0.1 and q["powerline_ratio"] < 0.01
    assert info["missing_leads"] == ["I"] and np.abs(y[:, 0]).max() == 0


def test_quality_status_rules():
    q = pd.DataFrame({"nan_frac": [0, 0, 0.1, 0], "n_flat_leads": [0, 12, 1, 0], "max_abs_mv": [2, 0, 15, 2],
                      "baseline_wander_mv": [0.1, 0, 0.1, 0.1], "powerline_ratio": [0.01, 0, 0.01, 0.5],
                      "read_error": [None, None, None, "IndexError"]})
    out = quality_status(q, RULES)
    assert out.quality_status.tolist() == ["ok", "excluded", "flagged", "excluded"]
    assert out.quality_reasons[2] == "some_flat_leads;has_nan;max_abs>10mV"
    assert "unreadable" in out.quality_reasons[3]


def test_normalization_ignores_padding():
    x = np.ones((2, 10, 12), dtype=np.float32)
    x[:, 5:] = 0  # padding
    x[1, :5] = 3
    stats = fit_lead_stats(x, n_valid=[5, 5])
    assert np.allclose(stats["mean"], 2) and np.allclose(stats["std"], 1)
    assert np.allclose(normalize(x[1, :5], stats), 1)


def test_splits_are_leakage_safe():
    ptb = pd.DataFrame({"ecg_id": [1, 2, 3], "patient_id": [10.0, 10.0, 11.0], "strat_fold": [10, 10, 3],
                        "filename_hr": ["a", "b", "c"]})
    n = 60
    chap = pd.DataFrame({"record_id": [f"JS{i}" for i in range(n)], "rel_path": [f"r{i}" for i in range(n)],
                         "label_status": "labelled", **{c: 0 for c in ["NORM", "MI", "STTC", "CD", "HYP"]}})
    chap.loc[::2, "NORM"] = 1
    chap.loc[1::2, "CD"] = 1
    dups = pd.DataFrame({"record_id": ["JS0", "JS1"], "fingerprint": ["fp", "fp"],
                         "datasets_in_group": "chapman_shaoxing"})
    others = [f"D{s}_{i}" for s in (1, 2) for i in range(20)]
    idb = pd.DataFrame({"record_id": ["D0_000001", "D0_000003", *others], "subset": [r[:2] for r in ["D0", "D0", *others]],
                        "rel_path": ["x", "y", *others], "ptbxl_ecg_id": [1, 3] + [np.nan] * 40,
                        "label_status": ["labelled"] * 22 + ["unlabelled_source"] * 20,
                        "NORM": [1, 0] + [1] * 20 + [0] * 20, "MI": 0, "STTC": 0, "CD": 0, "HYP": 0})
    s = build_splits(ptb, chap, idb, dups)
    assert leakage_report(s).empty
    d0 = s[s.record_id.str.startswith("D0")].set_index("record_id")
    assert d0.loc["D0_000001", "split"] == "test" and d0.loc["D0_000003", "split"] == "train"
    js = s[s.dataset == "chapman_shaoxing"].set_index("record_id")
    assert js.loc["JS0", "strat_fold"] == js.loc["JS1", "strat_fold"]
    assert sorted(js.strat_fold.unique()) == list(range(1, 11))
    assert fold_to_split(pd.Series([1, 8, 9, 10])).tolist() == ["train", "train", "val", "test"]
