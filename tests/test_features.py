"""ECG measurements and the feature-based / hybrid model helpers."""
import numpy as np
import pandas as pd
import torch

from src.features.ecg_measurements import extract_features
from src.models.cnn import ECGCNN
from src.models.hybrid import embeddings, tabular

FS = 500


def _constructed(hr=70, qrs_s=0.10):
    """Beats with known timing: P (Gaussian, peak 160 ms before R), a triangular QRS of width ``qrs_s``, flat ST,
    Gaussian T 300 ms after R. Twelve leads are scaled copies."""
    t = np.arange(10 * FS) / FS
    ii = np.zeros_like(t)
    for r in np.arange(0.5, 9.8, 60 / hr):
        d = t - r
        ii += 0.15 * np.exp(-(d + 0.16) ** 2 / (2 * 0.02 ** 2)) + 0.3 * np.exp(-(d - 0.3) ** 2 / (2 * 0.04 ** 2))
        ii += 1.2 * np.clip(1 - np.abs(d) / (qrs_s / 2), 0, None)
    return np.stack([ii * g for g in (0.6, 1, 0.4, -0.8, 0.1, 0.7, -0.5, 0.3, 0.8, 1.2, 1.1, 0.9)], 1).astype(np.float32)


def test_measurements_on_constructed_ecg():
    for qrs in (0.08, 0.10, 0.14):
        f = extract_features(_constructed(70, qrs), FS)
        assert abs(f["hr_bpm"] - 70) < 2 and f["beat_consistency"] > 0.99 and f["flags"] == "", f
        assert abs(f["qrs_ms"] - 1000 * qrs) <= 12, (qrs, f["qrs_ms"])
        assert 110 <= f["pr_ms"] <= 190 and 300 <= f["qt_ms"] <= 480 and f["p_amp_ii_mv"] > 0.1
        assert abs(f["r_II_mv"] - 1.2) < 0.1 and np.isfinite(f["sokolow_lyon_mv"])
        assert f["p_area_II_mv_ms"] > 0 and f["p_V1_neg_mv"] < 0 and f["ptf_V1_mv_ms"] > 0  # V1 is an inverted copy
        assert f["q_II_mv"] > -0.01 and f["qrs_area_II_mv_ms"] > 0 and f["qrs_voltage_sum_mv"] > 5


def test_no_p_wave_reports_no_pr():
    x = _constructed(70)
    t = np.arange(10 * FS) / FS
    for r in np.arange(0.5, 9.8, 60 / 70):  # remove the P waves
        x -= (0.15 * np.exp(-(t - r + 0.16) ** 2 / (2 * 0.02 ** 2)))[:, None] * np.array([0.6, 1, 0.4, -0.8, 0.1, 0.7, -0.5, 0.3, 0.8, 1.2, 1.1, 0.9], np.float32)
    f = extract_features(x, FS)
    assert np.isnan(f["pr_ms"]) and np.isnan(f["p_amp_ii_mv"]) and "no_consistent_p_wave" in f["flags"]
    assert np.isnan(f["ptf_V1_mv_ms"]) and np.isnan(f["p_area_II_mv_ms"])
    assert np.isfinite(f["qrs_ms"])


def test_flat_signal_is_flagged_not_filled():
    f = extract_features(np.zeros((10 * FS, 12), np.float32), FS)
    assert "too_few_beats" in f["flags"] or "no_qrs_boundaries" in f["flags"]
    assert np.isnan(f["qrs_ms"]) and np.isnan(f["qt_ms"]) and np.isnan(f["r_II_mv"])


def test_tabular_and_embeddings():
    feats = pd.DataFrame({"ecg_id": [1, 2], "hr_bpm": [60.0, np.nan], "qrs_axis_deg": [0.0, 90.0], "flags": ["", "x"]})
    demo = pd.DataFrame({"age": [300, 40], "sex": [0, 1]}, index=[1, 2])
    X = tabular(feats, demo)
    assert X.age.tolist() == [90, 40] and np.isnan(X.hr_bpm[1]) and np.allclose(X.axis_sin, [0, 1])
    m = ECGCNN(width=8)
    e = embeddings(m, torch.randn(3, 12, 1000), batch=2)
    assert e.shape == (3, 32)
