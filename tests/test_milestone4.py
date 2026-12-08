"""Milestone 4 tests: calibration, signal reconstruction and reconstruction metrics."""
import numpy as np
import pytest
from scipy.signal import detrend

from src.digitization.calibration import estimate_calibration
from src.digitization.reconstruction import digitize_image, reconstruct_signal
from src.evaluation.reconstruction_metrics import compare_leads, dtw_distance
from tests.test_milestone3 import FS, _render, _signal

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@pytest.fixture(scope="module")
def digitized():
    sig = _signal(1)
    img, _ = _render(sig)
    return sig, digitize_image(img, fs=FS)


def test_calibration_measured_from_page(digitized):
    _, res = digitized
    cal = res["calibration"]
    assert cal["paper_speed_mm_s"] == 25.0 and cal["gain_mm_per_mv"] == 10.0 and cal["gain_source"] == "pulse"
    assert abs(cal["pulse_width_s"] - 0.2) < 0.03
    assert all(abs(r["mm_per_mv"] - 10) < 0.6 for r in cal["rows"])


def test_reconstructed_signal_in_mv(digitized):
    sig, res = digitized
    rec = res["signal"]
    assert rec.shape == (10 * FS, 12)
    # 3x4+1: each lead printed for 2.5 s, II for the full 10 s rhythm strip
    printed = np.isfinite(rec).mean(axis=0)
    assert printed[LEADS.index("II")] > 0.95 and all(0.2 < printed[j] < 0.3 for j, l in enumerate(LEADS) if l != "II")
    for j in range(12):
        ok = np.isfinite(rec[:, j])
        i0 = int(np.flatnonzero(ok)[0])
        m = compare_leads(rec[ok, j], sig[:, j], FS, i0)
        assert m["r"] > 0.85 and abs(m["amp_error_mv"]) < 0.25 and abs(m["lag_ms"]) <= 20, (LEADS[j], m)


def test_missing_pulse_falls_back_to_flagged_default():
    layout = {"rows": [{"y": 50, "x_start": 0, "x_end": 2500, "length_mm": 250.0, "pulse": None}],
              "row_length_mm": 250.0}
    boxes = [{"row": 0, "t0_s": 0, "t1_s": 10}]
    cal = estimate_calibration(np.zeros((100, 2500), bool), layout, boxes, 10.0)
    assert cal["gain_source"] == "assumed" and cal["gain_mm_per_mv"] is None and cal["rows"][0]["mm_per_mv"] == 10.0
    assert cal["paper_speed_mm_s"] == 25.0


def test_reconstruct_inverts_minus_avr_and_rejects_gappy_leads():
    t = np.arange(0, 50, 0.1)  # mm
    good = {"lead": "-aVR", "row": 0, "col": 0, "t0_s": 0, "t1_s": 2.0, "time_mm": t, "amp_mm": np.full(len(t), 5.0),
            "coverage": 1.0, "max_gap_mm": 0.0}
    gappy = dict(good, lead="I", time_mm=t[t < 20], amp_mm=np.full((t < 20).sum(), 5.0), coverage=0.4, max_gap_mm=30.0)
    cal = {"rows": [{"s_per_mm": 0.04, "mm_per_mv": 10.0, "gain_source": "pulse"}]}
    sig, rep = reconstruct_signal([good, gappy], cal, fs=500, duration_s=2.0)
    assert np.allclose(sig[10:900, LEADS.index("aVR")], -0.5)
    assert np.isnan(sig[:, LEADS.index("I")]).all() and not rep["I r0c0"]["valid"]


def test_metrics_on_known_signals():
    rng = np.random.default_rng(0)
    truth = np.convolve(rng.normal(size=6000), np.ones(25) / 5, "same")
    seg = truth[1000:2250]
    m = compare_leads(seg, truth, 500, 1000)
    assert m["r"] > 0.999 and m["lag_ms"] == 0 and m["mae_mv"] < 1e-6 and m["dtw_mv"] < 1e-6
    m = compare_leads(truth[1010:2260], truth, 500, 1000)  # reconstruction 20 ms late
    assert m["lag_ms"] == 20 and m["r"] > 0.999
    m = compare_leads(2 * seg, truth, 500, 1000)
    assert m["amp_error_mv"] == pytest.approx(np.ptp(detrend(seg[100:-100])), rel=1e-6)  # core = 0.2 s trimmed
    assert dtw_distance(np.array([0, 1, 2, 2, 3.0]), np.array([0, 1, 2, 3.0]), 2) == 0
