"""Reconstructed lead vs the paired reference (WFDB) signal, in physical units (mV, s).

Both windows are linearly detrended before comparison: a printout carries no absolute DC level, and the reference's
baseline wander is not part of what the image can recover. Amplitude and timing are otherwise compared as-is.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import detrend


def dtw_distance(a: np.ndarray, b: np.ndarray, band: int) -> float:
    """Mean absolute difference along the optimal DTW path (Sakoe-Chiba band of ``band`` samples)."""
    n, m = len(a), len(b)
    inf = float("inf")
    prev = [inf] * (m + 1); prev_len = [0] * (m + 1)
    prev[0] = 0.0
    for i in range(1, n + 1):
        cur = [inf] * (m + 1); cur_len = [0] * (m + 1)
        ai = a[i - 1]
        for j in range(max(1, i - band), min(m, i + band) + 1):
            c = abs(ai - b[j - 1])
            d, ln = prev[j - 1], prev_len[j - 1]   # diagonal
            if prev[j] < d: d, ln = prev[j], prev_len[j]
            if cur[j - 1] < d: d, ln = cur[j - 1], cur_len[j - 1]
            cur[j], cur_len[j] = c + d, ln + 1
        prev, prev_len = cur, cur_len
    return prev[m] / prev_len[m] if prev_len[m] else np.nan


def compare_leads(rec: np.ndarray, truth: np.ndarray, fs: float, i0: int, max_lag_s: float = 0.2,
                  dtw_fs: float = 100.0, dtw_band_s: float = 0.1) -> dict:
    """Metrics for one reconstructed segment ``rec`` that should equal ``truth[i0 : i0 + len(rec)]``.

    The comparison uses the segment's core (``max_lag_s`` trimmed at both ends), so every lag in +-``max_lag_s``
    stays inside the reference. ``lag_ms`` (temporal alignment error) = the shift of the reference that maximises
    Pearson r; MAE, RMSE (mV), r and SNR (dB) are computed at that shift; ``amp_error_mv`` = reconstructed minus
    reference peak-to-peak; ``dtw_mv`` = DTW (resampled to ``dtw_fs``) against the unshifted reference.
    """
    nan = {k: np.nan for k in ("lag_ms", "mae_mv", "rmse_mv", "r", "snr_db", "amp_error_mv", "dtw_mv")}
    lag = int(max_lag_s * fs)
    n = len(rec) - 2 * lag
    if not np.isfinite(rec).all() or n < fs * 0.5 or i0 + len(rec) > len(truth):
        return nan
    x = detrend(rec[lag:lag + n].astype(np.float64))
    win = np.lib.stride_tricks.sliding_window_view(truth.astype(np.float64), n)[i0:i0 + 2 * lag + 1]
    win = detrend(win, axis=1)
    r = (win @ x) / np.maximum(np.linalg.norm(win, axis=1) * np.linalg.norm(x), 1e-12)
    k = int(np.argmax(r))
    y, err = win[k], x - win[k]
    step = max(1, int(round(fs / dtw_fs)))
    return {"lag_ms": 1000 * (k - lag) / fs, "mae_mv": float(np.abs(err).mean()),
            "rmse_mv": float(np.sqrt((err ** 2).mean())), "r": float(r[k]),
            "snr_db": float(10 * np.log10((y ** 2).sum() / max((err ** 2).sum(), 1e-12))),
            "amp_error_mv": float(np.ptp(x) - np.ptp(y)),
            "dtw_mv": dtw_distance(x[::step], win[lag][::step], int(dtw_band_s * fs / step))}
