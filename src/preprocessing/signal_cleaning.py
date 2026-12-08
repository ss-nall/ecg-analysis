"""ECG signal cleaning shared by the notebook, training code and the backend.

One function, ``clean_ecg``, turns any raw record into the model input format:
standard 12-lead order -> NaN gaps interpolated -> band-pass -> resampled -> fixed length.
Amplitudes stay in mV (voltage carries diagnostic information, e.g. for hypertrophy).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy import signal as sps

STANDARD_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def standardise_leads(x: np.ndarray, lead_names: list[str]) -> tuple[np.ndarray, list[str]]:
    """Reorder columns to ``STANDARD_LEADS`` (case-insensitive). Absent leads become NaN columns."""
    pos = {n.upper(): i for i, n in enumerate(lead_names)}
    out = np.full((len(x), len(STANDARD_LEADS)), np.nan, dtype=np.float32)
    missing = []
    for j, lead in enumerate(STANDARD_LEADS):
        if lead.upper() in pos:
            out[:, j] = x[:, pos[lead.upper()]]
        else:
            missing.append(lead)
    return out, missing


def fill_nans(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Linear interpolation of NaN gaps per lead; an all-NaN lead becomes 0. Returns the filled count."""
    x = x.copy()
    bad = np.isnan(x)
    for j in np.flatnonzero(bad.any(0)):
        ok = ~bad[:, j]
        x[:, j] = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok, j]) if ok.any() else 0.0
    return x, int(bad.sum())


def bandpass(x: np.ndarray, fs: float, low: float, high: float, order: int = 2) -> np.ndarray:
    """Zero-phase Butterworth band-pass: removes baseline wander (< low) and mains / EMG noise (> high)."""
    sos = sps.butter(order, [low, high], "bandpass", fs=fs, output="sos")
    return sps.sosfiltfilt(sos, x, axis=0)


def resample(x: np.ndarray, fs: float, target_fs: float) -> np.ndarray:
    """Polyphase resampling (anti-aliased) to ``target_fs``."""
    if fs == target_fs:
        return x
    r = Fraction(target_fs / fs).limit_denominator(1000)
    return sps.resample_poly(x, r.numerator, r.denominator, axis=0)


def fix_length(x: np.ndarray, n: int) -> tuple[np.ndarray, int]:
    """Centre-crop or zero-pad at the end to ``n`` samples. Returns the number of real (unpadded) samples."""
    if len(x) >= n:
        s = (len(x) - n) // 2
        return x[s:s + n], n
    return np.pad(x, ((0, n - len(x)), (0, 0))), len(x)


def clean_ecg(x: np.ndarray, fs: float, lead_names: list[str], target_fs: float = 500, duration_s: float = 10.0,
              band_hz: tuple[float, float] = (0.5, 40.0)) -> tuple[np.ndarray, dict]:
    """Raw ``[n_samples, n_leads]`` mV record -> float32 ``[target_fs * duration_s, 12]`` mV.

    ``info`` reports what was changed so nothing is altered silently.
    """
    x, missing = standardise_leads(np.asarray(x, dtype=np.float32), lead_names)
    x, n_filled = fill_nans(x)
    x = bandpass(x, fs, *band_hz)
    x = resample(x, fs, target_fs)
    x, n_valid = fix_length(x, int(round(target_fs * duration_s)))
    return x.astype(np.float32), {"missing_leads": missing, "n_nan_filled": n_filled,
                                  "orig_fs": fs, "n_valid_samples": n_valid}
