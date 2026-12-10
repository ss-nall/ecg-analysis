"""Clinical ECG measurements from a cleaned 12-lead signal (``clean_ecg`` output, mV, standard lead order).

Method: R peaks on lead II (NeuroKit2); QRS onset/offset on the 12-lead median beat (``qrs_boundaries``); P and T
boundaries by NeuroKit2's DWT delineation on lead II (per beat, then the median over beats); amplitudes from the
per-lead median beat measured against the PR-segment baseline.
A measurement is reported only if at least 3 beats (and half of all beats) give a value in a physiological range;
otherwise it is NaN and named in ``flags``. PR and the P wave are reported only when a P wave is visible in the median
beat and the PR is consistent beat to beat (atrial fibrillation has no P waves; DWT would otherwise place one
anyway). Nothing is filled in or guessed.

Version 2 (after Milestone 6) adds the atrial-overload and Q-wave measurements: P area in II, P in V1 (positive /
negative parts, terminal force), Q amplitude and net QRS area per lead, 12-lead QRS voltage sum and R/S ratio in V1.

Limits: P and T boundaries come from lead II only, and DWT delineation is the least reliable step; paced rhythms
and severe noise are not special-cased (they show up as flags or implausible values, not as corrected ones).
"""
from __future__ import annotations

import warnings

import numpy as np

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
RANGES_MS = {"pr_ms": (80, 400), "qrs_ms": (40, 200), "qt_ms": (200, 650), "p_dur_ms": (40, 200)}
PRE_S, POST_S = 0.25, 0.45  # median-beat window around each R peak
MIN_BEATS = 3
# Chosen on a training-split sample (NORM / CRBBB / CLBBB / AFIB / 1AVB records), see notebook section 10:
QRS_FRAC = 0.05       # slope threshold for global QRS onset/offset: NORM median 90 ms, CRBBB 150 ms
PR_MAX_IQR_MS = 60    # beat-to-beat PR spread above this = no consistent P-QRS relation (e.g. AF)
P_MIN_MV = 0.05       # median-beat P wave in II smaller than this = no visible P wave


def _interval(a, b, fs, rng, max_iqr_ms=None):
    """Median of per-beat ``b - a`` in ms when enough beats give a plausible value (and, with ``max_iqr_ms``, they
    agree: interquartile range at most that), else NaN."""
    v = (np.asarray(b, float) - np.asarray(a, float)) * 1000 / fs
    v = v[np.isfinite(v) & (v >= rng[0]) & (v <= rng[1])]
    if len(v) < max(MIN_BEATS, len(a) / 2) or (max_iqr_ms is not None and np.subtract(*np.percentile(v, [75, 25])) > max_iqr_ms):
        return np.nan
    return float(np.median(v))


def _rel(points, r, fs):
    """Median position of a delineation point relative to its R peak, in samples (NaN if mostly missing)."""
    v = np.asarray(points, float) - r
    v = v[np.isfinite(v)]
    return float(np.median(v)) if len(v) >= max(MIN_BEATS, len(r) / 2) else np.nan


def qrs_boundaries(med: np.ndarray, fs: float, r_i: int, frac: float = 0.15, quiet_ms: float = 20):
    """Global QRS onset/offset (sample indices) on a 12-lead median beat: the summed absolute slope over all leads
    (10 ms smoothing) falls below ``frac`` of its QRS peak, and stays below it for ``quiet_ms``. None if not found."""
    d = np.abs(np.diff(med, axis=0)).sum(1)
    k = max(1, int(0.01 * fs))
    d = np.convolve(d, np.ones(k) / k, "same")
    w = int(0.12 * fs)
    m = r_i - w + int(np.argmax(d[r_i - w:r_i + w]))
    thr, q = frac * d[m], max(1, int(quiet_ms * fs / 1000))
    below = d < thr
    on = next((i + 1 for i in range(m, max(q, m - int(0.15 * fs)), -1) if below[i - q + 1:i + 1].all()), None)
    off = next((i for i in range(m, min(len(d) - q, m + int(0.2 * fs))) if below[i:i + q].all()), None)
    return (on, off) if on is not None and off is not None else (None, None)


def extract_features(sig: np.ndarray, fs: float) -> dict:
    """Measurements for one record ``sig [samples, 12]`` (mV). Returns a flat dict; ``flags`` lists what is unreliable."""
    import neurokit2 as nk
    out = {k: np.nan for k in ("hr_bpm", "rr_mean_ms", "rr_sdnn_ms", "rr_rmssd_ms", *RANGES_MS, "qtc_bazett_ms",
                               "qtc_fridericia_ms", "p_amp_ii_mv", "qrs_axis_deg", "sokolow_lyon_mv", "cornell_mv",
                               "beat_consistency", "p_V1_pos_mv", "p_V1_neg_mv", "ptf_V1_mv_ms", "p_area_II_mv_ms",
                               "qrs_voltage_sum_mv", "rs_ratio_V1")}
    for lead in LEADS:
        for m in ("r", "s", "q", "st", "t"):
            out[f"{m}_{lead}_mv"] = np.nan
        out[f"qrs_area_{lead}_mv_ms"] = np.nan
    flags = []
    ii = sig[:, 1].astype(float)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = np.asarray(nk.ecg_peaks(ii, sampling_rate=fs)[1]["ECG_R_Peaks"], int)
    except Exception:
        r = np.array([], int)
    out["n_beats"] = len(r)
    if len(r) < MIN_BEATS + 1:
        return {**out, "flags": "too_few_beats"}
    rr = np.diff(r) * 1000 / fs
    out.update(hr_bpm=60000 / np.median(rr), rr_mean_ms=rr.mean(), rr_sdnn_ms=rr.std(),
               rr_rmssd_ms=np.sqrt(np.mean(np.diff(rr) ** 2)) if len(rr) > 1 else np.nan)

    # median beat per lead (amplitudes against the PR-segment baseline)
    pre, post = int(PRE_S * fs), int(POST_S * fs)
    rb = r[(r >= pre) & (r + post <= len(sig))]
    if len(rb) < MIN_BEATS:
        return {**out, "flags": "too_few_full_beats"}
    beats = np.stack([sig[i - pre:i + post] for i in rb])  # [beats, window, 12]
    med = np.median(beats, 0)
    out["beat_consistency"] = float(np.median([np.corrcoef(b[:, 1], med[:, 1])[0, 1] for b in beats]))
    if out["beat_consistency"] < 0.8:
        flags.append("inconsistent_beats")
    ms = lambda t: int(round(t * fs / 1000))
    qrs_on, qrs_off = qrs_boundaries(med, fs, pre, QRS_FRAC)
    if qrs_on is None:
        return {**out, "flags": ";".join(flags + ["no_qrs_boundaries"])}
    out["qrs_ms"] = (qrs_off - qrs_on) * 1000 / fs
    if not RANGES_MS["qrs_ms"][0] <= out["qrs_ms"] <= RANGES_MS["qrs_ms"][1]:
        return {**out, "qrs_ms": np.nan, "flags": ";".join(flags + ["qrs_ms_unreliable"])}

    # P and T boundaries: NeuroKit2 DWT on lead II, per beat; intervals measured to the global QRS onset
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = nk.ecg_delineate(ii, r, sampling_rate=fs, method="dwt")[1]
    except Exception:
        w = {}
    g = lambda k: np.asarray(w.get(k, [np.nan] * len(r)), float)
    on_abs = r - pre + qrs_on  # global QRS onset per beat
    out["pr_ms"] = _interval(g("ECG_P_Onsets"), on_abs, fs, RANGES_MS["pr_ms"], PR_MAX_IQR_MS)
    out["qt_ms"] = _interval(on_abs, g("ECG_T_Offsets"), fs, RANGES_MS["qt_ms"])
    out["p_dur_ms"] = _interval(g("ECG_P_Onsets"), g("ECG_P_Offsets"), fs, RANGES_MS["p_dur_ms"])
    rr_s = np.median(rr) / 1000
    out["qtc_bazett_ms"] = out["qt_ms"] / np.sqrt(rr_s)
    out["qtc_fridericia_ms"] = out["qt_ms"] / rr_s ** (1 / 3)

    on, off = qrs_on, qrs_off
    base = med[max(0, on - ms(30)):max(1, on - ms(10))].mean(0)
    qrs = med[on:off + 1] - base
    t_end = min(len(med), on + ms(out["qt_ms"])) if np.isfinite(out["qt_ms"]) else len(med)
    st_i = off + ms(60)
    for j, lead in enumerate(LEADS):
        out[f"r_{lead}_mv"], out[f"s_{lead}_mv"] = float(qrs[:, j].max()), float(qrs[:, j].min())
        out[f"q_{lead}_mv"] = float(min(0.0, qrs[:ms(40), j].min()))  # initial negative deflection (Q wave)
        out[f"qrs_area_{lead}_mv_ms"] = float(qrs[:, j].sum() * 1000 / fs)
        if st_i < len(med):
            out[f"st_{lead}_mv"] = float(med[st_i, j] - base[j])
        tw = med[off + ms(100):t_end, j] - base[j]
        if len(tw):
            out[f"t_{lead}_mv"] = float(tw[np.argmax(np.abs(tw))])
    p_win = slice(max(0, on - ms(250)), max(1, on - ms(40)))
    pw, pv1 = med[p_win, 1] - base[1], med[p_win, 6] - base[6]
    out["p_amp_ii_mv"] = float(pw[np.argmax(np.abs(pw))])
    # atrial overload: P area in II, biphasic P in V1 and its negative terminal force (area of the negative part in
    # the second half of the P window, mV*ms; the classic criterion is depth x duration)
    out["p_area_II_mv_ms"] = float(np.abs(pw).sum() * 1000 / fs)
    out["p_V1_pos_mv"], out["p_V1_neg_mv"] = float(max(0.0, pv1.max())), float(min(0.0, pv1.min()))
    out["ptf_V1_mv_ms"] = float(-np.clip(pv1[len(pv1) // 2:], None, 0).sum() * 1000 / fs)
    if np.isnan(out["pr_ms"]) or abs(out["p_amp_ii_mv"]) < P_MIN_MV:  # no P wave we can trust: report none of it
        out.update(pr_ms=np.nan, p_dur_ms=np.nan, p_amp_ii_mv=np.nan, p_area_II_mv_ms=np.nan, p_V1_pos_mv=np.nan,
                   p_V1_neg_mv=np.nan, ptf_V1_mv_ms=np.nan)
        flags.append("no_consistent_p_wave")
    flags += [f"{k}_unreliable" for k in ("qt_ms", "p_dur_ms") if np.isnan(out[k]) and not (k == "p_dur_ms" and "no_consistent_p_wave" in flags)]
    net = lambda lead: out[f"r_{lead}_mv"] + out[f"s_{lead}_mv"]
    out["qrs_axis_deg"] = float(np.degrees(np.arctan2(net("aVF"), net("I"))))
    out["sokolow_lyon_mv"] = -out["s_V1_mv"] + max(out["r_V5_mv"], out["r_V6_mv"])
    out["cornell_mv"] = out["r_aVL_mv"] - out["s_V3_mv"]
    out["qrs_voltage_sum_mv"] = float(sum(out[f"r_{l}_mv"] - out[f"s_{l}_mv"] for l in LEADS))
    out["rs_ratio_V1"] = float(min(20.0, out["r_V1_mv"] / max(-out["s_V1_mv"], 0.05)))  # tall R in V1: RVH
    return {**out, "flags": ";".join(flags)}


def _features_job(args):
    from src.data.wfdb_loader import load_record
    from src.digitization.lead_detection import printed_view
    from src.preprocessing.signal_cleaning import clean_ecg
    path, fs, duration, band, layout = args
    x, meta = load_record(path)
    if layout:  # measured on what a printed page of this layout keeps (Experiment B')
        x = printed_view(x, meta["fs"], meta["lead_names"], layout)
    return extract_features(clean_ecg(x, meta["fs"], meta["lead_names"], fs, duration, band)[0], fs)


def build_ptbxl_features(cfg: dict, index, fs: int = 500, rebuild: bool = False, workers: int = 4,
                         layout: str | None = None):
    """Feature table for every modelling record of PTB-XL (``index`` from ``build_ptbxl_cache``, rows with
    ``row >= 0``), measured on ``clean_ecg`` output at ``fs``. Cached as ``data/processed/ptbxl_features.csv``.
    No fitting is involved, so computing it for every split leaks nothing. ``layout`` (e.g. "3x4+1"): measure the
    printed-page version instead, cached as ``ptbxl_features_printed.csv``."""
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    f = cfg["paths"]["data_dir"] / "processed" / f"ptbxl_features{'_printed' if layout else ''}.csv"
    if f.exists() and not rebuild:
        return pd.read_csv(f, keep_default_na=False, na_values=[""]).assign(flags=lambda d: d["flags"].fillna("").astype(str))
    used = index[index.row >= 0]
    pre = cfg["preprocessing"]
    jobs = [(cfg["datasets"]["ptbxl"]["root"] / p, fs, pre["duration_s"], tuple(pre["bandpass_hz"]), layout) for p in used.filename_hr]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_features_job, jobs, chunksize=64))
    out = pd.DataFrame(rows).assign(ecg_id=used.ecg_id.values)
    out = out[["ecg_id", *[c for c in out.columns if c != "ecg_id"]]]
    out.to_csv(f, index=False)
    return out
