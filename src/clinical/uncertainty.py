"""Uncertainty and input rejection: when the model should not be trusted, or should not answer at all.

Four layers, all fitted or tuned on train/validation only:
1. **Calibration** (``fit_calibrators``): per-class isotonic or Platt mapping on validation probabilities; the method
   is chosen by cross-validation *within* validation (``choose_calibration``).
2. **Predictive uncertainty** (``decision_uncertainty``, ``disagreement``): how close each output is to its decision
   threshold, and how much independent models (CNN, ResNet, Transformer, measured-feature trees) disagree.
3. **Out-of-distribution detection** (``MahalanobisOOD``): distance of the CNN representation from the training
   distribution (Ledoit-Wolf covariance). Threshold = a high quantile of validation distances.
4. **Input-quality gate** (``quality_gate``): rejects inputs with no usable ECG or no trustworthy reading
   (signal-quality rules from Milestone 2, measurement flags from section 10, amplitude and limb-lead plausibility,
   or an OOD distance above threshold), with the reasons.

**Selective prediction** (``risk_coverage``): answer only for the most certain records; the abstention threshold is
set on validation for a target coverage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.metrics import expected_calibration_error

REJECT_FLAGS = ("too_few_beats", "too_few_full_beats", "no_qrs_boundaries")


# ---------------------------------------------------------------- 1. calibration
def fit_calibrators(y: np.ndarray, p: np.ndarray, method: str) -> list:
    """One calibrator per class: ``"isotonic"``, ``"platt"`` (logistic on the logit) or ``"none"``."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    cals = []
    for k in range(y.shape[1]):
        if method == "isotonic":
            cals.append(IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p[:, k], y[:, k]))
        elif method == "platt":
            cals.append(LogisticRegression(C=1e4).fit(_logit(p[:, [k]]), y[:, k]))
        else:
            cals.append(None)
    return cals


def apply_calibrators(cals: list, p: np.ndarray) -> np.ndarray:
    out = np.empty_like(p, dtype=float)
    for k, c in enumerate(cals):
        if c is None:
            out[:, k] = p[:, k]
        elif hasattr(c, "predict_proba"):
            out[:, k] = c.predict_proba(_logit(p[:, [k]]))[:, 1]
        else:
            out[:, k] = c.predict(p[:, k])
    return out


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def choose_calibration(y: np.ndarray, p: np.ndarray, methods=("none", "platt", "isotonic"), folds: int = 5,
                       seed: int = 42) -> tuple[str, pd.DataFrame]:
    """Cross-validated (within the given data) mean ECE and Brier score per method; returns the method with the
    lowest mean ECE and the table."""
    from sklearn.model_selection import KFold
    rows = []
    for m in methods:
        for f, (tr, te) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(p)):
            pc = apply_calibrators(fit_calibrators(y[tr], p[tr], m), p[te])
            for k in range(y.shape[1]):
                rows.append({"method": m, "fold": f, "class": k, "ece": expected_calibration_error(y[te, k], pc[:, k]),
                             "brier": float(((pc[:, k] - y[te, k]) ** 2).mean())})
    tab = pd.DataFrame(rows).groupby("method")[["ece", "brier"]].mean()
    return str(tab.ece.idxmin()), tab


# ---------------------------------------------------------------- 2. predictive uncertainty
def decision_uncertainty(p: np.ndarray, thresholds) -> np.ndarray:
    """Per record, the largest over classes of ``1 - |p - t| / max(t, 1 - t)``: 1 = some output sits exactly on its
    threshold, 0 = every output is as far from its threshold as possible."""
    t = np.broadcast_to(np.asarray(thresholds, float), p.shape)
    return (1 - np.abs(p - t) / np.maximum(t, 1 - t)).max(1)


def disagreement(members: list[np.ndarray]) -> np.ndarray:
    """Per record, the largest over classes of the standard deviation of the members' probabilities."""
    return np.stack(members).std(0).max(1)


def uncertainty_scores(p_cal: np.ndarray, thresholds, members: list[np.ndarray], ref: dict | None = None) -> dict:
    """``decision``, ``disagreement`` and ``combined`` (mean of the two expressed as percentiles of the reference,
    i.e. validation, distributions ``ref = {"decision": ..., "disagreement": ...}``; the data itself if None)."""
    u = {"decision": decision_uncertainty(p_cal, thresholds), "disagreement": disagreement(members)}
    ref = ref or u
    pct = lambda v, r: np.searchsorted(np.sort(r), v) / len(r)
    u["combined"] = (pct(u["decision"], ref["decision"]) + pct(u["disagreement"], ref["disagreement"])) / 2
    return u


# ---------------------------------------------------------------- 3. out-of-distribution
class MahalanobisOOD:
    """Mahalanobis distance of a representation from the training distribution (one Gaussian, Ledoit-Wolf shrunk)."""

    def fit(self, emb: np.ndarray) -> "MahalanobisOOD":
        from sklearn.covariance import LedoitWolf
        self.cov_ = LedoitWolf().fit(emb)
        return self

    def score(self, emb: np.ndarray) -> np.ndarray:
        return np.sqrt(self.cov_.mahalanobis(emb))

    def set_threshold(self, emb_val: np.ndarray, quantile: float) -> float:
        self.threshold_ = float(np.quantile(self.score(emb_val), quantile))
        return self.threshold_


# ---------------------------------------------------------------- 4. input-quality gate
def quality_gate(quality: pd.DataFrame, features: pd.DataFrame, ood_score: np.ndarray, ood_threshold: float,
                 rules: dict, min_qrs_mv: float = 0.5) -> pd.DataFrame:
    """``accepted`` and ``reject_reasons`` per record. ``quality``: ``signal_quality_metrics`` rows (raw signal);
    ``features``: ``extract_features`` rows (``flags`` and R/S amplitudes). Flagged-but-usable quality (Milestone 2) is
    not rejected; only inputs with no usable ECG or no trustworthy reading are:

    * ``signal_unusable``: Milestone 2 exclusion rules (unreadable, all NaN, >= 6 flat leads)
    * ``no_measurable_beats``: no heartbeat / QRS could be measured (section 10 flags)
    * ``implausible_amplitude``: largest QRS amplitude over all 12 leads below ``min_qrs_mv`` (gain or unit error;
      fewer than 0.05 % of PTB-XL training records)
    * ``possible_limb_reversal``: net QRS negative in I and positive in aVR (arm electrodes swapped, or dextrocardia:
      either way, check the electrodes and repeat)
    * ``out_of_distribution``: Mahalanobis distance above the validation threshold
    """
    from src.preprocessing.quality_assessment import quality_status
    q = quality_status(quality.reset_index(drop=True), rules)
    f = features.reset_index(drop=True)
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    qrs_amp = pd.concat([f[f"r_{l}_mv"] - f[f"s_{l}_mv"] for l in leads], axis=1).max(axis=1)
    net = lambda l: f[f"r_{l}_mv"] + f[f"s_{l}_mv"]
    reasons = pd.DataFrame({
        "signal_unusable": q.quality_status.eq("excluded").values,
        "no_measurable_beats": f["flags"].fillna("").astype(str).str.contains("|".join(REJECT_FLAGS)).values,
        "implausible_amplitude": (qrs_amp < min_qrs_mv).values,
        "possible_limb_reversal": ((net("I") < 0) & (net("aVR") > 0)).values,
        "out_of_distribution": np.asarray(ood_score) > ood_threshold})
    return pd.DataFrame({"accepted": ~reasons.any(axis=1),
                         "reject_reasons": reasons.dot(reasons.columns + ";").str.rstrip(";")})


# ---------------------------------------------------------------- selective prediction
def risk_coverage(error: np.ndarray, uncertainty: np.ndarray) -> pd.DataFrame:
    """Answer the least uncertain records first: for each coverage (share answered), the mean ``error`` of the
    answered records. ``error`` is any per-record loss (e.g. share of the five decisions that are wrong)."""
    o = np.argsort(uncertainty, kind="stable")
    e = np.asarray(error, float)[o]
    n = np.arange(1, len(e) + 1)
    return pd.DataFrame({"coverage": n / len(e), "risk": np.cumsum(e) / n, "threshold": np.asarray(uncertainty)[o]})


def abstention_threshold(uncertainty_val: np.ndarray, target_coverage: float) -> float:
    """Uncertainty above which the system abstains, so that ``target_coverage`` of validation records are answered."""
    return float(np.quantile(uncertainty_val, target_coverage))
