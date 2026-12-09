"""Multi-label evaluation: every diagnostic class is scored independently.

Per class: confusion counts, sensitivity (= recall), specificity, precision, F1, ROC-AUC, PR-AUC, Brier score and
expected calibration error (ECE). Overall: macro / micro F1 and macro ROC-AUC / PR-AUC. Thresholds are chosen on the
validation split (``optimise_thresholds``) and then applied unchanged to any other split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.data.label_mapping import SUPERCLASSES


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = (pred & (y == 1)).sum()
    return 2 * tp / max(pred.sum() + (y == 1).sum(), 1)


def optimise_thresholds(y: np.ndarray, p: np.ndarray, grid: np.ndarray | None = None) -> np.ndarray:
    """Per-class threshold maximising F1 on the given (validation) data."""
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2) if grid is None else grid
    return np.array([grid[int(np.argmax([_f1(y[:, k], p[:, k] >= t) for t in grid]))] for k in range(y.shape[1])])


def calibration_bins(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table for one class: equal-width probability bins, mean prediction vs observed frequency."""
    b = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    df = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(mean_pred=("p", "mean"), frac_pos=("y", "mean"),
                                                                    n=("y", "size"))
    return df.reset_index()


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    c = calibration_bins(y, p, n_bins)
    return float((c.n * (c.mean_pred - c.frac_pos).abs()).sum() / c.n.sum())


def evaluate_multilabel_model(y: np.ndarray, p: np.ndarray, thresholds=0.5, classes=SUPERCLASSES
                              ) -> tuple[pd.DataFrame, dict]:
    """``(per_class table, overall dict)`` for labels ``y`` and probabilities ``p`` (both ``[n, n_classes]``)."""
    th = np.broadcast_to(np.asarray(thresholds, float), (y.shape[1],))
    pred = p >= th
    rows = []
    for k, c in enumerate(classes):
        yk, pk = y[:, k] == 1, pred[:, k]
        both = 0 < yk.sum() < len(yk)  # AUCs need both outcomes present
        tp, fp, fn, tn = int((pk & yk).sum()), int((pk & ~yk).sum()), int((~pk & yk).sum()), int((~pk & ~yk).sum())
        rows.append({"class": c, "threshold": th[k], "n_pos": int(yk.sum()), "prevalence": yk.mean(),
                     "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
                     "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1),
                     "f1": 2 * tp / max(2 * tp + fp + fn, 1),
                     "roc_auc": roc_auc_score(yk, p[:, k]) if both else np.nan,
                     "pr_auc": average_precision_score(yk, p[:, k]) if both else np.nan,
                     "brier": float(((p[:, k] - yk) ** 2).mean()), "ece": expected_calibration_error(yk, p[:, k])})
    table = pd.DataFrame(rows).set_index("class")
    overall = {"macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
               "micro_f1": float(f1_score(y, pred, average="micro", zero_division=0)),
               "macro_roc_auc": float(table.roc_auc.mean()), "macro_pr_auc": float(table.pr_auc.mean()),
               "macro_sensitivity": float(table.sensitivity.mean()), "macro_specificity": float(table.specificity.mean())}
    return table, overall


def error_analysis(meta: pd.DataFrame, y: np.ndarray, p: np.ndarray, thresholds, by: str,
                   classes=SUPERCLASSES, min_n: int = 30, min_pos: int = 10) -> pd.DataFrame:
    """Sensitivity and specificity per class within each group of ``meta[by]`` (groups with < ``min_n`` records
    are dropped as too small to interpret; sensitivity is NaN below ``min_pos`` positives)."""
    rows = []
    for g, ix in meta.groupby(by, observed=True).indices.items():
        if len(ix) < min_n:
            continue
        t, _ = evaluate_multilabel_model(y[ix], p[ix], thresholds, classes)
        for c, r in t.iterrows():
            rows.append({by: g, "class": c, "n": len(ix), "n_pos": r.n_pos, "sensitivity": r.sensitivity if r.n_pos >= min_pos else np.nan,
                         "specificity": r.specificity})
    return pd.DataFrame(rows)


def paired_bootstrap(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, classes=SUPERCLASSES, n: int = 1000,
                     seed: int = 0) -> pd.DataFrame:
    """ROC-AUC of ``p_b`` minus ``p_a`` on the same records, per class and macro: observed difference, 95 %
    bootstrap interval and the share of resamples where ``p_b`` is better. Pairing removes the record-sampling noise
    both models share, so small real differences become visible."""
    rng = np.random.default_rng(seed)
    def diffs(i):
        d = [roc_auc_score(y[i, k], p_b[i, k]) - roc_auc_score(y[i, k], p_a[i, k]) for k in range(y.shape[1])]
        return d + [float(np.mean(d))]
    obs = diffs(np.arange(len(y)))
    boot = np.array([diffs(rng.integers(0, len(y), len(y))) for _ in range(n)])
    return pd.DataFrame({"auc_diff": obs, "ci_low": np.percentile(boot, 2.5, 0), "ci_high": np.percentile(boot, 97.5, 0),
                         "p_better": (boot > 0).mean(0)}, index=[*classes, "macro"])
