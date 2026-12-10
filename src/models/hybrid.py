"""Measured ECG features + demographics, alone and combined with the deep models.

* ``tabular``: the model-ready feature matrix (measurements from ``src.features.ecg_measurements`` + age + sex).
  Missing (unreliable) measurements stay NaN: gradient-boosted trees route them explicitly, nothing is imputed.
* ``fit_trees`` / ``predict_trees``: one gradient-boosted tree model per class. Early stopping uses an internal
  hold-out of the *training* data, so the validation split stays untouched for model selection.
* ``embeddings``: a trained network's penultimate representation (the input to its ``head``).
* ``blend``: weighted mean of probabilities; the weight is chosen on validation.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
import torch

NON_FEATURES = {"ecg_id", "flags", "qrs_axis_deg"}


def tabular(features: pd.DataFrame, demo: pd.DataFrame) -> pd.DataFrame:
    """Rows aligned with ``features.ecg_id``. ``demo``: PTB-XL metadata indexed by ecg_id (``age``, ``sex``).
    PTB-XL codes ages over 89 as 300 (de-identification), mapped to 90. The QRS axis is circular, so it enters as
    sin/cos."""
    X = features[[c for c in features.columns if c not in NON_FEATURES]].astype(float).copy()
    ax = np.radians(features.qrs_axis_deg.astype(float))
    X["axis_sin"], X["axis_cos"] = np.sin(ax), np.cos(ax)
    d = demo.loc[features.ecg_id]
    X["age"] = d.age.where(d.age < 300, 90).values
    X["sex"] = d.sex.values.astype(float)
    return X.reset_index(drop=True)


def fit_trees(X: np.ndarray, y: np.ndarray, seed: int = 42, **kw) -> list:
    from sklearn.ensemble import HistGradientBoostingClassifier
    p = {"max_iter": 500, "learning_rate": 0.05, "max_leaf_nodes": 31, "l2_regularization": 1.0,
         "early_stopping": True, "validation_fraction": 0.1, "n_iter_no_change": 30, "random_state": seed, **kw}
    return [HistGradientBoostingClassifier(**p).fit(X, y[:, k]) for k in range(y.shape[1])]


TREE_GRID = [{"learning_rate": lr, "max_leaf_nodes": leaves, "min_samples_leaf": msl}
             for lr in (0.03, 0.06) for leaves in (15, 31, 63) for msl in (20, 60)]


def tune_trees(X: np.ndarray, y: np.ndarray, grid=TREE_GRID, folds: int = 4, seed: int = 42) -> tuple[dict, pd.DataFrame]:
    """Tree hyperparameters by ``folds``-fold cross-validation *within the training split* (macro ROC-AUC), so the
    validation split stays untouched for choosing between models."""
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import KFold
    rows = []
    for g in grid:
        sc = []
        for tr, te in KFold(folds, shuffle=True, random_state=seed).split(X):
            sc.append(roc_auc_score(y[te], predict_trees(fit_trees(X[tr], y[tr], seed, **g), X[te]), average="macro"))
        rows.append({**g, "cv_macro_auc": float(np.mean(sc)), "cv_sd": float(np.std(sc))})
    tab = pd.DataFrame(rows).sort_values("cv_macro_auc", ascending=False)
    return dict(grid[int(tab.index[0])]), tab


def predict_trees(models: list, X: np.ndarray) -> np.ndarray:
    return np.stack([m.predict_proba(X)[:, 1] for m in models], 1)


@torch.no_grad()
def embeddings(model: torch.nn.Module, x: torch.Tensor, batch: int = 256) -> np.ndarray:
    """Input of ``model.head`` for every record (the representation the network classifies from)."""
    out = []
    h = model.head.register_forward_pre_hook(lambda m, a: out.append(a[0].cpu().clone()))
    dev = next(model.parameters()).device
    try:
        model.eval()
        for i in range(0, len(x), batch):
            model(x[i:i + batch].to(dev))
    finally:
        h.remove()
    return torch.cat(out).numpy()


def blend(p_a: np.ndarray, p_b: np.ndarray, w: float) -> np.ndarray:
    """``w * p_a + (1 - w) * p_b``; ``w`` a number or one weight per class."""
    w = np.asarray(w, float)
    return w * p_a + (1 - w) * p_b


def load_joblib(path):
    import warnings

    import joblib
    with warnings.catch_warnings():  # joblib's own NumPy 2.5 deprecation (array shape setting), not ours
        warnings.filterwarnings("ignore", "Setting the shape on a NumPy array", DeprecationWarning)
        return joblib.load(path)


@lru_cache(maxsize=4)
def _trees(path):
    """Fitted trees, loaded once per process (``scripts/train_hybrid.py`` rewrites them only in a new process)."""
    return load_joblib(path)


def candidate_proba(name: str, p_arch: dict, F: np.ndarray, E: np.ndarray | None, model_dir, weights: dict) -> np.ndarray:
    """Probabilities of one improvement-round candidate, from the deep models' probabilities ``p_arch``
    (``{"cnn": ..., "resnet": ..., "transformer": ...}``), the tabular features ``F``, the CNN embedding ``E`` and the
    fitted trees in ``model_dir``. ``weights``: chosen blend weights (``summary.json``)."""
    if name in p_arch:
        return p_arch[name]
    if name == "ensemble":
        return np.mean([p_arch[a] for a in sorted(p_arch)], 0)
    if name == "features":
        t = _trees(model_dir / "feature_trees.joblib")  # a DataFrame is cut to the columns the trees were fit on
        return predict_trees(t["models"], F[t["columns"]].values if isinstance(F, pd.DataFrame) else F)
    if name == "hybrid":
        t = _trees(model_dir / "hybrid_trees.joblib")
        if isinstance(F, pd.DataFrame):
            F = F[[c for c in t["columns"] if not c.startswith("emb_")]].values
        return predict_trees(t["models"], np.hstack([E, F]))
    base, other = name.split("+")
    return blend(candidate_proba(base, p_arch, F, E, model_dir, weights),
                 candidate_proba(other, p_arch, F, E, model_dir, weights), weights[name])
