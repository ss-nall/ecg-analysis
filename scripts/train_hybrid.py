"""Improvement round after Milestone 5: measured features, the 3-model ensemble, and their combinations.

Usage: python scripts/train_hybrid.py
Needs the Milestone 5 checkpoints (scripts/train_models.py). Fits on the training split, compares every candidate
on the validation split, and selects by validation macro ROC-AUC. The test split is not loaded here.
Writes artifacts/models/hybrid/: feature_trees.joblib, hybrid_trees.joblib, preds_val.npz (one array per
candidate), summary.json (validation scores, blend weights, selected candidate). Every candidate is logged as an
MLflow run in experiment cardiolens-m5-improvement (artifacts/mlflow/mlflow.db).
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import numpy as np
import pandas as pd

from src.data.dataset_loader import load_ptbxl_metadata
from src.data.signal_cache import load_model_splits
from src.features.ecg_measurements import build_ptbxl_features
from src.models.hybrid import candidate_proba, embeddings, fit_trees, tabular
from src.models.predict import load_model
from src.evaluation.metrics import evaluate_multilabel_model, optimise_thresholds
from src.models.train import macro_auc
from src.utils.config import load_config

ARCHS = ("cnn", "resnet", "transformer")
WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)

if __name__ == "__main__":
    cfg = load_config()
    art, seed = cfg["paths"]["artifacts_dir"], cfg["model"]["seed"]
    out = art / "models" / "hybrid"
    out.mkdir(parents=True, exist_ok=True)
    data = load_model_splits(cfg, ("train", "val"))
    idx = pd.read_csv(cfg["paths"]["data_dir"] / "processed" / f"ptbxl_{cfg['model']['input_fs']}hz_index.csv")
    feats = build_ptbxl_features(cfg, idx)
    X = tabular(feats, load_ptbxl_metadata(cfg["datasets"]["ptbxl"]["root"])).set_index(feats.ecg_id.values)
    F = {sp: X.loc[data[f"ids_{sp}"]].values for sp in ("train", "val")}
    y_tr, y_va = data["y_train"], data["y_val"]

    t = time.time()
    trees = fit_trees(F["train"], y_tr, seed)
    joblib.dump({"models": trees, "columns": list(X.columns)}, out / "feature_trees.joblib")
    print(f"features-only trees: {time.time() - t:.0f}s", flush=True)

    t = time.time()
    cnn, _ = load_model(art / "models" / "cnn" / "best.pt")
    E = {sp: embeddings(cnn, data[f"x_{sp}"]) for sp in ("train", "val")}
    hyb = fit_trees(np.hstack([E["train"], F["train"]]), y_tr, seed)
    joblib.dump({"models": hyb, "columns": [f"emb_{i}" for i in range(E["train"].shape[1])] + list(X.columns)},
                out / "hybrid_trees.joblib")
    print(f"hybrid trees (CNN embedding + features): {time.time() - t:.0f}s", flush=True)

    val = {a: np.load(art / "models" / a / "preds_val.npz") for a in ARCHS}
    assert all((v["ecg_id"] == data["ids_val"]).all() for v in val.values())
    p_arch = {a: val[a]["p"] for a in ARCHS}
    get = lambda name, w=None: candidate_proba(name, p_arch, F["val"], E["val"], out, w or {})
    cand = {name: get(name) for name in ("cnn", "ensemble", "features", "hybrid")}
    weights = {}
    for base in ("cnn", "ensemble"):  # blend weight of the deep model, chosen on validation
        name = f"{base}+features"
        scores = [macro_auc(y_va, get(name, {name: w})) for w in WEIGHTS]
        weights[name] = float(WEIGHTS[int(np.argmax(scores))])
        cand[name] = get(name, weights)

    scores = {k: macro_auc(y_va, p) for k, p in cand.items()}
    selected = max(scores, key=scores.get)
    np.savez(out / "preds_val.npz", ecg_id=data["ids_val"], y=y_va, **cand)
    (out / "summary.json").write_text(json.dumps({"val_macro_auc": scores, "blend_weight_deep": weights,
                                                  "selected": selected}, indent=2))
    mlflow.set_tracking_uri("sqlite:///" + (art / "mlflow" / "mlflow.db").as_posix())
    mlflow.set_experiment("cardiolens-m5-improvement")
    parts = {"cnn": "cnn/best.pt", "ensemble": "cnn, resnet, transformer best.pt", "features": "hybrid/feature_trees.joblib",
             "hybrid": "cnn/best.pt + hybrid/hybrid_trees.joblib"}
    for k, p in cand.items():
        with mlflow.start_run(run_name=k):
            _, o = evaluate_multilabel_model(y_va, p, optimise_thresholds(y_va, p))
            mlflow.log_params({"candidate": k, "selected": k == selected, "seed": seed, "n_train": len(y_tr),
                               "blend_weight_deep": weights.get(k, ""),
                               "components": " + ".join(parts[c] for c in k.split("+"))})
            mlflow.log_metrics({f"val_{m}": v for m, v in o.items()})
    for k, v in sorted(scores.items(), key=lambda kv: -kv[1]):
        print(f"{k:20s} val macro ROC-AUC {v:.4f}")
    print("selected:", selected, "weights:", weights)
