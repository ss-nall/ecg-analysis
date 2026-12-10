"""Iteration 2 fusion: feature trees on measurements v2 + the selected CNN recipe's seed ensemble.

Usage: python scripts/train_fusion_v2.py --recipe cnn_aux_crop
       python scripts/train_fusion_v2.py --recipe cnn_aux_crop_print --printed --out hybrid_v3   (iteration 3)
--printed: fit on full recordings *and* their printed 3x4 page versions (Experiment B'): trees on both measurement
tables (iteration-2 tree settings, no re-tuning: a record's two versions would straddle CV folds), blend weight on
validation rows of both views (folds grouped by record). The Milestone 5 resnet/transformer are left out (not trained
on printed pages), so uncertainty disagreement is CNN ensemble vs trees.
Needs artifacts/models/v2/<recipe>[_s<seed>]/ (scripts/train_v2.py) and the Milestone 5 resnet/transformer checkpoints
(kept as uncertainty-disagreement members). Tree hyperparameters: cross-validation within the training split. Blend
weight: validation. Per-class weights are used only if they also win out-of-fold *within* validation (5 folds), so the
validation score of the selected model is not inflated by the extra freedom. The test split is not loaded.
Writes artifacts/models/hybrid_v2/: feature_trees.joblib, tree_tuning.csv, preds_val.npz, summary.json (with the
checkpoint list fit_uncertainty.py and CardioLensModel use). MLflow experiment cardiolens-v2.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from src.data.dataset_loader import load_ptbxl_metadata
from src.evaluation.metrics import evaluate_multilabel_model, optimise_thresholds, paired_bootstrap
from src.features.ecg_measurements import build_ptbxl_features
from src.models.hybrid import blend, fit_trees, predict_trees, tabular, tune_trees
from src.utils.config import load_config

WEIGHTS = np.round(np.arange(0, 1.01, 0.05), 2)


def best_weight(y, p_a, p_b, per_class: bool):
    """Weight of ``p_a`` maximising ROC-AUC: one per class, or one maximising the macro mean."""
    s = np.array([[roc_auc_score(y[:, k], blend(p_a[:, k], p_b[:, k], w)) for k in range(y.shape[1])] for w in WEIGHTS])
    return WEIGHTS[s.argmax(0)] if per_class else float(WEIGHTS[s.mean(1).argmax()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recipe", required=True)
    ap.add_argument("--printed", action="store_true")
    ap.add_argument("--out", default="hybrid_v2")
    a = ap.parse_args()
    cfg = load_config()
    art, seed = cfg["paths"]["artifacts_dir"], cfg["model"]["seed"]
    out = art / "models" / a.out
    out.mkdir(parents=True, exist_ok=True)

    runs = sorted(d for d in (art / "models" / "v2").glob(f"{a.recipe}*")
                  if d.name == a.recipe or d.name[len(a.recipe):].startswith("_s"))
    pv = [np.load(d / "preds_val.npz") for d in runs]
    ids, y_va = pv[0]["ecg_id"], pv[0]["y"]
    assert all((p["ecg_id"] == ids).all() for p in pv)
    p_arch = {"cnn_v2": np.mean([p["p"] for p in pv], 0)}
    n_rec = len(ids)
    if a.printed:  # rows: all validation records as recorded, then the same records as printed pages
        p_arch["cnn_v2"] = np.vstack([p_arch["cnn_v2"], np.mean([np.load(d / "preds_val_printed.npz")["p"] for d in runs], 0)])
        ids, y_va = np.r_[ids, ids], np.vstack([y_va, y_va])
    for arch in () if a.printed else ("resnet", "transformer"):
        v = np.load(art / "models" / arch / "preds_val.npz")
        assert (v["ecg_id"] == ids).all()
        p_arch[arch] = v["p"]

    idx = pd.read_csv(cfg["paths"]["data_dir"] / "processed" / f"ptbxl_{cfg['model']['input_fs']}hz_index.csv")
    used = idx[idx.row >= 0]
    ids_tr = used[used.split == "train"].ecg_id.values
    y_tr = used[used.split == "train"][["NORM", "MI", "STTC", "CD", "HYP"]].values.astype(np.float32)
    feats = build_ptbxl_features(cfg, idx)
    X = tabular(feats, load_ptbxl_metadata(cfg["datasets"]["ptbxl"]["root"])).set_index(feats.ecg_id.values)
    F_tr, F_va = X.loc[ids_tr].values, X.loc[ids[:n_rec]].values

    t = time.time()
    if a.printed:
        fp = build_ptbxl_features(cfg, idx, layout="3x4+1")
        Xp = tabular(fp, load_ptbxl_metadata(cfg["datasets"]["ptbxl"]["root"])).set_index(fp.ecg_id.values)[X.columns]
        F_tr, y_tr = np.vstack([F_tr, Xp.loc[ids_tr].values]), np.vstack([y_tr, y_tr])
        F_va = np.vstack([F_va, Xp.loc[ids[:n_rec]].values])
        params = json.loads((art / "models" / "hybrid_v2" / "summary.json").read_text())["tree_params"]
    else:
        params, tuning = tune_trees(F_tr, y_tr, seed=seed)
        tuning.to_csv(out / "tree_tuning.csv", index=False)
    trees = fit_trees(F_tr, y_tr, seed, **params)
    joblib.dump({"models": trees, "columns": list(X.columns), "params": params}, out / "feature_trees.joblib")
    print(f"feature trees v2: {X.shape[1]} inputs, tuned {params} in {time.time() - t:.0f}s", flush=True)
    p_feat = predict_trees(trees, F_va)

    # global vs per-class blend weight, compared out-of-fold within validation
    oof = {"global": np.zeros_like(p_feat), "per_class": np.zeros_like(p_feat)}
    for fit_i, ev_i in GroupKFold(5).split(ids, groups=ids):  # both views of a record stay in one fold
        for kind in oof:
            w = best_weight(y_va[fit_i], p_arch["cnn_v2"][fit_i], p_feat[fit_i], kind == "per_class")
            oof[kind][ev_i] = blend(p_arch["cnn_v2"][ev_i], p_feat[ev_i], w)
    oof_cmp = paired_bootstrap(y_va, oof["global"], oof["per_class"], n=500, seed=seed)
    per_class = bool(oof_cmp.loc["macro", "p_better"] >= 0.95)
    w = best_weight(y_va, p_arch["cnn_v2"], p_feat, per_class)
    weights = {"cnn_v2+features": w.tolist() if per_class else w}

    cand = {"cnn_v2": p_arch["cnn_v2"], "features": p_feat, "cnn_v2+features": blend(p_arch["cnn_v2"], p_feat, w)}
    scores = {k: float(roc_auc_score(y_va, p, average="macro")) for k, p in cand.items()}
    selected = max(scores, key=scores.get)
    np.savez(out / "preds_val.npz", ecg_id=ids, y=y_va, printed=np.arange(len(ids)) >= n_rec,
             **p_arch, **{k: v for k, v in cand.items() if k not in p_arch})
    rel = lambda p: p.relative_to(art / "models").as_posix()
    summary = {"recipe": a.recipe, "cnn_v2_members": [d.name for d in runs], "tree_params": params,
               "val_macro_auc": scores, "blend_weight_deep": weights, "per_class_weights": per_class,
               "oof_per_class_vs_global": {k: round(float(v), 4) for k, v in oof_cmp.loc["macro"].items()},
               "selected": selected,
               "checkpoints": {"cnn_v2": [rel(d / "best.pt") for d in runs],
                               **({} if a.printed else {"resnet": ["resnet/best.pt"], "transformer": ["transformer/best.pt"]})},
               "printed_layout": "3x4+1" if a.printed else None,
               "ood_model": rel(runs[0] / "best.pt")}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    mlflow.set_tracking_uri("sqlite:///" + (art / "mlflow" / "mlflow.db").as_posix())
    mlflow.set_experiment("cardiolens-v2")
    for k, p in cand.items():
        with mlflow.start_run(run_name=f"fusion-{k}"):
            _, o = evaluate_multilabel_model(y_va, p, optimise_thresholds(y_va, p))
            mlflow.log_params({"candidate": k, "selected": k == selected, "recipe": a.recipe, "n_seeds": len(runs), "printed": a.printed,
                               "tree_params": json.dumps(params), "blend_weight_deep": json.dumps(weights.get(k, ""))})
            mlflow.log_metrics({f"val_{m}": v for m, v in o.items()})
    for k, v in sorted(scores.items(), key=lambda kv: -kv[1]):
        print(f"{k:18s} val macro ROC-AUC {v:.4f}  HYP {roc_auc_score(y_va[:, 4], cand[k][:, 4]):.4f}")
    print("per-class weights:", per_class, oof_cmp.loc["macro"].round(4).to_dict(), "| weights:", weights, "| selected:", selected)
