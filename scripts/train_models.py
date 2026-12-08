"""Tune (Optuna) and train every architecture on PTB-XL (Experiment A), tracked in MLflow.

Usage: python scripts/train_models.py [--arch resnet] [--smoke]
Writes artifacts/models/<arch>/best.pt and preds_val.npz; MLflow: artifacts/mlflow/mlflow.db; Optuna:
artifacts/optuna/optuna.db (resumable). Uses the train and validation splits only.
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

import mlflow
import numpy as np

from src.data.signal_cache import load_model_splits
from src.models.train import predict_logits, train_model, tune
from src.utils.config import load_config


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", action="append")
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the pipeline end to end")
    a = ap.parse_args()
    cfg = load_config()
    mc, tc = cfg["model"], cfg["model"]["tuning"]
    art = cfg["paths"]["artifacts_dir"]
    (art / "mlflow").mkdir(parents=True, exist_ok=True); (art / "optuna").mkdir(parents=True, exist_ok=True)
    tag = "smoke" if a.smoke else "m5"
    mlflow.set_tracking_uri("sqlite:///" + (art / "mlflow" / "mlflow.db").as_posix())
    mlflow.set_experiment(f"cardiolens-{tag}")
    data = load_model_splits(cfg, ("train", "val"))
    if a.smoke:
        for sp in ("train", "val"):
            data[f"x_{sp}"], data[f"y_{sp}"] = data[f"x_{sp}"][:512], data[f"y_{sp}"][:512]
    data["batch_size"] = mc["batch_size"]
    storage = "sqlite:///" + (art / "optuna" / f"optuna{'_smoke' if a.smoke else ''}.db").as_posix()
    for arch in a.arch or mc["architectures"]:
        t = time.time()
        with mlflow.start_run(run_name=f"tune-{arch}"):
            study = tune(arch, data, 2 if a.smoke else tc["n_trials"], 1 if a.smoke else tc["epochs_per_trial"],
                         tc["train_fraction"], mc["seed"], storage)
            mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
            mlflow.log_metric("best_trial_val_macro_auc", study.best_value)
        print(f"{arch}: tuned in {time.time() - t:.0f}s, best {study.best_value:.4f} {study.best_params}", flush=True)
        out_dir = art / "models" / (f"smoke_{arch}" if a.smoke else arch)
        res = train_model(arch, study.best_params, data, 2 if a.smoke else mc["max_epochs"], mc["patience"],
                          mc["seed"], checkpoint=out_dir / "best.pt")
        p = 1 / (1 + np.exp(-predict_logits(res["model"], data["x_val"])))
        np.savez(out_dir / "preds_val.npz", ecg_id=data["ids_val"], y=data["y_val"], p=p)
        (out_dir / "summary.json").write_text(json.dumps({"best_epoch": res["best_epoch"], "val_macro_auc": res["best_score"],
                                                          "params": study.best_params, "seconds": time.time() - t}, indent=2))
        print(f"{arch}: final best epoch {res['best_epoch']}, val macro AUC {res['best_score']:.4f}, {time.time() - t:.0f}s", flush=True)
