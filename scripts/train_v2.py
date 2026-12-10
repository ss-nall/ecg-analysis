"""Iteration 2: training-recipe experiments for the CNN backbone, then a multi-seed ensemble.

Usage: python scripts/train_v2.py --exp cnn_aux --exp cnn_crop ...   (names from EXPERIMENTS; seeds via --seed)
Each run starts from the Milestone 5 tuned CNN hyperparameters and changes one thing. Selection uses the validation
split only (paired bootstrap against the Milestone 5 CNN, see the notebook); the test split is not loaded.
Writes artifacts/models/v2/<name>[_s<seed>]/best.pt, preds_val.npz, summary.json; MLflow experiment cardiolens-v2
(tracking URI from MLFLOW_TRACKING_URI if set, else artifacts/mlflow/mlflow.db). A run whose summary.json already exists
is skipped, so an interrupted batch (e.g. a Colab disconnect) resumes where it stopped. Uses CUDA when available.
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
import pandas as pd
import torch
from scipy.special import expit

from src.data.dataset_loader import load_ptbxl_metadata
from src.data.label_mapping import ptbxl_subclasses
from src.data.signal_cache import load_model_splits
from src.models.train import DEVICE, macro_auc, predict_logits, train_model
from src.utils.config import load_config

LONG = {"max_epochs": 60, "patience": 10}  # crop epochs are ~4x shorter, so allow more of them
EXPERIMENTS = {  # name: (overrides of the M5 CNN params, schedule overrides)
    "cnn_aux": ({"aux_weight": 0.5}, {}),
    "cnn_crop": ({"crop_s": 2.5, "noise": 0.05}, LONG),
    "cnn_aux_crop": ({"aux_weight": 0.5, "crop_s": 2.5, "noise": 0.05}, LONG),
    "cnn_wide_aux": ({"aux_weight": 0.5, "width": 128}, {}),
    "cnn_wide_aux_crop": ({"aux_weight": 0.5, "crop_s": 2.5, "noise": 0.05, "width": 128}, LONG),
    # iteration 3: half of each batch as a printed 3x4 page would give it (Experiment B'); selection on full + printed val
    "cnn_aux_crop_print": ({"aux_weight": 0.5, "crop_s": 2.5, "noise": 0.05, "printed_p": 0.5}, LONG),
}


def subclass_targets(cfg, ids) -> tuple[np.ndarray, list]:
    root = cfg["datasets"]["ptbxl"]["root"]
    ptb, st = load_ptbxl_metadata(root), pd.read_csv(root / "scp_statements.csv", index_col=0)
    names = sorted(set(st[st.diagnostic == 1].diagnostic_subclass) - {"NORM"})  # NORM duplicates its superclass
    sub = ptb.loc[ids, "scp_codes"].map(lambda c: set(ptbxl_subclasses(c, st)))
    return np.array([[n in s for n in names] for s in sub], np.float32), names


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", action="append", required=True, choices=list(EXPERIMENTS))
    ap.add_argument("--seed", type=int, action="append")
    a = ap.parse_args()
    cfg = load_config()
    art, mc = cfg["paths"]["artifacts_dir"], cfg["model"]
    base = json.loads((art / "models" / "cnn" / "summary.json").read_text())["params"]
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI") or "sqlite:///" + (art / "mlflow" / "mlflow.db").as_posix())
    mlflow.set_experiment("cardiolens-v2")
    printed = any(EXPERIMENTS[n][0].get("printed_p") for n in a.exp)
    if printed and any(not EXPERIMENTS[n][0].get("printed_p") for n in a.exp):
        ap.error("run printed-layout experiments separately (they change how the best epoch is selected)")
    data = load_model_splits(cfg, ("train", "val"), printed=printed)
    data["batch_size"], data["fs"] = mc["batch_size"], mc["input_fs"]
    data["y_train_aux"], aux_names = subclass_targets(cfg, data["ids_train"])
    for name in a.exp:
        for seed in a.seed or [mc["seed"]]:
            over, sched = EXPERIMENTS[name]
            tag = name if seed == mc["seed"] else f"{name}_s{seed}"
            out = art / "models" / "v2" / tag
            if (out / "summary.json").exists():  # written last, so its presence means the run completed
                print(f"{tag}: already done, skipped", flush=True)
                continue
            t = time.time()
            res = train_model("cnn", {**base, **over}, data, sched.get("max_epochs", mc["max_epochs"]),
                              sched.get("patience", mc["patience"]), seed, checkpoint=out / "best.pt")
            p = expit(predict_logits(res["model"], data["x_val"]))
            np.savez(out / "preds_val.npz", ecg_id=data["ids_val"], y=data["y_val"], p=p)
            if printed:
                np.savez(out / "preds_val_printed.npz", ecg_id=data["ids_val"], y=data["y_val"],
                         p=expit(predict_logits(res["model"], data["x_val_printed"])))
            (out / "summary.json").write_text(json.dumps({"experiment": name, "seed": seed, "params": {**base, **over},
                                                          "best_epoch": res["best_epoch"], "val_macro_auc": res["best_score"],
                                                          "aux_targets": aux_names if over.get("aux_weight") else [],
                                                          "device": str(DEVICE), "torch": torch.__version__,
                                                          "seconds": time.time() - t}, indent=2))
            if printed:
                print(f"{tag}: printed-page val macro AUC {res['history'][res['best_epoch'] - 1]['val_macro_auc_printed']:.4f}", flush=True)
            print(f"{tag}: best epoch {res['best_epoch']}, val macro AUC {macro_auc(data['y_val'], p):.4f}, "
                  f"HYP AUC {macro_auc(data['y_val'][:, [4]], p[:, [4]]):.4f}, {time.time() - t:.0f}s", flush=True)
