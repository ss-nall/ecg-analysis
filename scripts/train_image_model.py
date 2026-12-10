"""Experiment C: train the direct image classifier on ECG-Image-Database D0 pages (PTB-XL records, PTB-XL labels).

Usage: python scripts/train_image_model.py
Train / validation / test follow the PTB-XL patient split of each page's source record, so every page of a record is
on one side (no leakage between capture variants of the same ECG). Early stopping on validation macro ROC-AUC; the
test pages are only scored, once, after training. Binarised scans (05, 13) are kept: the image model has no grid
requirement. Writes artifacts/models/image_cnn/{best.pt, preds_val.npz, preds_test.npz, summary.json}; caches pages in
data/processed/image_cache_<H>x<W>.npz. MLflow experiment cardiolens-m9.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
import torch
from scipy.special import expit

from src.data.label_mapping import SUPERCLASSES
from src.models.image_cnn import SIZE, image_input
from src.models.train import macro_auc, predict_logits, train_model
from src.utils.config import load_config


def _load(path):
    from src.preprocessing.image_cleaning import load_image
    try:
        return image_input(load_image(path))
    except Exception:
        return None


if __name__ == "__main__":
    cfg = load_config()
    art, meta, seed = cfg["paths"]["artifacts_dir"], cfg["paths"]["metadata_dir"], cfg["model"]["seed"]
    cache = cfg["paths"]["data_dir"] / "processed" / f"image_cache_{SIZE[0]}x{SIZE[1]}.npz"
    if not cache.exists():
        inv = pd.read_csv(meta / "image_inventory.csv", dtype={"variant": str})
        tg = pd.read_csv(meta / "targets_ecg_image_db.csv")
        sp = pd.read_csv(meta / "splits.csv")
        sp = sp[sp.dataset == "ecg_image_db"][["record_id", "split"]]
        df = inv[inv.subset == "D0"].merge(tg[tg.label_status == "labelled"][["record_id", *SUPERCLASSES]], on="record_id").merge(sp, on="record_id")
        root = cfg["datasets"]["ecg_image_db"]["root"]
        t = time.time()
        with ProcessPoolExecutor(4) as ex:
            xs = list(ex.map(_load, [root / p for p in df.rel_path], chunksize=16))
        ok = np.array([x is not None for x in xs])
        print(f"pages loaded: {ok.sum()} of {len(xs)} ({(~ok).sum()} unreadable, logged below) in {time.time() - t:.0f}s", flush=True)
        for p in df.rel_path[~ok]:
            print("unreadable:", p)
        df = df[ok].reset_index(drop=True)
        np.savez(cache, x=np.stack([x for x in xs if x is not None]), record_id=df.record_id.values,
                 variant=df.variant.values, split=df.split.values, y=df[SUPERCLASSES].values.astype(np.float32))
    z = np.load(cache, allow_pickle=True)
    data = {"batch_size": 32, "eval_batch": 32, "progress": True}  # 2D activations: a 256-page batch needs > 7 GB
    x_all = z["x"]  # npz re-reads the array on every access
    for sp_ in ("train", "val", "test"):
        m = z["split"] == sp_
        data[f"x_{sp_}"], data[f"y_{sp_}"] = torch.from_numpy(x_all[m]), z["y"][m]
        data[f"meta_{sp_}"] = (z["record_id"][m], z["variant"][m])
    del x_all
    print({s: len(data[f"y_{s}"]) for s in ("train", "val", "test")}, flush=True)

    out = art / "models" / "image_cnn"
    mlflow.set_tracking_uri("sqlite:///" + (art / "mlflow" / "mlflow.db").as_posix())
    mlflow.set_experiment("cardiolens-m9")
    params = {"lr": 1e-3, "weight_decay": 1e-4, "width": 32, "dropout": 0.3}
    t = time.time()
    res = train_model("image_cnn", params, {k: data[k] for k in ("x_train", "y_train", "x_val", "y_val", "batch_size", "eval_batch", "progress")},
                      max_epochs=25, patience=5, seed=seed, checkpoint=out / "best.pt")
    for sp_ in ("val", "test"):
        p = expit(predict_logits(res["model"], data[f"x_{sp_}"], batch=32))
        rid, var = data[f"meta_{sp_}"]
        np.savez(out / f"preds_{sp_}.npz", record_id=rid, variant=var, y=data[f"y_{sp_}"], p=p)
    (out / "summary.json").write_text(json.dumps({"params": params, "input_size": SIZE, "best_epoch": res["best_epoch"],
                                                  "val_macro_auc": res["best_score"], "seconds": time.time() - t,
                                                  "n": {s: int(len(data[f"y_{s}"])) for s in ("train", "val", "test")}}, indent=2))
    print(f"image CNN: best epoch {res['best_epoch']}, val macro AUC {res['best_score']:.4f}, {time.time() - t:.0f}s", flush=True)
