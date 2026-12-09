"""Minimal data bundle for training on Colab: python scripts/make_colab_bundle.py -> data/colab_bundle/cardiolens_colab_bundle.zip

Paths inside the zip mirror the project, so unzipping it at the repository root needs no config change. Contents:
* the 100 Hz signal cache and its index, TRAIN and VAL rows only (rows renumbered): the test fold is not in the bundle,
  so a Colab run cannot touch it
* splits.csv / excluded_records.csv, PTB-XL train/val rows only (read by load_model_splits)
* ptbxl_database.csv reduced to ecg_id + scp_codes for train/val records (subclass targets; no age, sex, site, dates)
* scp_statements.csv (the public SCP code dictionary)
* the Milestone 5 CNN summary.json (base hyperparameters) and its validation predictions (comparison baseline)
lead_stats.json is already in git and is not repeated.
"""
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.utils.config import load_config

if __name__ == "__main__":
    cfg = load_config()
    data, meta, art = cfg["paths"]["data_dir"], cfg["paths"]["metadata_dir"], cfg["paths"]["artifacts_dir"]
    ptb_root = cfg["datasets"]["ptbxl"]["root"]
    fs = cfg["model"]["input_fs"]
    out = data / "colab_bundle"
    out.mkdir(parents=True, exist_ok=True)
    rel = lambda p: p.relative_to(ROOT).as_posix()

    idx = pd.read_csv(data / "processed" / f"ptbxl_{fs}hz_index.csv")
    keep = idx[(idx.row >= 0) & idx.split.isin(["train", "val"])].copy()
    assert not keep.split.eq("test").any()
    sig = np.load(data / "processed" / f"ptbxl_{fs}hz.npy", mmap_mode="r")
    sub = np.ascontiguousarray(sig[np.sort(keep.row.values)])
    keep = keep.sort_values("row")
    keep["row"] = np.arange(len(keep))
    ids = set(keep.ecg_id)

    splits = pd.read_csv(meta / "splits.csv")
    splits = splits[(splits.dataset == "ptbxl") & splits.split.isin(["train", "val"])]
    excl = pd.read_csv(meta / "excluded_records.csv")
    excl = excl[excl.dataset == "ptbxl"]
    db = pd.read_csv(ptb_root / "ptbxl_database.csv", usecols=["ecg_id", "scp_codes"])
    db = db[db.ecg_id.isin(ids)]

    zpath = out / "cardiolens_colab_bundle.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        with z.open(rel(data / "processed" / f"ptbxl_{fs}hz.npy"), "w", force_zip64=True) as f:
            np.save(f, sub)
        z.writestr(rel(data / "processed" / f"ptbxl_{fs}hz_index.csv"), keep.to_csv(index=False))
        z.writestr(rel(meta / "splits.csv"), splits.to_csv(index=False))
        z.writestr(rel(meta / "excluded_records.csv"), excl.to_csv(index=False))
        z.writestr(rel(ptb_root / "ptbxl_database.csv"), db.to_csv(index=False))
        z.write(ptb_root / "scp_statements.csv", rel(ptb_root / "scp_statements.csv"))
        for f in ("summary.json", "preds_val.npz"):
            z.write(art / "models" / "cnn" / f, rel(art / "models" / "cnn" / f))
        z.writestr("BUNDLE_MANIFEST.json", json.dumps({
            "records": {s: int((keep.split == s).sum()) for s in ("train", "val")}, "test_records": 0,
            "signal_shape": list(sub.shape), "files": sorted(z.namelist())}, indent=2))
    print(zpath, f"{zpath.stat().st_size / 2**20:.0f} MB", {s: int((keep.split == s).sum()) for s in ("train", "val")})
