"""Milestone 9 evaluation runs (the deployed model, through the same code the backend uses).

Usage: python scripts/run_validation.py [--part expB --part external_images --part robustness --part chapman] [--rebuild] [--bundle uncertainty_v3]
Each part writes artifacts/validation/<bundle>/<part>.csv (one row per image or record: pipeline status, gate result,
uncertainty, OOD distance, calibrated probabilities, labels). Existing files are kept unless --rebuild.

* expB             every D0 image (12 capture variants) of the PTB-XL test-fold records (Experiment B; Experiment A
                   is the same records' original signals, from the notebook's test predictions)
* external_images  D1 (Emory, never used): all 100 test-split records + 200 random others, variants 01/04/06
* robustness       D0 test-fold machine renders (variant 02), 60 records, 7 degradations x 2 severities + clean
* chapman          Chapman-Shaoxing signals (external hospital, 500 Hz): 6,000 random labelled records
Nothing here trains or tunes anything; the test fold and external data are only scored.
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data.label_mapping import SUPERCLASSES
from src.utils.config import load_config

_M = None


def _init(bundle):
    global _M
    import torch
    torch.set_num_threads(1)
    from src.models.predict import CardioLensModel
    _M = CardioLensModel(load_config(), bundle)


def _row(a: dict | None) -> dict:
    out = {"accepted": bool(a and a["accepted"]), "reject_reasons": ";".join(a["reject_reasons"]) if a else "",
           "uncertainty": a["uncertainty"] if a else np.nan, "abstain": bool(a and a["abstain"]),
           "ood_distance": a["ood_distance"] if a else np.nan}
    for c in SUPERCLASSES:
        out[f"p_{c}"] = a["probabilities"][c] if a and a["accepted"] else np.nan
    return out


def _image_job(job):
    import cv2
    from src.evaluation.image_corruptions import degrade
    from src.pipeline import analyze_image
    from src.preprocessing.image_cleaning import load_image
    meta, path, kind, sev = job
    try:
        src = path
        if kind not in (None, "clean"):
            src = degrade(load_image(path), kind, sev, np.random.default_rng(meta["seed"]))
        r = analyze_image(src, _M, explain=False)
        d = r["digitization"] or {}
        return {**meta, "status": r["status"], "dig_status": d.get("status"), "leads": d.get("leads_reconstructed", 0),
                **_row(r["assessment"])}
    except Exception as e:
        return {**meta, "status": "error", "dig_status": f"error:{type(e).__name__}", "leads": 0, **_row(None)}


def _signal_job(job):
    from src.data.wfdb_loader import load_record
    meta, path = job
    try:
        x, h = load_record(path)
        return {**meta, "status": "complete", **_row(_M.assess(x, h["fs"], h["lead_names"]))}
    except Exception as e:
        return {**meta, "status": f"error:{type(e).__name__}", **_row(None)}


def run(jobs, fn, out: Path, workers: int, bundle: str):
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(bundle,)) as ex:
        rows = list(ex.map(fn, jobs, chunksize=4))
    pd.DataFrame(rows).to_csv(out, index=False)
    print(out.name, len(rows), "rows", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", action="append", choices=["expB", "external_images", "robustness", "chapman"])
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--bundle", help="model bundle under artifacts/models (default: model.deployed)")
    a = ap.parse_args()
    cfg = load_config()
    bundle = a.bundle or cfg["model"]["deployed"]
    out_dir = cfg["paths"]["artifacts_dir"] / "validation" / bundle  # one folder per model, so bundles can be compared
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir, img_root = cfg["paths"]["metadata_dir"], cfg["datasets"]["ecg_image_db"]["root"]
    inv = pd.read_csv(meta_dir / "image_inventory.csv", dtype={"variant": str})
    tg = pd.read_csv(meta_dir / "targets_ecg_image_db.csv")
    sp = pd.read_csv(meta_dir / "splits.csv")
    sp = sp[sp.dataset == "ecg_image_db"][["record_id", "split"]]
    imgs = inv.merge(tg[["record_id", "ptbxl_ecg_id", "label_status", *SUPERCLASSES]], on="record_id").merge(sp, on="record_id")
    rng = np.random.default_rng(cfg["uncertainty"]["seed"])
    lab = lambda r: {c: int(getattr(r, c)) for c in SUPERCLASSES}

    for part in a.part or ["expB", "external_images", "robustness", "chapman"]:
        out = out_dir / f"{part}.csv"
        if out.exists() and not a.rebuild:
            print(out.name, "exists, kept", flush=True)
            continue
        if part == "expB":
            s = imgs[(imgs.subset == "D0") & (imgs.split == "test") & (imgs.label_status == "labelled")]
            jobs = [({"record_id": r.record_id, "ptbxl_ecg_id": int(r.ptbxl_ecg_id), "variant": r.variant, **lab(r)},
                     img_root / r.rel_path, None, 0) for r in s.itertuples()]
            run(jobs, _image_job, out, a.workers, bundle)
        elif part == "external_images":
            d1 = imgs[(imgs.subset == "D1") & (imgs.label_status == "labelled")]
            recs = sorted(set(d1[d1.split == "test"].record_id))
            others = sorted(set(d1.record_id) - set(recs))
            recs += list(rng.choice(others, 200, replace=False))
            s = d1[d1.record_id.isin(recs) & d1.variant.isin(["01", "04", "06"])]
            jobs = [({"record_id": r.record_id, "variant": r.variant, "split": r.split, **lab(r)}, img_root / r.rel_path, None, 0)
                    for r in s.itertuples()]
            run(jobs, _image_job, out, a.workers, bundle)
        elif part == "robustness":
            from src.evaluation.image_corruptions import KINDS
            s = imgs[(imgs.subset == "D0") & (imgs.split == "test") & (imgs.label_status == "labelled") & (imgs.variant == "02")]
            s = s.sample(60, random_state=cfg["uncertainty"]["seed"])
            jobs = []
            for i, r in enumerate(s.itertuples()):
                base = {"record_id": r.record_id, "ptbxl_ecg_id": int(r.ptbxl_ecg_id), **lab(r)}
                jobs.append(({**base, "kind": "clean", "severity": 0, "seed": i}, img_root / r.rel_path, "clean", 0))
                jobs += [({**base, "kind": k, "severity": v, "seed": 1000 * i + 10 * j + v}, img_root / r.rel_path, k, v)
                         for j, k in enumerate(KINDS) for v in (1, 2)]
            run(jobs, _image_job, out, a.workers, bundle)
        elif part == "chapman":
            t = pd.read_csv(meta_dir / "targets_chapman_shaoxing.csv")
            t = t[t.label_status == "labelled"].sample(6000, random_state=cfg["uncertainty"]["seed"])
            root = cfg["datasets"]["chapman_shaoxing"]["root"]
            jobs = [({"record_id": r.record_id, "dx_codes": r.dx_codes, **lab(r)}, root / r.rel_path) for r in t.itertuples()]
            run(jobs, _signal_job, out, a.workers, bundle)
