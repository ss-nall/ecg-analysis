"""Fit and save the Milestone 6 uncertainty layer for the final model (train / validation only).

Usage: python scripts/fit_uncertainty.py [--hybrid hybrid_v2 --out uncertainty_v2]   (iteration 3: hybrid_v3 / uncertainty_v3)
Needs the Milestone 5 checkpoints and the improvement round (scripts/train_models.py, scripts/train_hybrid.py), or for
iteration 2 scripts/train_fusion_v2.py (its summary.json names the checkpoints and the OOD network).
Writes artifacts/models/<out>/uncertainty.joblib (calibrators, recalibrated thresholds, OOD detector and
threshold, uncertainty reference distributions, selected score and abstention threshold) and summary.json.
The test split is not loaded.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from src.clinical.uncertainty import (MahalanobisOOD, abstention_threshold, apply_calibrators, choose_calibration,
                                      fit_calibrators, risk_coverage, uncertainty_scores)
from src.data.signal_cache import build_ptbxl_cache
from src.evaluation.metrics import optimise_thresholds
from src.models.hybrid import embeddings
from src.models.predict import load_model
from src.models.train import to_input
from src.preprocessing.normalization import load_stats
from src.utils.config import load_config

ARCHS = ("cnn", "resnet", "transformer")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--hybrid", default="hybrid")
    ap.add_argument("--out", default="uncertainty")
    a = ap.parse_args()
    cfg = load_config()
    art, uc = cfg["paths"]["artifacts_dir"], cfg["uncertainty"]
    m = cfg["paths"]["metadata_dir"]
    sig, idx = build_ptbxl_cache(cfg, pd.read_csv(m / "splits.csv"), pd.read_csv(m / "excluded_records.csv"))
    stats = load_stats(art / "preprocessing" / "lead_stats.json")
    hyb_dir = art / "models" / a.hybrid
    summary = json.loads((hyb_dir / "summary.json").read_text())
    hv = np.load(hyb_dir / "preds_val.npz")
    y_val, p_val = hv["y"], hv[summary["selected"]]
    ck = summary.get("checkpoints", {arch: [f"{arch}/best.pt"] for arch in ARCHS})
    members_val = [hv[arch] if arch in hv.files else np.load(art / "models" / arch / "preds_val.npz")["p"]
                   for arch in ck] + [hv["features"]]

    method, cv = choose_calibration(y_val, p_val, seed=uc["seed"])
    cals = fit_calibrators(y_val, p_val, method)
    pc_val = apply_calibrators(cals, p_val)
    th = optimise_thresholds(y_val, pc_val)

    u_val = uncertainty_scores(pc_val, th, members_val)
    err = ((pc_val >= th) != (y_val == 1)).mean(1)
    aurc = {k: float(risk_coverage(err, v).risk.mean()) for k, v in u_val.items()}
    u_sel = min(aurc, key=aurc.get)
    u_thr = abstention_threshold(u_val[u_sel], uc["target_coverage"])

    cnn, _ = load_model(art / "models" / summary.get("ood_model", "cnn/best.pt"))  # OOD on this network's embedding
    tr = idx[(idx.row >= 0) & (idx.split == "train")].row.values
    sub = np.sort(np.random.default_rng(uc["seed"]).choice(tr, 5000, replace=False))  # memory: 5,000 training records
    va = idx[(idx.row >= 0) & (idx.split == "val")]
    assert (va.ecg_id.values == hv["ecg_id"][:len(va)]).all()
    views = [lambda s: s]
    if summary.get("printed_layout"):  # fitted on both views: a printed page is not out of distribution as such
        from src.digitization.lead_detection import printed_copies
        views.append(lambda s: printed_copies(s, cfg["model"]["input_fs"], tuple(cfg["preprocessing"]["bandpass_hz"]),
                                              summary["printed_layout"]))
    emb = lambda rows: np.vstack([embeddings(cnn, to_input(v(np.asarray(sig[rows])), stats)) for v in views])
    ood = MahalanobisOOD().fit(emb(sub))
    ood_thr = ood.set_threshold(emb(va.row.values), uc["ood_quantile"])

    out = art / "models" / a.out
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump({"calibration_method": method, "calibration_cv": cv, "calibrators": cals, "thresholds": th,
                 "uncertainty_ref": {k: np.sort(u_val[k]) for k in ("decision", "disagreement")},
                 "uncertainty_score": u_sel, "uncertainty_aurc_val": aurc, "abstain_above": u_thr,
                 "ood": ood, "ood_threshold": ood_thr, "min_qrs_amplitude_mv": uc["min_qrs_amplitude_mv"],
                 "members": [*ck, "features"], "model": summary["selected"], "checkpoints": ck,
                 "ood_model": summary.get("ood_model", "cnn/best.pt"), "hybrid_dir": a.hybrid}, out / "uncertainty.joblib")
    (out / "summary.json").write_text(json.dumps({"calibration_method": method, "thresholds": th.round(4).tolist(),
                                                  "uncertainty_score": u_sel, "uncertainty_aurc_val": aurc,
                                                  "abstain_above": u_thr, "ood_threshold": ood_thr}, indent=2))
    print(f"calibration {method}; uncertainty score {u_sel} (abstain above {u_thr:.3f}); OOD threshold {ood_thr:.1f}")
