"""Compare iteration-2 CNN runs with the Milestone 5 CNN on the validation split (paired bootstrap).

Usage: python scripts/compare_v2.py   ->  prints the table and writes artifacts/models/v2/comparison.csv
Runs of one experiment with several seeds (name, name_s1, ...) also get a row for their averaged probabilities.
Validation only: the test split is never read.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluation.metrics import paired_bootstrap
from src.utils.config import load_config

if __name__ == "__main__":
    art = load_config()["paths"]["artifacts_dir"] / "models"
    base = np.load(art / "cnn" / "preds_val.npz")
    runs = {d.name: np.load(d / "preds_val.npz") for d in sorted((art / "v2").glob("*")) if (d / "summary.json").exists()}
    for name in {k.split("_s")[0] for k in runs}:  # seed ensembles
        members = [k for k in runs if k == name or k.startswith(name + "_s")]
        if len(members) > 1:
            runs[f"{name} (mean of {len(members)} seeds)"] = {"ecg_id": runs[name]["ecg_id"],
                                                              "p": np.mean([runs[k]["p"] for k in members], 0)}
    y, rows = base["y"], []
    for name, r in runs.items():
        assert (r["ecg_id"] == base["ecg_id"]).all(), f"{name}: validation records differ from the baseline"
        b = paired_bootstrap(y, base["p"], r["p"], n=500)
        rows.append({"run": name, "val_macro_auc": roc_auc_score(y, r["p"], average="macro"),
                     "val_hyp_auc": roc_auc_score(y[:, 4], r["p"][:, 4]),
                     **{f"d_{c}": b.loc[c, "auc_diff"] for c in b.index},
                     "d_macro_ci": f"[{b.loc['macro', 'ci_low']:+.4f}, {b.loc['macro', 'ci_high']:+.4f}]",
                     "d_HYP_ci": f"[{b.loc['HYP', 'ci_low']:+.4f}, {b.loc['HYP', 'ci_high']:+.4f}]",
                     "p_better_macro": b.loc["macro", "p_better"], "p_better_HYP": b.loc["HYP", "p_better"]})
    tab = pd.DataFrame(rows).sort_values("val_macro_auc", ascending=False)
    print(f"Baseline M5 CNN: val macro AUC {roc_auc_score(y, base['p'], average='macro'):.4f}, "
          f"HYP {roc_auc_score(y[:, 4], base['p'][:, 4]):.4f}")
    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(tab.to_string(index=False))
    if len(tab):
        tab.to_csv(art / "v2" / "comparison.csv", index=False)
