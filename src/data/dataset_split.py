"""Leakage-safe train / validation / test assignment for every record.

Every dataset gets a 10-fold ``strat_fold`` like PTB-XL; folds map to splits via config
(default 1-8 train, 9 val, 10 test). Records that must never be separated share a ``group_id``:
  * PTB-XL: official ``strat_fold`` (already patient-level).
  * ECG-Image-Database D0: copies of PTB-XL records -> inherit that record's fold and patient.
  * Chapman-Shaoxing: no patient ids exist; identical-signal duplicates are grouped. This is the
    strongest guarantee the data allows (documented limitation, not a patient-level split).
  * D1 / D2: no patient ids; each record (with all its images) is one group.
Images inherit their record's split, so the several images of one ECG never straddle splits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.data.label_mapping import SUPERCLASSES


def fold_to_split(folds: pd.Series, val_fold: int = 9, test_fold: int = 10) -> pd.Series:
    return pd.Series(np.select([folds == test_fold, folds == val_fold], ["test", "val"], "train"), index=folds.index)


def label_key(df: pd.DataFrame) -> pd.Series:
    """Label combination used as stratum, e.g. 'CD+MI'; unlabelled records use their label_status."""
    pos = df[SUPERCLASSES].astype(bool)
    key = pos.dot(pd.Index(SUPERCLASSES) + "+").str.rstrip("+")
    return key.where(key != "", df.label_status)


def grouped_stratified_folds(groups: pd.Series, strata: pd.Series, n_folds: int, seed: int) -> np.ndarray:
    """Folds 1..n_folds; members of a group share a fold; label mix balanced across folds."""
    strata = strata.where(strata.map(strata.value_counts()) >= n_folds, "rare")
    if (strata == "rare").sum() < n_folds:  # too few rare records to spread: put them in the largest stratum
        strata = strata.replace("rare", strata.value_counts().index[0])
    folds = np.zeros(len(groups), dtype=int)
    cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for k, (_, idx) in enumerate(cv.split(np.zeros(len(groups)), strata, groups)):
        folds[idx] = k + 1
    return folds


def build_splits(ptb: pd.DataFrame, chap: pd.DataFrame, idb: pd.DataFrame, dups: pd.DataFrame,
                 n_folds: int = 10, val_fold: int = 9, test_fold: int = 10, seed: int = 42) -> pd.DataFrame:
    """One row per record: dataset, rel_path, record_id, group_id, strat_fold, split, split_basis.

    Inputs are the ``targets_*.csv`` tables of Milestone 1 and the duplicate report.
    """
    p = pd.DataFrame({"dataset": "ptbxl", "rel_path": ptb.filename_hr, "record_id": ptb.ecg_id.astype(str),
                      "group_id": "ptbxl_patient_" + ptb.patient_id.astype(int).astype(str),
                      "strat_fold": ptb.strat_fold.astype(int), "split_basis": "official strat_fold (patient-level)"})

    dup_group = dups[dups.datasets_in_group == "chapman_shaoxing"].set_index("record_id").fingerprint
    c = pd.DataFrame({"dataset": "chapman_shaoxing", "rel_path": chap.rel_path, "record_id": chap.record_id,
                      "group_id": "chap_" + chap.record_id.map(dup_group).fillna(chap.record_id)})
    c["strat_fold"] = grouped_stratified_folds(c.group_id, label_key(chap), n_folds, seed)
    c["split_basis"] = np.where(chap.record_id.isin(dup_group.index), "stratified, duplicate group kept together",
                                "stratified by record (no patient ids)")

    ptb_by_id = ptb.set_index("ecg_id")
    d0 = idb[idb.subset == "D0"]
    d0_ids = d0.ptbxl_ecg_id.astype(int)
    if not d0_ids.isin(ptb_by_id.index).all():
        raise ValueError("D0 record without a PTB-XL source record: its split cannot be inherited")
    d0 = pd.DataFrame({"dataset": "ecg_image_db", "rel_path": d0.rel_path, "record_id": d0.record_id,
                       "group_id": "ptbxl_patient_" + ptb_by_id.patient_id.loc[d0_ids].astype(int).astype(str).values,
                       "strat_fold": ptb_by_id.strat_fold.loc[d0_ids].astype(int).values,
                       "split_basis": "inherited from PTB-XL source record"})

    rest = idb[idb.subset != "D0"]
    r = pd.DataFrame({"dataset": "ecg_image_db", "rel_path": rest.rel_path, "record_id": rest.record_id,
                      "group_id": "idb_" + rest.record_id})
    r["strat_fold"] = grouped_stratified_folds(r.group_id, rest.subset + ":" + label_key(rest).values, n_folds, seed)
    r["split_basis"] = "stratified by record (no patient ids)"

    out = pd.concat([p, c, d0, r], ignore_index=True)
    out["split"] = fold_to_split(out.strat_fold, val_fold, test_fold)
    return out


def leakage_report(splits: pd.DataFrame) -> pd.DataFrame:
    """Groups found in more than one split. Must be empty."""
    n = splits.groupby("group_id").split.nunique()
    return splits[splits.group_id.isin(n[n > 1].index)].sort_values("group_id")
