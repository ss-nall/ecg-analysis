"""Per-dataset metadata tables (one row per ECG) with source labels preserved."""
from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd


def load_ptbxl_metadata(root: Path) -> pd.DataFrame:
    """``ptbxl_database.csv`` indexed by ecg_id, with ``scp_codes`` parsed to dicts."""
    df = pd.read_csv(Path(root) / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df.scp_codes.map(ast.literal_eval)
    df["dataset"] = "ptbxl"
    return df


def load_scp_statements(root: Path) -> pd.DataFrame:
    return pd.read_csv(Path(root) / "scp_statements.csv", index_col=0)


def load_chapman_conditions(root: Path) -> pd.DataFrame:
    """SNOMED-CT code table shipped with Chapman-Shaoxing (some codes appear twice)."""
    df = pd.read_csv(Path(root) / "ConditionNames_SNOMED-CT.csv", encoding="utf-8-sig")
    return df.rename(columns={"Acronym Name": "acronym", "Full Name": "full_name", "Snomed_CT": "snomed"})


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.replace({"Unknown": None, "NaN": None, "": None}), errors="coerce")


def chapman_metadata(signals: pd.DataFrame) -> pd.DataFrame:
    """Chapman-Shaoxing records from the signal inventory; Dx kept as SNOMED code lists."""
    df = signals[signals.dataset == "chapman_shaoxing"].copy()
    df["age"] = _to_num(df.get("hdr_age"))
    df["sex"] = df.get("hdr_sex")
    df["dx_codes"] = df.get("hdr_dx").fillna("").map(
        lambda s: [int(c) for c in str(s).split(",") if c.strip().isdigit()])
    return df.set_index("record_id")


def image_db_metadata(signals: pd.DataFrame) -> pd.DataFrame:
    """ECG-Image-Database records (D0/D1/D2) from the signal inventory.

    ``source_labels`` holds the header ``Labels`` field as a list (D1 only; D0 and
    D2 headers carry no labels; an empty field and an absent field both give []). ``ptbxl_ecg_id`` is the numeric part of D0 ids,
    a *candidate* link that the notebook verifies against signal fingerprints.
    """
    df = signals[signals.dataset == "ecg_image_db"].copy()
    df["subset"] = df.record_id.str[:2]
    df["age"] = _to_num(df.get("hdr_age")) if "hdr_age" in df else pd.NA
    df["sex"] = df.get("hdr_sex")
    labels = df.get("hdr_labels")
    df["source_labels"] = (labels if labels is not None else pd.Series(index=df.index, dtype=object)).map(
        lambda s: [x.strip() for x in str(s).split(",") if x.strip()] if isinstance(s, str) else [])
    df["ptbxl_ecg_id"] = df.record_id.str.split("_").str[1].astype(int).where(df.subset == "D0")
    return df.set_index("record_id")
