"""Label harmonisation to the five PTB-XL diagnostic superclasses.

Source labels are always preserved; this module only *adds* superclass targets.
Every Chapman-Shaoxing mapping carries a confidence and a rationale and is
PENDING CLINICIAN REVIEW. Unmapped codes are never treated as negatives of a
class: records with no mapped superclass get ``label_status = "no_superclass"``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# --- PTB-XL -------------------------------------------------------------------

def ptbxl_superclasses(scp_codes: dict, scp_statements: pd.DataFrame) -> list[str]:
    """Superclasses of one PTB-XL record.

    Follows the official PhysioNet example: every SCP code with ``diagnostic == 1``
    maps to its ``diagnostic_class``, regardless of the likelihood value.
    """
    diag = scp_statements[scp_statements.diagnostic == 1].diagnostic_class
    return sorted({diag[c] for c in scp_codes if c in diag.index})


def ptbxl_subclasses(scp_codes: dict, scp_statements: pd.DataFrame) -> list[str]:
    """Diagnostic subclasses (23, e.g. LVH, LAO/LAE, IMI, CLBBB) of one PTB-XL record, by the same rule as
    ``ptbxl_superclasses``. Used only as auxiliary training targets."""
    diag = scp_statements[scp_statements.diagnostic == 1].diagnostic_subclass
    return sorted({diag[c] for c in scp_codes if c in diag.index})


# --- Chapman-Shaoxing (SNOMED-CT) -----------------------------------------------
# (superclass, confidence, PTB-XL equivalent, rationale)
CHAPMAN_SNOMED_MAP: dict[int, tuple[str, str, str, str]] = {
    164865005: ("MI", "direct", "IMI/AMI/LMI/PMI", "Myocardial infarction (all wall variants share this code)."),
    428750005: ("STTC", "direct", "NST_/STTC", "ST-T change."),
    164934002: ("STTC", "approximate", "NDT", "T-wave change ~ non-diagnostic T abnormalities."),
    429622005: ("STTC", "approximate", "NST_", "ST depression ~ non-specific ST change; PTB-XL STD_ is a form statement."),
    111975006: ("STTC", "direct", "LNGQT", "Prolonged QT is in the STTC class in PTB-XL."),
    270492004: ("CD", "direct", "1AVB", "First-degree AV block."),
    195042002: ("CD", "direct", "2AVB", "Second-degree AV block."),
    54016002: ("CD", "direct", "2AVB", "Second-degree AV block, Mobitz I."),
    28189009: ("CD", "direct", "2AVB", "Second-degree AV block, Mobitz II."),
    27885002: ("CD", "direct", "3AVB", "Third-degree AV block."),
    233917008: ("CD", "approximate", "_AVB", "AV block, degree unspecified."),
    164909002: ("CD", "approximate", "CLBBB/LAFB/LPFB", "Code shared by LBBB and left fascicular blocks; all are CD."),
    59118001: ("CD", "approximate", "CRBBB/IRBBB", "RBBB; complete vs incomplete not distinguished."),
    698252002: ("CD", "direct", "IVCD", "Intraventricular conduction disturbance."),
    74390002: ("CD", "direct", "WPW", "Wolff-Parkinson-White."),
    195060002: ("CD", "approximate", "WPW", "Ventricular pre-excitation."),
    164947007: ("CD", "approximate", "1AVB", "PR prolongation ~ first-degree AV block."),
    164873001: ("HYP", "direct", "LVH", "Left ventricular hypertrophy."),
    89792004: ("HYP", "direct", "RVH", "Right ventricular hypertrophy."),
    446358003: ("HYP", "approximate", "RAO/RAE", "Right atrial hypertrophy ~ right atrial enlargement."),
}
# Deliberately NOT mapped (uncertain without clinician review): ST elevation (164930006, may be
# injury/MI or early repolarisation), ST tilt up (164931005), T-wave inversion (59931005),
# early repolarisation (428417006), abnormal Q wave (164917005), U wave, axis shifts,
# low voltage, and every rhythm / ectopy code (rhythm is outside the 5 superclasses).
SINUS_RHYTHM = 426783006


def chapman_superclasses(dx_codes: list[int]) -> list[str]:
    """Superclasses for one Chapman-Shaoxing record.

    NORM is *derived*: Chapman has no "normal ECG" statement, so NORM is assigned
    only when the sole annotation is sinus rhythm. This rule needs clinician review.
    """
    if set(dx_codes) == {SINUS_RHYTHM}:
        return ["NORM"]
    return sorted({CHAPMAN_SNOMED_MAP[c][0] for c in dx_codes if c in CHAPMAN_SNOMED_MAP})


def chapman_mapping_report(conditions: pd.DataFrame, dx_lists: pd.Series) -> pd.DataFrame:
    """One row per SNOMED code seen in the data or listed in the condition table."""
    counts = pd.Series([c for l in dx_lists for c in l]).value_counts()
    names = conditions.groupby("snomed").agg(acronym=("acronym", "/".join), full_name=("full_name", "/".join))
    codes = sorted(set(counts.index) | set(names.index))
    rows = []
    for c in codes:
        sc, conf, eq, why = CHAPMAN_SNOMED_MAP.get(c, ("", "unmapped", "", ""))
        if c == SINUS_RHYTHM:
            sc, conf, why = "NORM (derived)", "derived", "Only when SR is the sole annotation."
        rows.append({"snomed": c, "acronym": names.acronym.get(c, "(not in condition table)"),
                     "full_name": names.full_name.get(c, ""), "n_records": int(counts.get(c, 0)),
                     "superclass": sc, "confidence": conf, "ptbxl_equivalent": eq, "rationale": why,
                     "clinician_review": "pending"})
    return pd.DataFrame(rows).sort_values("n_records", ascending=False)


# --- ECG-Image-Database D1 (Emory, GE 12SL machine labels) ------------------------
IMAGE_DB_LABEL_MAP = {"NORM": "NORM", "Old MI": "MI", "Acute MI": "MI", "STTC": "STTC", "CD": "CD", "HYP": "HYP"}


def image_db_superclasses(labels: list[str]) -> list[str]:
    """Rhythm/ectopy labels (BRADY, TACHY, AFIB/AFL, PVC, PAC) are preserved in source labels only."""
    return sorted({IMAGE_DB_LABEL_MAP[l] for l in labels if l in IMAGE_DB_LABEL_MAP})


# --- shared -------------------------------------------------------------------

def to_multihot(label_lists, classes: list[str] = SUPERCLASSES) -> np.ndarray:
    """``[n, len(classes)]`` uint8 matrix; unknown labels are ignored."""
    idx = {c: i for i, c in enumerate(classes)}
    y = np.zeros((len(label_lists), len(classes)), dtype=np.uint8)
    for r, labels in enumerate(label_lists):
        for l in labels:
            if l in idx:
                y[r, idx[l]] = 1
    return y


def add_targets(df: pd.DataFrame, label_col: str = "superclasses") -> pd.DataFrame:
    """Append one 0/1 column per superclass plus ``label_status``."""
    y = to_multihot(df[label_col].tolist())
    out = df.copy()
    for i, c in enumerate(SUPERCLASSES):
        out[c] = y[:, i]
    out["label_status"] = np.where(y.any(1), "labelled", "no_superclass")
    return out


def label_distribution(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Count and prevalence of each superclass per dataset (labelled records only in the %)."""
    rows = []
    for name, df in tables.items():
        lab = df[df.label_status == "labelled"]
        for c in SUPERCLASSES:
            n = int(df[c].sum())
            rows.append({"dataset": name, "superclass": c, "n_records": n, "n_total": len(df),
                         "n_labelled": len(lab), "pct_of_labelled": round(100 * n / max(len(lab), 1), 2)})
    return pd.DataFrame(rows)
