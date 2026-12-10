"""Builds notebooks/CardioLens_Complete_ML_Pipeline.ipynb (Milestones 1-9).
Usage: python scripts/build_notebook.py [--execute]
Observation text lives in scripts/notebook_observations.json (written from executed outputs)."""
import json
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OBS_FILE = ROOT / "scripts" / "notebook_observations.json"
OBS = json.loads(OBS_FILE.read_text(encoding="utf-8")) if OBS_FILE.exists() else {}
cells = []


def md(s):
    cells.append(new_markdown_cell(s.strip()))


def code(s):
    cells.append(new_code_cell(s.strip()))


def viz(title, src, key):
    """Title -> chart -> Observation / Implication (mandatory EDA structure)."""
    md(f"**{title}**")
    code(src)
    o, i = OBS.get(key, ["_(pending: run notebook)_", "_(pending)_"])
    md(f"**Observation:** {o}\n\n**Implication for CardioLens:** {i}")


# ============================================================ Section 1
md("""
# CardioLens: Complete ML Pipeline

**AI-powered ECG image analysis, cardiac abnormality detection and clinical decision support (research prototype).**

> This notebook is the research interface of CardioLens. Every reusable step (loading, label mapping, quality metrics,
> and later preprocessing, reconstruction, models and evaluation) is **imported from `src/`**. The same modules are
> used by the backend, so the notebook and the application cannot drift apart. The notebook must run top-to-bottom
> in a fresh kernel.

**Status:** Milestones 1 (dataset exploration, label mapping), 2 (signal cleaning, quality control, leakage-safe
splits), 3 (ECG image processing: correction, layout, leads, waveform segmentation), 4 (image-to-signal
reconstruction), 5 (feature extraction and diagnostic models: training, optimisation, evaluation) and 6
(explainability and uncertainty) are complete, followed by an improvement iteration over Milestones 5–6 ("Iteration
2"), clinical interpretation and urgency rules (Milestone 7, sections 16–17), the FastAPI backend and React frontend
that run the same code (Milestone 8, section 18) and validation with research experiments A–E on external data
(Milestone 9, sections 19–20). The clinical content and urgency rules are **working assumptions pending cardiologist
review**; no clinician has reviewed any part of this project yet.

> ⚠️ CardioLens is a research system. Its outputs are *potential ECG findings*, not diagnoses, and a negative result
> never rules out heart disease.
""")
md("""
## 1. Project Introduction

### 1.1 What CardioLens does
CardioLens takes an ECG report as an image or PDF, rebuilds the numerical 12-lead signal from the picture, and flags
potential abnormalities. It explains them in plain language, reports how certain it is, and gives follow-up guidance
based on clinician-reviewed rules.

### 1.2 System architecture
```
ECG image / PDF
  → image quality check & preprocessing      (src/preprocessing/image_cleaning.py, quality_assessment.py)
  → layout + lead detection                  (src/digitization/layout_detection.py, lead_detection.py)
  → waveform segmentation & tracing          (src/digitization/segmentation.py, waveform_tracing.py)
  → calibration + signal reconstruction      (src/digitization/calibration.py, reconstruction.py)
  → signal preprocessing                     (src/preprocessing/signal_cleaning.py)
  → feature extraction                       (src/features/ecg_measurements.py)
  → multi-label deep learning (5 sigmoids)   (src/models/*)
  → explainability + uncertainty             (src/explainability/, src/clinical/uncertainty.py)
  → clinical interpretation + urgency rules  (src/clinical/interpretation.py, urgency_rules.py)
  → structured report                        (backend/ → frontend/)

Shared src/ modules → this notebook (research) → FastAPI backend (inference) → React frontend
```

### 1.3 Datasets
| Dataset | Local folder | Role | Content |
|---|---|---|---|
| **PTB-XL 1.0.3** | `data/ptb-xl-1.0.3/` | Primary diagnostic training | 12-lead, 10 s, 100 & 500 Hz, SCP-ECG statements, patient ids, 10 stratified folds |
| **Chapman-Shaoxing** (*"A large scale 12-lead ECG database for arrhythmia study"* 1.0.0) | `data/ecg-arrhythmia-1.0.0/` | External diagnostic evaluation | 12-lead, 10 s, 500 Hz, `.mat` + `.hea`, SNOMED-CT Dx codes |
| **ECG-Image-Database** (Reyna et al., Physiol Meas 2026) | `data/chapman/` ⚠️ | Image → signal reconstruction | D0: PTB-XL subset, D1: Emory, D2: Ahus (Norway). Images + paired WFDB signals |

⚠️ **The local folder `data/chapman/` is not Chapman-Shaoxing.** It holds the ECG-Image-Database (D0/D1/D2). The
config (`configs/default.toml`) maps each logical dataset name to the folder that actually holds it.

The Chapman-Shaoxing release on disk is the **45,152-record** PhysioNet `ecg-arrhythmia` 1.0.0. It is not the earlier
10,646-record version described in the project brief, so all counts below are computed from the data on disk.

### 1.4 Initial diagnostic outputs (multi-label: each is an independent yes/no)
| Code | Category |
|---|---|
| NORM | Normal ECG |
| MI | Myocardial infarction |
| STTC | ST/T changes |
| CD | Conduction disturbance |
| HYP | Hypertrophy |
""")

# ============================================================ Section 2
md("## 2. Dataset Loading and Inspection")
code("""
import sys, json, warnings
from pathlib import Path

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "configs" / "default.toml").exists())
sys.path.insert(0, str(ROOT))

import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, cv2
from IPython.display import display

from src.utils.config import load_config
from src.utils.plotting import apply_style, plot_ecg, DATASET_COLORS, CLASS_COLORS, SEQ_CMAP, PALETTE
from src.data.dataset_discovery import build_inventories, write_dataset_summary, missing_data_report
from src.data.dataset_loader import (load_ptbxl_metadata, load_scp_statements, load_chapman_conditions,
                                     chapman_metadata, image_db_metadata)
from src.data.label_mapping import (SUPERCLASSES, ptbxl_superclasses, chapman_superclasses, image_db_superclasses,
                                    chapman_mapping_report, add_targets, label_distribution)
from src.data.wfdb_loader import load_record
from src.preprocessing.quality_assessment import signal_quality_metrics, image_quality_metrics

cfg = load_config()
SEED = cfg["eda"]["seed"]; rng = np.random.default_rng(SEED)
DATA, META = cfg["paths"]["data_dir"], cfg["paths"]["metadata_dir"]
apply_style(); pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
REBUILD_INVENTORY = False   # True = rescan every file (slow on a synced folder); False = use cached CSVs

for name, spec in cfg["datasets"].items():
    print(f"{name:18s} data/{spec['root'].relative_to(DATA).as_posix():90s} exists={spec['root'].exists()}")
""")
md("""
### 2.1 File inventory
`build_inventories` walks every dataset folder, reads **every** WFDB header with `wfdb.read_header`, and lists every
image. The signal file name is read from each header rather than assumed (`.dat` or `.mat`). Unreadable headers are
kept with their error message instead of being dropped. Results are cached in `data/metadata/`.
""")
code("""
inv = build_inventories(cfg, rebuild=REBUILD_INVENTORY)
files, sig, imgs, dups = inv["files"], inv["signals"], inv["images"], inv["duplicates"]
# subset: PTB-XL resolution folder, Image-DB subset (D0/D1/D2), Chapman 'all'
sig["subset"] = np.select([sig.dataset == "ptbxl", sig.dataset == "ecg_image_db"],
                          [sig.rel_path.str.split("/").str[0], sig.record_id.str[:2]], "all")
print("File types per dataset:")
display(pd.crosstab(files.ext, files.dataset, margins=True))
""")
md("### 2.2 Directory structure and example records")
code("""
for ds, spec in cfg["datasets"].items():
    root = spec["root"]
    top = sorted(root.iterdir())
    print(f"\\n{ds}/   ({len(top)} entries at top level)")
    for p in top[:10]:
        print("   ", p.name + ("/" if p.is_dir() else ""))
    if len(top) > 10:
        print(f"    ... {len(top) - 10} more")
    for sub, g in sig[sig.dataset == ds].groupby("subset"):
        r = g.iloc[0]
        rec_dir = r.rel_path.rsplit("/", 1)[0]
        f = files[(files.dataset == ds) & (files.record_dir == rec_dir) & files.stem.str.startswith(r.record_id)]
        print(f"   example record [{sub}] {rec_dir}/: " + ", ".join(Path(x).name for x in f.rel_path))
""")
md("### 2.3 Raw WFDB headers (one per dataset / subset)")
code("""
examples = sig.groupby(["dataset", "subset"]).head(1)
for _, r in examples.iterrows():
    hea = cfg["datasets"][r.dataset]["root"] / (r.rel_path + ".hea")
    print(f"===== {r.dataset} [{r.subset}] {r.rel_path}.hea")
    print(hea.read_text().strip(), "\\n")
""")
md("""
Header facts to keep:
* Chapman-Shaoxing headers point to a **`.mat`** file (format `16+24`); the other datasets use `.dat` (format 16).
  WFDB reads both through `src.data.wfdb_loader.load_record`.
* Lead naming differs (`AVR` in PTB-XL / D0 vs `aVR` elsewhere). Loaders keep the source names and harmonise later.
* Header comments carry metadata: Chapman `#Dx` (SNOMED-CT), D1 `# Labels:` (GE 12SL machine statements).
""")
md("### 2.4 Signal inventory summary (computed from every header)")
code("""
def _vc(s):
    return ", ".join(f"{k}: {v}" for k, v in s.value_counts().head(4).items())

summary_tbl = sig.groupby(["dataset", "subset"]).agg(
    records=("record_id", "size"),
    fs_hz=("fs", _vc), n_leads=("n_leads", _vc), duration_s=("duration_s", _vc),
    signal_file_type=("signal_files", lambda s: _vc(s.str.rsplit(".", n=1).str[-1])),
    missing_signal_file=("signal_file_exists", lambda s: int((~s.astype(bool)).sum())),
    header_read_errors=("read_error", lambda s: int(s.notna().sum())),
)
summary_tbl
""")
md("### 2.5 Metadata tables")
code("""
PTB_ROOT = cfg["datasets"]["ptbxl"]["root"]
ptb = load_ptbxl_metadata(PTB_ROOT)
scp = load_scp_statements(PTB_ROOT)
chap = chapman_metadata(sig)
cond = load_chapman_conditions(cfg["datasets"]["chapman_shaoxing"]["root"])
idb = image_db_metadata(sig)
for n, d in [("PTB-XL metadata", ptb), ("SCP statements", scp), ("Chapman-Shaoxing", chap),
             ("Chapman condition table", cond), ("ECG-Image-Database", idb)]:
    print(f"{n:26s} {d.shape}")
""")
md("""
### 2.6 Image ↔ signal associations
Each image file name is `<record_id>_<variant>.<ext>`, which links it to the WFDB record in the same folder. For D0
I also check whether each record **is** a PTB-XL record: I compare the per-lead checksums in its header with those
of PTB-XL `records500/<ecg_id>_hr`. If they match, the images show PTB-XL signals, so D0 must inherit PTB-XL's
patient-level split. Otherwise images of test-set patients could leak into training.
""")
code("""
ptb500 = sig[(sig.dataset == "ptbxl") & (sig.subset == "records500")].copy()
ptb500["ecg_id"] = ptb500.record_id.str[:5].astype(int)
d0 = idb[idb.subset == "D0"].reset_index().merge(
    ptb500[["ecg_id", "fingerprint"]], left_on="ptbxl_ecg_id", right_on="ecg_id", how="left", suffixes=("", "_ptbxl"))
d0["is_ptbxl_record"] = d0.fingerprint == d0.fingerprint_ptbxl
print("D0 records whose signal is identical to PTB-XL records500/<ecg_id>:", d0.is_ptbxl_record.sum(), "of", len(d0))
print("Distinct PTB-XL patients behind D0:", ptb.loc[d0.ptbxl_ecg_id, "patient_id"].nunique())

img_per_rec = imgs.groupby(["subset", "record_id"]).size().rename("images")
rec_without_img = set(idb.index) - set(imgs.record_id.dropna())
print("Image files not matching the naming pattern:", imgs.record_id.isna().sum())
print("Image-DB records without any image:", len(rec_without_img))
print("Images whose record has no WFDB header:", (~imgs.record_id.isin(idb.index)).sum())
display(imgs.groupby(["subset", "ext"]).size().unstack(fill_value=0))
display(img_per_rec.groupby("subset").describe()[["count", "mean", "min", "max"]])
""")

# ============================================================ Section 3
md("""
## 3. Exploratory Data Analysis

Every significant chart is followed by an **Observation** and an **Implication for CardioLens**. Both are written from
the numbers this notebook computes.
""")
md("### 3.1 PTB-XL")
code("""
rec_per_pat = ptb.groupby("patient_id").size()
print(f"Recordings: {len(ptb):,} | patients: {ptb.patient_id.nunique():,} | "
      f"patients with >1 recording: {(rec_per_pat > 1).sum():,} ({100 * (rec_per_pat > 1).mean():.1f}%) | "
      f"max recordings per patient: {rec_per_pat.max()}")
print("Duplicate ecg_id:", ptb.index.duplicated().sum(), "| duplicate filename_hr:", ptb.filename_hr.duplicated().sum())
""")
viz("Recordings per patient (PTB-XL)", """
fig, ax = plt.subplots(figsize=(7, 3))
vc = rec_per_pat.value_counts().sort_index()
ax.bar(vc.index, vc.values, color=DATASET_COLORS["ptbxl"], width=0.7)
ax.set_yscale("log"); ax.set_xlabel("Recordings per patient"); ax.set_ylabel("Patients (log scale)")
ax.set_title("PTB-XL: recordings per patient")
plt.show()
""", "ptb_rec_per_patient")
viz("Age and sex distribution (PTB-XL)", """
print("Age values ≥ 300 (PTB-XL encodes ages > 89 as 300):", (ptb.age >= 300).sum())
fig, ax = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={"width_ratios": [3, 1]})
ax[0].hist(ptb.age[ptb.age < 300], bins=40, color=DATASET_COLORS["ptbxl"], edgecolor="white", linewidth=0.5)
ax[0].set_xlabel("Age (years)"); ax[0].set_ylabel("Recordings"); ax[0].set_title("Age (ages > 89 excluded)")
sex = ptb.sex.map({0: "male", 1: "female"}).value_counts()
ax[1].bar(sex.index, sex.values, color=PALETTE[:2]); ax[1].set_title("Sex"); ax[1].set_ylabel("Recordings")
plt.show()
""", "ptb_age_sex")
viz("Missing values in PTB-XL metadata", """
miss = ptb.drop(columns=["scp_codes"]).isna().mean().mul(100).sort_values()
miss = miss[miss > 0]
fig, ax = plt.subplots(figsize=(7, 0.28 * len(miss) + 0.8))
ax.barh(miss.index, miss.values, color=DATASET_COLORS["ptbxl"]); ax.set_xlabel("Missing (% of recordings)")
ax.set_title("PTB-XL: columns with missing values"); ax.set_xlim(0, 100)
for y, v in enumerate(miss.values):
    ax.text(v + 1, y, f"{v:.0f}%", va="center", fontsize=7)
plt.show()
""", "ptb_missing")
viz("Signal-quality annotations in PTB-XL metadata", """
qcols = ["baseline_drift", "static_noise", "burst_noise", "electrodes_problems", "extra_beats", "pacemaker"]
q = ptb[qcols].notna().mean().mul(100).sort_values()
fig, ax = plt.subplots(figsize=(7, 2.6))
ax.barh(q.index, q.values, color=DATASET_COLORS["ptbxl"]); ax.set_xlabel("Recordings flagged (%)")
ax.set_title("PTB-XL: recordings with a signal-quality / technical annotation")
for y, v in enumerate(q.values):
    ax.text(v + 0.3, y, f"{v:.1f}%", va="center", fontsize=7)
plt.show()
print("Recordings with ≥1 quality annotation:", ptb[qcols].notna().any(axis=1).sum())
""", "ptb_quality_flags")
viz("Most frequent SCP-ECG statements (PTB-XL)", """
code_counts = pd.Series([c for d in ptb.scp_codes for c in d]).value_counts()
top = code_counts.head(25)[::-1]
kind = scp.reindex(top.index).apply(lambda r: "diagnostic" if r.diagnostic == 1 else
                                    ("rhythm" if r.rhythm == 1 else "form"), axis=1)
colors = kind.map({"diagnostic": PALETTE[0], "form": PALETTE[1], "rhythm": PALETTE[2]})
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top.index, top.values, color=colors)
ax.set_xlabel("Recordings"); ax.set_title("PTB-XL: 25 most frequent SCP statements")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=PALETTE[i], label=l) for i, l in enumerate(["diagnostic", "form", "rhythm"])], loc="lower right")
plt.show()
print("Distinct SCP codes used:", len(code_counts), "| statement types in scp_statements.csv:",
      dict(diagnostic=int((scp.diagnostic == 1).sum()), form=int((scp.form == 1).sum()), rhythm=int((scp.rhythm == 1).sum())))
""", "ptb_scp_top")
code("""
ptb["superclasses"] = ptb.scp_codes.map(lambda d: ptbxl_superclasses(d, scp))
ptb = add_targets(ptb)
ptb["n_superclasses"] = ptb[SUPERCLASSES].sum(axis=1)
""")
viz("Diagnostic superclass distribution (PTB-XL, multi-label)", """
cnt = ptb[SUPERCLASSES].sum()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].bar(cnt.index, cnt.values, color=[CLASS_COLORS[c] for c in cnt.index])
for x, v in enumerate(cnt.values):
    ax[0].text(x, v, f"{v:,}\\n({100 * v / len(ptb):.1f}%)", ha="center", va="bottom", fontsize=7)
ax[0].set_ylabel("Recordings"); ax[0].set_title("Recordings per superclass"); ax[0].set_ylim(0, cnt.max() * 1.2)
nl = ptb.n_superclasses.value_counts().sort_index()
ax[1].bar(nl.index.astype(str), nl.values, color=DATASET_COLORS["ptbxl"])
ax[1].set_xlabel("Superclasses per recording"); ax[1].set_ylabel("Recordings"); ax[1].set_title("Labels per recording")
plt.show()
print("Recordings without any diagnostic superclass:", (ptb.label_status == "no_superclass").sum())
""", "ptb_superclass")
viz("Superclass co-occurrence (PTB-XL)", """
Y = ptb[SUPERCLASSES]
co = Y.T @ Y
cond_pct = co.div(np.diag(co), axis=0).mul(100)   # row: P(column | row)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cond_pct, annot=True, fmt=".0f", cmap=SEQ_CMAP, cbar_kws={"label": "% of row class"}, ax=ax,
            linewidths=2, linecolor="white")
ax.set_title("P(column | row) in %"); ax.set_xlabel(""); ax.set_ylabel("")
plt.show()
""", "ptb_cooccur")
viz("Class prevalence across the 10 stratified folds (PTB-XL)", """
fold_prev = ptb.groupby("strat_fold")[SUPERCLASSES].mean().mul(100)
fig, ax = plt.subplots(figsize=(8, 3))
for c in SUPERCLASSES:
    ax.plot(fold_prev.index, fold_prev[c], marker="o", lw=2, ms=5, color=CLASS_COLORS[c], label=c)
ax.set_xticks(range(1, 11)); ax.set_xlabel("strat_fold"); ax.set_ylabel("Prevalence (%)")
ax.set_title("Superclass prevalence per fold"); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.25))
plt.show()
print("Patients appearing in more than one fold:", (ptb.groupby("patient_id").strat_fold.nunique() > 1).sum())
display(ptb.strat_fold.value_counts().sort_index().to_frame("recordings").T)
""", "ptb_folds")
viz("Representative waveforms: NORM-only vs MI-only (PTB-XL, 500 Hz)", """
def _pick(mask):
    return ptb[mask].sample(1, random_state=SEED).iloc[0]
norm_r = _pick((ptb.superclasses.map(tuple) == ("NORM",)) & ptb.validated_by_human)
mi_r = _pick((ptb.superclasses.map(tuple) == ("MI",)) & ptb.validated_by_human)
fig, axes = plt.subplots(12, 2, figsize=(14, 11), sharex=True)
for col, r in enumerate([norm_r, mi_r]):
    x, meta = load_record(PTB_ROOT / r.filename_hr)
    plot_ecg(x, meta["fs"], meta["lead_names"], axes=axes[:, col],
             title=f"ecg_id {r.name}: {'+'.join(r.superclasses)} | SCP {list(r.scp_codes)}")
plt.tight_layout(); plt.show()
""", "ptb_waveforms")

md("### 3.2 Chapman-Shaoxing")
code("""
print(f"Records: {len(chap):,} | age missing: {chap.age.isna().sum()} | sex values: {chap.sex.value_counts(dropna=False).to_dict()}")
print("Records with no Dx code:", (chap.dx_codes.str.len() == 0).sum())
print("Header read errors:", chap.read_error.notna().sum(), "| missing .mat:", (~chap.signal_file_exists.astype(bool)).sum())
print("Patient identifiers: none in the headers. The database documentation treats each record as a separate patient;",
      "this is an assumption the splits must document.")
""")
viz("Age and sex distribution (Chapman-Shaoxing)", """
fig, ax = plt.subplots(1, 2, figsize=(11, 3), gridspec_kw={"width_ratios": [3, 1]})
ax[0].hist(chap.age.dropna(), bins=40, color=DATASET_COLORS["chapman_shaoxing"], edgecolor="white", linewidth=0.5)
ax[0].set_xlabel("Age (years)"); ax[0].set_ylabel("Records"); ax[0].set_title("Age")
s = chap.sex.fillna("missing").value_counts()
ax[1].bar(s.index, s.values, color=PALETTE[:len(s)]); ax[1].set_title("Sex"); ax[1].set_ylabel("Records")
plt.show()
""", "chap_age_sex")
viz("Most frequent diagnoses (Chapman-Shaoxing, SNOMED-CT)", """
acr = cond.groupby("snomed").acronym.agg("/".join)
dx_counts = pd.Series([c for l in chap.dx_codes for c in l]).value_counts()
top = dx_counts.head(25)[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh([f"{acr.get(c, '?')} ({c})" for c in top.index], top.values, color=DATASET_COLORS["chapman_shaoxing"])
ax.set_xlabel("Records"); ax.set_title("Chapman-Shaoxing: 25 most frequent Dx codes")
plt.show()
unknown = dx_counts[~dx_counts.index.isin(cond.snomed)]
print(f"Distinct Dx codes: {len(dx_counts)} | codes not in ConditionNames_SNOMED-CT.csv: {len(unknown)} "
      f"(records affected: {chap.dx_codes.map(lambda l: any(c in unknown.index for c in l)).sum()})")
display(unknown.head(15).to_frame("records"))
""", "chap_dx_top")
viz("Diagnoses per record (Chapman-Shaoxing)", """
nd = chap.dx_codes.str.len().value_counts().sort_index()
fig, ax = plt.subplots(figsize=(7, 3))
ax.bar(nd.index.astype(str), nd.values, color=DATASET_COLORS["chapman_shaoxing"])
ax.set_xlabel("Dx codes per record"); ax.set_ylabel("Records"); ax.set_title("Chapman-Shaoxing: labels per record")
plt.show()
""", "chap_n_dx")
viz("Representative waveforms: sinus rhythm only vs atrial fibrillation (Chapman-Shaoxing)", """
CH_ROOT = cfg["datasets"]["chapman_shaoxing"]["root"]
sr = chap[chap.dx_codes.map(lambda l: l == [426783006])].sample(1, random_state=SEED).iloc[0]
af = chap[chap.dx_codes.map(lambda l: 164889003 in l)].sample(1, random_state=SEED).iloc[0]
fig, axes = plt.subplots(12, 2, figsize=(14, 11), sharex=True)
for col, (r, name) in enumerate([(sr, "SR only"), (af, "AFIB")]):
    x, meta = load_record(CH_ROOT / r.rel_path)
    plot_ecg(x, meta["fs"], meta["lead_names"], axes=axes[:, col], title=f"{r.name}: {name} | Dx {r.dx_codes}")
plt.tight_layout(); plt.show()
""", "chap_waveforms")

md("### 3.3 ECG-Image-Database")
code("""
print(idb.groupby("subset").agg(records=("fs", "size"), fs_hz=("fs", "first"), duration_s=("duration_s", "first"),
                                labelled=("source_labels", lambda s: (s.str.len() > 0).sum())))
""")
viz("Imaging variants per subset (ECG-Image-Database)", """
var = imgs.assign(v=imgs.variant + " (" + imgs.ext.str.lstrip(".") + ")").groupby(["subset", "v"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(13, 2.6))
sns.heatmap(var, annot=True, fmt="d", cmap=SEQ_CMAP, cbar=False, ax=ax, linewidths=2, linecolor="white", annot_kws={"fontsize": 7})
ax.set_xlabel("Variant id (file type)"); ax.set_ylabel("Subset"); ax.set_title("Image files per subset and variant id")
plt.show()
""", "idb_variants")
viz("Image resolution (ECG-Image-Database)", """
fig, ax = plt.subplots(figsize=(7, 4))
for i, (sub, g) in enumerate(imgs.dropna(subset=["width_px"]).groupby("subset")):
    ax.scatter(g.width_px, g.height_px, s=10, alpha=0.4, color=PALETTE[i], label=f"{sub} (n={len(g):,})")
ax.set_xlabel("Width (px)"); ax.set_ylabel("Height (px)"); ax.set_title("Raster image dimensions (PDFs excluded)")
ax.legend(markerscale=2)
plt.show()
display(imgs.groupby(["subset", "ext"]).size_bytes.describe()[["count", "50%", "max"]].div([1, 1e6, 1e6]).rename(
    columns={"50%": "median_MB", "max": "max_MB"}).round(2))
""", "idb_resolution")
viz("Image quality metrics on a stratified sample (ECG-Image-Database)", """
raster = imgs[imgs.ext != ".pdf"]
n_per = cfg["eda"]["image_sample"] // raster.subset.nunique()
samp = raster.groupby("subset").sample(n=n_per, random_state=SEED)
IDB_ROOT = cfg["datasets"]["ecg_image_db"]["root"]
rows = []
for _, r in samp.iterrows():
    im = cv2.imread(str(IDB_ROOT / r.rel_path))
    if im is None:
        print("Unreadable:", r.rel_path); continue
    rows.append({"subset": r.subset, "variant": r.variant, **image_quality_metrics(im)})
iq = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 3, figsize=(13, 3))
for a, m, lab in zip(ax, ["brightness", "contrast", "sharpness"], ["Mean grey level (0-255)", "Grey-level std", "Variance of Laplacian (log)"]):
    sns.boxplot(data=iq, x="subset", y=m, hue="subset", palette=PALETTE[:3], ax=a, legend=False, fliersize=2, linewidth=0.8)
    a.set_ylabel(lab); a.set_xlabel("")
ax[2].set_yscale("log"); fig.suptitle(f"Image quality on {len(iq)} sampled images (downscaled to 1024 px)", fontsize=11)
plt.tight_layout(); plt.show()
display(iq.groupby("subset")[["brightness", "contrast", "sharpness"]].median().round(1))
""", "idb_quality")
viz("Example images: all variants of one D0 record, and one D2 record", """
def _thumb(path, side=500):
    im = cv2.imread(str(path)); s = side / max(im.shape[:2])
    return cv2.cvtColor(cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
for rec in [imgs[imgs.subset == "D0"].record_id.iloc[0], imgs[imgs.subset == "D2"].record_id.iloc[0]]:
    g = imgs[(imgs.record_id == rec) & (imgs.ext != ".pdf")].sort_values("variant")
    fig, axes = plt.subplots(1, len(g), figsize=(2.6 * len(g), 2.6))
    for a, (_, r) in zip(np.atleast_1d(axes), g.iterrows()):
        a.imshow(_thumb(IDB_ROOT / r.rel_path)); a.set_title(f"{r.variant}{r.ext}", fontsize=8); a.axis("off")
    fig.suptitle(f"{rec}: raster variants", fontsize=10); plt.tight_layout(); plt.show()
""", "idb_examples")
viz("Source labels in D1 (Emory; GE 12SL machine statements)", """
d1 = idb[idb.subset == "D1"]
lab = pd.Series([l for ls in d1.source_labels for l in ls]).value_counts()
fig, ax = plt.subplots(figsize=(7, 3))
ax.barh(lab.index[::-1], lab.values[::-1], color=DATASET_COLORS["ecg_image_db"])
ax.set_xlabel("Records"); ax.set_title(f"D1 label statements (n={len(d1)} records)")
plt.show()
print("D1 records with an empty label list:", (d1.source_labels.str.len() == 0).sum())
""", "idb_d1_labels")

md("### 3.4 Signal quality across datasets (random sample of records)")
viz("Signal-quality metrics on sampled records (all datasets)", """
n = cfg["eda"]["signal_sample_per_dataset"]
pools = {"ptbxl": sig[(sig.dataset == "ptbxl") & (sig.subset == "records500")],
         "chapman_shaoxing": sig[sig.dataset == "chapman_shaoxing"],
         "ecg_image_db": sig[sig.dataset == "ecg_image_db"]}
rows, amp = [], {}
for ds, pool in pools.items():
    pool = pool[pool.signal_file_exists.astype(bool)].sample(min(n, len(pool)), random_state=SEED)
    vals = []
    for _, r in pool.iterrows():
        try:
            x, meta = load_record(cfg["datasets"][ds]["root"] / r.rel_path)
        except Exception as e:
            print("Load failed:", ds, r.rel_path, e); continue
        rows.append({"dataset": ds, "subset": r.subset, "record_id": r.record_id, **signal_quality_metrics(x, meta["fs"])})
        vals.append(np.nan_to_num(x[:, 1]))  # lead II
    amp[ds] = np.concatenate(vals)
sq = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 3, figsize=(13, 3.2))
for a, m, lab, log in zip(ax, ["baseline_wander_mv", "powerline_ratio", "max_abs_mv"],
                         ["Baseline wander (mV, < 0.5 Hz std)", "Power within ±1 Hz of 50/60 Hz (share)", "Max |amplitude| (mV)"],
                         [False, True, True]):
    sns.boxplot(data=sq, x="dataset", y=m, hue="dataset", palette=DATASET_COLORS, ax=a, legend=False, fliersize=2, linewidth=0.8)
    a.set_ylabel(lab); a.set_xlabel(""); a.tick_params(axis="x", labelsize=7)
    if log: a.set_yscale("log")
plt.tight_layout(); plt.show()
display(sq.groupby("dataset").agg(records=("record_id", "size"), any_nan=("nan_frac", lambda s: (s > 0).sum()),
        with_flat_lead=("n_flat_leads", lambda s: (s > 0).sum()), all_leads_flat=("n_flat_leads", lambda s: (s == 12).sum()),
        median_wander_mv=("baseline_wander_mv", "median"), median_powerline=("powerline_ratio", "median"),
        p99_max_abs_mv=("max_abs_mv", lambda s: s.quantile(0.99))).round(4))
""", "sig_quality")
viz("Lead II amplitude distribution per dataset", """
fig, ax = plt.subplots(figsize=(8, 3))
for ds, v in amp.items():
    ax.hist(np.clip(v, -3, 3), bins=200, density=True, histtype="step", lw=2, color=DATASET_COLORS[ds], label=ds)
ax.set_yscale("log"); ax.set_xlabel("Lead II amplitude (mV, clipped to ±3)"); ax.set_ylabel("Density (log)")
ax.set_title("Lead II sample amplitudes (sampled records)"); ax.legend()
plt.show()
display(pd.DataFrame({ds: pd.Series(v).describe(percentiles=[0.01, 0.5, 0.99]) for ds, v in amp.items()}).round(3))
""", "sig_amplitude")

md("### 3.5 Duplicate and overlapping records")
viz("Records with identical signals (header checksum fingerprint)", """
print("Records involved in duplicate groups:", len(dups), "| groups:", dups.fingerprint.nunique())
g = dups.groupby(["datasets_in_group", "zero_checksum"]).agg(groups=("fingerprint", "nunique"), records=("record_id", "size"))
display(g)
dups.to_csv(META / "duplicate_record_report.csv", index=False)
plot = g.reset_index()
plot["label"] = plot.datasets_in_group + np.where(plot.zero_checksum, " (all-zero checksum)", "")
fig, ax = plt.subplots(figsize=(8, 0.45 * len(plot) + 0.8))
ax.barh(plot.label, plot.records, color=DATASET_COLORS["ecg_image_db"]); ax.set_xlabel("Records in duplicate groups")
ax.set_title("Duplicate-signal groups by datasets involved")
for y, v in enumerate(plot.records):
    ax.text(v, y, f" {v:,}", va="center", fontsize=7)
plt.show()
""", "dups")
code("""
chap_dup = dups[dups.datasets_in_group == "chapman_shaoxing"]
if len(chap_dup):
    ex = chap_dup[~chap_dup.zero_checksum].groupby("fingerprint").head(2).head(4)
    print("Example non-zero Chapman duplicate group(s):"); display(ex[["fingerprint", "record_id", "rel_path"]])
""")

# ============================================================ Section 4
md("""
## 4. Diagnostic Label Mapping

Rules (implemented in `src/data/label_mapping.py`):
1. **Source labels are never overwritten.** Superclass targets are extra columns.
2. **PTB-XL:** every SCP code with `diagnostic == 1` maps to its `diagnostic_class`. This follows the official PhysioNet
   example and uses all codes, whatever their likelihood value.
3. **Chapman-Shaoxing:** only SNOMED codes with a clinically compatible PTB-XL equivalent are mapped. Each has a
   confidence (`direct` / `approximate`) and a written rationale. ST elevation, T-wave inversion, Q waves, early
   repolarisation, axis shifts, low voltage and all rhythm codes are **deliberately left unmapped**.
   **NORM is derived:** it is assigned only when sinus rhythm is the sole annotation.
4. **D1 (Emory):** `NORM, Old MI→MI, STTC, CD, HYP`. Rhythm statements (BRADY, TACHY, AFIB/AFL…) stay as source
   labels only. **D0** inherits its PTB-XL record's labels. **D2** has no labels.
5. A record with no mapped superclass gets `label_status = "no_superclass"`. It is **not** treated as a confirmed
   negative for the five classes.

**All mappings are pending clinician review** (`clinician_review = pending` in the report).
""")
code("""
diag = scp[scp.diagnostic == 1].reset_index(names="scp_code")
diag["n_recordings"] = diag.scp_code.map(code_counts).fillna(0).astype(int)
display(diag.groupby("diagnostic_class").agg(statements=("scp_code", "size"), subclasses=("diagnostic_subclass", "nunique"),
                                             recordings_with_statement=("n_recordings", "sum")))
lik = pd.Series([v for d in ptb.scp_codes for c, v in d.items() if c in set(diag.scp_code)])
print("Likelihood values on diagnostic statements:", lik.value_counts().sort_index().to_dict())
""")
code("""
chap["superclasses"] = chap.dx_codes.map(chapman_superclasses)
chap = add_targets(chap)
report = chapman_mapping_report(cond, chap.dx_codes)
report.to_csv(META / "label_mapping_report.csv", index=False)
display(report[report.n_records > 0].head(40))
""")
viz("How much of Chapman-Shaoxing maps to the five superclasses", """
st = chap.label_status.value_counts()
conf_records = report.groupby("confidence").n_records.sum().drop("unmapped", errors="ignore")
fig, ax = plt.subplots(1, 2, figsize=(11, 3))
ax[0].bar(st.index, st.values, color=[PALETTE[0], "#999999"][:len(st)])
for x, v in enumerate(st.values):
    ax[0].text(x, v, f"{v:,} ({100 * v / len(chap):.1f}%)", ha="center", va="bottom", fontsize=8)
ax[0].set_ylabel("Records"); ax[0].set_title("Records with ≥1 mapped superclass"); ax[0].set_ylim(0, st.max() * 1.15)
u = report[report.confidence == "unmapped"].head(10)[::-1]
ax[1].barh(u.acronym + " (" + u.snomed.astype(str) + ")", u.n_records, color="#999999")
ax[1].set_xlabel("Records"); ax[1].set_title("Most frequent unmapped codes")
plt.tight_layout(); plt.show()
print("Code occurrences by mapping confidence:", conf_records.to_dict())
""", "chap_mapping")
code("""
idb["superclasses"] = [
    ptb.superclasses.get(r.ptbxl_ecg_id, []) if r.subset == "D0" else
    image_db_superclasses(r.source_labels) if r.subset == "D1" else []
    for r in idb.itertuples()]
idb = add_targets(idb)
idb.loc[idb.subset == "D2", "label_status"] = "unlabelled_source"
display(idb.groupby(["subset", "label_status"]).size().unstack(fill_value=0))
""")
viz("Superclass prevalence by dataset (labelled records only)", """
dist = label_distribution({"ptbxl": ptb, "chapman_shaoxing": chap,
                           "ecg_image_db_D0": idb[idb.subset == "D0"], "ecg_image_db_D1": idb[idb.subset == "D1"]})
dist.to_csv(META / "diagnostic_label_distribution.csv", index=False)
piv = dist.pivot(index="superclass", columns="dataset", values="pct_of_labelled").loc[SUPERCLASSES]
fig, ax = plt.subplots(figsize=(10, 3.5))
w = 0.2
cols = {"ptbxl": PALETTE[0], "chapman_shaoxing": PALETTE[1], "ecg_image_db_D0": PALETTE[2], "ecg_image_db_D1": PALETTE[3]}
for i, ds in enumerate(cols):
    ax.bar(np.arange(5) + (i - 1.5) * w, piv[ds], width=w - 0.02, color=cols[ds], label=ds)
ax.set_xticks(range(5), SUPERCLASSES); ax.set_ylabel("% of labelled records"); ax.legend(ncol=4, loc="upper right")
ax.set_title("Superclass prevalence (multi-label, so columns do not sum to 100%)")
plt.show()
display(dist.pivot(index="superclass", columns="dataset", values="n_records").loc[SUPERCLASSES])
""", "label_prevalence")
md("### 4.1 Persist targets and reports")
code("""
keep = ["superclasses", *SUPERCLASSES, "label_status"]
ptb[["patient_id", "strat_fold", "filename_hr", "scp_codes", *keep]].to_csv(META / "targets_ptbxl.csv")
chap[["rel_path", "dx_codes", *keep]].to_csv(META / "targets_chapman_shaoxing.csv")
idb[["subset", "rel_path", "ptbxl_ecg_id", "source_labels", *keep]].to_csv(META / "targets_ecg_image_db.csv")

missing = missing_data_report({"ptbxl_metadata": ptb.drop(columns=["scp_codes", "superclasses"]),
                               "chapman_shaoxing": chap[["age", "sex", "hdr_dx"]], "ecg_image_db": idb[["age", "sex", "hdr_labels"]],
                               "signal_inventory": sig[["fs", "n_leads", "n_samples", "signal_files", "fingerprint"]]})
missing.to_csv(META / "missing_data_report.csv", index=False)
summary = write_dataset_summary(cfg, inv, extra={
    "d0_records_identical_to_ptbxl": int(d0.is_ptbxl_record.sum()),
    "ptbxl_patients": int(ptb.patient_id.nunique()),
    "label_status": {"ptbxl": ptb.label_status.value_counts().to_dict(),
                     "chapman_shaoxing": chap.label_status.value_counts().to_dict(),
                     "ecg_image_db": idb.label_status.value_counts().to_dict()}})
print(sorted(p.name for p in META.iterdir()))
""")

# ============================================================ Section 5 (Milestone 2)
md("""
## 5. Data Cleaning and Signal Preprocessing

Every record that reaches a model passes through **one** function, `src.preprocessing.signal_cleaning.clean_ecg`.
The backend uses the same function on reconstructed signals.

| Step | What | Why |
|---|---|---|
| 1 | Reorder to standard lead order (`I, II, III, aVR, aVL, aVF, V1–V6`), case-insensitive | PTB-XL writes `AVR`; other sets write `aVR` |
| 2 | Linear interpolation of NaN gaps (counted, never silent) | some Chapman records contain NaN runs |
| 3 | Zero-phase Butterworth band-pass (config `preprocessing.bandpass_hz`) | removes baseline wander and 50/60 Hz mains/EMG; reconstructed image signals carry little above 40 Hz anyway |
| 4 | Polyphase resampling to `preprocessing.target_fs` | D2 is 1000 Hz, the rest 500 Hz |
| 5 | Centre-crop / zero-pad to `preprocessing.duration_s` (real length returned) | fixed model input; D2 has only 5 s |

Amplitudes stay in **mV**. Per-record standardisation would erase voltage criteria (e.g. LVH), so scaling uses one
mean/std per lead fitted on **training records only** (section 6.4).

Quality is assessed on **every** record (not a sample), on the raw signal. A record is **excluded** only when it
has no usable ECG; suspicious records are **flagged** and kept, so models learn from realistic noise. Every exclusion is
written to `excluded_records.csv` with its reason. Thresholds live in `configs/default.toml` (`[quality]`) and were set
from the distributions below.
""")
code("""
from src.preprocessing.quality_assessment import scan_signal_quality, quality_status
from src.preprocessing.signal_cleaning import clean_ecg, STANDARD_LEADS
from src.preprocessing.normalization import fit_lead_stats, save_stats
from src.data.dataset_split import build_splits, leakage_report, label_key

PRE, QRULES, SPL = cfg["preprocessing"], cfg["quality"], cfg["splits"]
REBUILD_QUALITY = False   # True = reload every record (~10 min on 8 cores); False = cached signal_quality.csv

# PTB-XL records100 are the same recordings as records500 at 100 Hz, so only records500 is scanned.
scan_rows = sig[~((sig.dataset == "ptbxl") & (sig.subset == "records100"))]
q = scan_signal_quality(cfg, scan_rows, rebuild=REBUILD_QUALITY)
q = quality_status(q, QRULES).merge(scan_rows[["dataset", "rel_path", "subset"]], on=["dataset", "rel_path"], how="left")
assert len(q) == len(scan_rows), "every scanned record must have a quality row"
print("Records scanned:", len(q), "| unreadable:", int(q.read_error.notna().sum()) if "read_error" in q else 0)
display(pd.crosstab([q.dataset, q.subset], q.quality_status, margins=True))
""")
md("### 5.1 Signal quality on every record")
viz("Quality metric distributions (all records, raw signal) with the chosen thresholds", """
fig, ax = plt.subplots(1, 4, figsize=(15, 3.2))
specs = [("max_abs_mv", "Max |amplitude| (mV)", QRULES["flag_max_abs_mv"], True),
         ("baseline_wander_mv", "Baseline wander (mV)", QRULES["flag_baseline_wander_mv"], True),
         ("powerline_ratio", "Mains-band power share", QRULES["flag_powerline_ratio"], True)]
for a, (m, lab, thr, log) in zip(ax, specs):
    for ds, g in q.groupby("dataset"):
        v = g[m].dropna(); v = v[v > 0]
        bins = np.logspace(np.log10(v.min()), np.log10(v.max()), 60)
        a.hist(v, bins=bins, density=True, histtype="step", lw=2, color=DATASET_COLORS[ds], label=ds)
    a.axvline(thr, color="#191919", ls="--", lw=1); a.text(thr, a.get_ylim()[1] * 0.9, f" flag > {thr}", fontsize=7)
    a.set_xscale("log"); a.set_xlabel(lab); a.set_ylabel("Density")
ax[0].legend(loc="upper left")
fl = pd.crosstab(q.n_flat_leads.fillna(-1).astype(int), q.dataset)
fl.index = fl.index.map(lambda k: "unreadable" if k == -1 else str(k))
fl.plot.bar(ax=ax[3], color=[DATASET_COLORS[c] for c in fl.columns], legend=False, width=0.8)
ax[3].set_yscale("log"); ax[3].set_xlabel("Flat leads (std < 10 µV)"); ax[3].set_ylabel("Records (log)")
ax[3].axvline(list(fl.index).index(str(QRULES["exclude_min_flat_leads"])) - 0.5 if str(QRULES["exclude_min_flat_leads"]) in fl.index else len(fl) - 0.5,
              color="#191919", ls="--", lw=1)
plt.tight_layout(); plt.show()
display(q.groupby("dataset")[["max_abs_mv", "baseline_wander_mv", "powerline_ratio"]].quantile([0.5, 0.99, 0.999]).unstack().round(3))
display(fl.T)
""", "q_dist")
viz("Quality status and reasons per dataset", """
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
st = pd.crosstab(q.dataset, q.quality_status).reindex(columns=["ok", "flagged", "excluded"], fill_value=0)
st.plot.barh(stacked=True, ax=ax[0], color=[PALETTE[2], PALETTE[3], PALETTE[7]], width=0.6, edgecolor="white", linewidth=2)
for y, (ds, r) in enumerate(st.iterrows()):
    ax[0].text(r.sum(), y, f"  excl {r.excluded:,} | flag {r.flagged:,}", va="center", fontsize=7)
ax[0].set_xlabel("Records"); ax[0].set_ylabel(""); ax[0].set_title("Quality status"); ax[0].set_xlim(0, st.sum(axis=1).max() * 1.35)
rs = q.loc[q.quality_reasons.fillna("") != "", ["dataset", "quality_reasons"]]
rs = rs.assign(reason=rs.quality_reasons.str.split(";")).explode("reason")
rc = rs.groupby(["reason", "dataset"]).size().unstack(fill_value=0)
rc = rc.loc[rc.sum(axis=1).sort_values().index]
rc.plot.barh(ax=ax[1], color=[DATASET_COLORS[c] for c in rc.columns], width=0.75)
ax[1].set_xscale("log"); ax[1].set_xlabel("Records (log)"); ax[1].set_ylabel(""); ax[1].set_title("Reasons (a record can have several)")
plt.tight_layout(); plt.show()
display(rc)
""", "q_status")
code("""
excluded = q[q.quality_status == "excluded"][["dataset", "subset", "record_id", "rel_path", "quality_reasons",
                                               *[c for c in ["read_error", "n_flat_leads", "nan_frac"] if c in q]]]
excluded.to_csv(META / "excluded_records.csv", index=False)
print(f"Excluded records logged to excluded_records.csv: {len(excluded)}")
display(excluded.head(30))
""")
md("### 5.2 Cleaning: before and after")
viz("Raw vs cleaned lead II for the noisiest usable records", """
usable = q[q.quality_status != "excluded"]
picks = [("ptbxl", "baseline_wander_mv", "highest baseline wander"),
         ("chapman_shaoxing", "powerline_ratio", "highest mains-band power"),
         ("ecg_image_db", None, "D2: 1000 Hz, 5 s -> resampled and padded")]
fig, ax = plt.subplots(len(picks), 1, figsize=(13, 7.5))
for a, (ds, m, why) in zip(ax, picks):
    pool = usable[usable.dataset == ds]
    r = pool.sort_values(m).iloc[-1] if m else pool[pool.subset == "D2"].iloc[0]
    x, meta = load_record(cfg["datasets"][ds]["root"] / r.rel_path)
    y, info = clean_ecg(x, meta["fs"], meta["lead_names"], PRE["target_fs"], PRE["duration_s"], PRE["bandpass_hz"])
    li = [n.upper() for n in meta["lead_names"]].index("II")
    a.plot(np.arange(len(x)) / meta["fs"], x[:, li], lw=0.8, color="#999999", label=f"raw ({meta['fs']} Hz)")
    a.plot(np.arange(len(y)) / PRE["target_fs"], y[:, 1], lw=0.8, color=PALETTE[0], label=f"cleaned ({PRE['target_fs']} Hz)")
    a.set_title(f"{ds} {r.record_id}: {why}  [valid samples {info['n_valid_samples']}, NaN filled {info['n_nan_filled']}]", fontsize=9)
    a.set_ylabel("mV"); a.legend(loc="upper right", ncol=2)
ax[-1].set_xlabel("Time (s)")
plt.tight_layout(); plt.show()
""", "clean_examples")
viz("Effect of cleaning on quality metrics (random usable records)", """
n_eval = PRE["eval_sample_per_dataset"]
rows, shapes = [], set()
for ds, g in usable.groupby("dataset"):
    for r in g.sample(min(n_eval, len(g)), random_state=SEED).itertuples():
        x, meta = load_record(cfg["datasets"][ds]["root"] / r.rel_path)
        y, info = clean_ecg(x, meta["fs"], meta["lead_names"], PRE["target_fs"], PRE["duration_s"], PRE["bandpass_hz"])
        shapes.add(y.shape); assert not np.isnan(y).any()
        before = signal_quality_metrics(x, meta["fs"]); after = signal_quality_metrics(y[:info["n_valid_samples"]], PRE["target_fs"])
        rows += [{"dataset": ds, "stage": s, **d} for s, d in [("raw", before), ("cleaned", after)]]
ce = pd.DataFrame(rows)
print("Output shapes:", shapes, "| NaN after cleaning: none")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
for a, m, lab in zip(ax, ["baseline_wander_mv", "powerline_ratio"], ["Baseline wander (mV)", "Mains-band power share"]):
    sns.boxplot(data=ce, x="dataset", y=m, hue="stage", palette={"raw": "#999999", "cleaned": PALETTE[0]}, ax=a,
                fliersize=1.5, linewidth=0.8)
    a.set_yscale("log"); a.set_ylabel(lab); a.set_xlabel("")
plt.tight_layout(); plt.show()
display(ce.groupby(["dataset", "stage"])[["baseline_wander_mv", "powerline_ratio", "max_abs_mv"]].median().unstack().round(4))
""", "clean_effect")

# ============================================================ Section 6 (Milestone 2)
md("""
## 6. Patient-Level Dataset Splitting

Implemented in `src/data/dataset_split.py`. Every record gets a fold `1–10`; **folds 1–8 = train, 9 = validation,
10 = test** (config `[splits]`). The test fold is reserved for final evaluation and is never used for training,
tuning, threshold choice or normalisation statistics.

| Dataset | Grouping (records that must stay together) | Basis |
|---|---|---|
| PTB-XL | patient | official `strat_fold` (patient-level, label-stratified) |
| Image-DB D0 | the PTB-XL patient of its source record | **inherited** fold, because D0 signals are PTB-XL signals |
| Chapman-Shaoxing | identical-signal duplicate groups | `StratifiedGroupKFold` on label combination |
| Image-DB D1 / D2 | record (all images of one ECG) | `StratifiedGroupKFold` on subset + label combination |

⚠️ **Limitation:** Chapman-Shaoxing, D1 and D2 publish **no patient ids**. Their splits are record-level with exact
duplicates grouped. A patient with several different ECGs may still appear in two splits. Results on these sets must
be reported with this caveat.

Images inherit the split of their record.
""")
code("""
REBUILD_SPLITS = False   # splits are frozen once written; rebuild only on purpose (it changes every later result)
split_file = META / "splits.csv"
if split_file.exists() and not REBUILD_SPLITS:
    splits = pd.read_csv(split_file)
else:
    splits = build_splits(pd.read_csv(META / "targets_ptbxl.csv"), pd.read_csv(META / "targets_chapman_shaoxing.csv"),
                          pd.read_csv(META / "targets_ecg_image_db.csv"), dups, SPL["n_folds"], SPL["val_fold"],
                          SPL["test_fold"], SPL["seed"])
    splits.to_csv(split_file, index=False)
print("Records with a split:", len(splits))
display(splits.groupby(["dataset", "split_basis"]).size().rename("records").to_frame())
""")
md("### 6.1 Leakage checks (each must pass)")
code("""
assert leakage_report(splits).empty, "a group appears in more than one split"
assert splits.duplicated(["dataset", "rel_path"]).sum() == 0
assert set(splits.dataset + "|" + splits.rel_path) == set(scan_rows.dataset + "|" + scan_rows.rel_path), "split table must cover every scanned record"

pt = pd.read_csv(META / "targets_ptbxl.csv")
assert pt.groupby("patient_id").strat_fold.nunique().max() == 1
d0s = splits[splits.record_id.str.startswith("D0_")].assign(ecg_id=lambda d: d.record_id.str[3:].astype(int))
assert (d0s.strat_fold.values == pt.set_index("ecg_id").strat_fold.loc[d0s.ecg_id].values).all()

chap_dups = dups[dups.datasets_in_group == "chapman_shaoxing"].merge(
    splits[splits.dataset == "chapman_shaoxing"][["record_id", "split"]], on="record_id")
assert (chap_dups.groupby("fingerprint").split.nunique() == 1).all()

img_split = imgs.merge(splits[splits.dataset == "ecg_image_db"][["record_id", "split"]], on="record_id", how="left")
assert img_split.split.notna().all() and (img_split.groupby("record_id").split.nunique() == 1).all()
print("All leakage checks passed:")
print(f"  {splits.group_id.nunique():,} groups, none in two splits")
print(f"  {len(d0s)} D0 records carry their PTB-XL source fold; {chap_dups.fingerprint.nunique()} Chapman duplicate groups kept together")
print(f"  {len(img_split):,} images inherit their record's split")
""")
md("### 6.2 Split composition")
viz("Records per split", """
comp = splits.merge(scan_rows[["dataset", "rel_path", "subset"]], on=["dataset", "rel_path"])
comp["part"] = np.where(comp.dataset == "ecg_image_db", "ecg_image_db " + comp.subset, comp.dataset)
tab = pd.crosstab(comp.part, comp.split)[["train", "val", "test"]]
fig, ax = plt.subplots(figsize=(10, 3))
share = tab.div(tab.sum(axis=1), axis=0) * 100
share.plot.barh(stacked=True, ax=ax, color=[PALETTE[0], PALETTE[1], PALETTE[2]], width=0.6, edgecolor="white", linewidth=2)
for y, n in enumerate(tab.sum(axis=1)):
    ax.text(101, y, f"n = {n:,}", va="center", fontsize=7)
ax.set_xlim(0, 112); ax.set_xlabel("% of records"); ax.set_ylabel(""); ax.set_title("Split shares per dataset")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.45, -0.25))
plt.show()
display(tab.assign(test_pct=(100 * tab.test / tab.sum(axis=1)).round(1), val_pct=(100 * tab.val / tab.sum(axis=1)).round(1)))
display(pd.crosstab(img_split.subset, img_split.split)[["train", "val", "test"]].rename_axis("images"))
""", "split_sizes")
viz("Superclass prevalence per split (labelled records)", """
tg = {"ptbxl": pt.assign(rel_path=pt.filename_hr), "chapman_shaoxing": pd.read_csv(META / "targets_chapman_shaoxing.csv"),
      "ecg_image_db": pd.read_csv(META / "targets_ecg_image_db.csv")}
prev = []
for ds, t in tg.items():
    t = t.merge(splits[splits.dataset == ds][["rel_path", "split"]], on="rel_path")
    lab = t[t.label_status == "labelled"]
    for sp, g in lab.groupby("split"):
        prev += [{"dataset": ds, "split": sp, "superclass": c, "pct": 100 * g[c].mean(), "n": len(g)} for c in SUPERCLASSES]
prev = pd.DataFrame(prev)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.2), sharey=True)
for a, (ds, g) in zip(ax, prev.groupby("dataset", sort=False)):
    p = g.pivot(index="superclass", columns="split", values="pct").loc[SUPERCLASSES, ["train", "val", "test"]]
    p.plot.bar(ax=a, color=[PALETTE[0], PALETTE[1], PALETTE[2]], width=0.75, legend=a is ax[0], rot=0)
    a.set_title(ds); a.set_xlabel(""); a.set_ylabel("% of labelled records")
plt.tight_layout(); plt.show()
display(prev.pivot_table(index=["dataset", "superclass"], columns="split", values="pct").round(1)[["train", "val", "test"]])
""", "split_prevalence")
md("### 6.3 Usable records per split after quality control")
code("""
usable_tab = splits.merge(q[["dataset", "rel_path", "quality_status"]], on=["dataset", "rel_path"])
display(pd.crosstab([usable_tab.dataset, usable_tab.split], usable_tab.quality_status, margins=True))
""")
md("""
### 6.4 Amplitude normalisation statistics (training split only)

One mean and std per lead, fitted on cleaned **PTB-XL training** records that are not excluded (a fixed random sample
of `preprocessing.norm_fit_records`, which is enough for 12 numbers per statistic). Validation and test records are
never used. Saved to `artifacts/preprocessing/lead_stats.json` for the training code and the backend.
""")
code("""
fit_pool = splits[(splits.dataset == "ptbxl") & (splits.split == "train")].merge(
    q[q.quality_status != "excluded"][["dataset", "rel_path"]], on=["dataset", "rel_path"])
fit_rows = fit_pool.sample(min(PRE["norm_fit_records"], len(fit_pool)), random_state=SEED)
cleaned = []
for r in fit_rows.itertuples():
    x, meta = load_record(cfg["datasets"]["ptbxl"]["root"] / r.rel_path)
    cleaned.append(clean_ecg(x, meta["fs"], meta["lead_names"], PRE["target_fs"], PRE["duration_s"], PRE["bandpass_hz"]))
stats = fit_lead_stats([y for y, _ in cleaned], n_valid=[i["n_valid_samples"] for _, i in cleaned])
stats.update(fit_on="ptbxl train split", n_records=len(fit_rows), seed=SEED, leads=STANDARD_LEADS)
save_stats(stats, cfg["paths"]["artifacts_dir"] / "preprocessing" / "lead_stats.json")
display(pd.DataFrame({"mean_mv": stats["mean"], "std_mv": stats["std"]}, index=STANDARD_LEADS).round(4).T)
""")

# ============================================================ Section 7 (Milestone 3)
md("""
## 7. ECG Image Preprocessing

Implemented in `src/preprocessing/image_cleaning.py` (classical OpenCV; why no learned model: see 8.4).
`preprocess_image` runs, in order:

| Step | Method | Output |
|---|---|---|
| Load | PDF pages rendered with PyMuPDF at 200 dpi; raster images with OpenCV | BGR image, longest side capped at 2,400 px |
| Paper boundary | grid-line density map (black-hat) → largest region → 4-corner polygon and min-area rectangle | up to 2 candidate quads |
| Perspective | warp each candidate to a rectangle; "no warp" is always a candidate too | |
| Rotation | angle in ±6° (0.1° steps) that makes the horizontal ink profile sharpest | `rotation_deg` |
| Shadows / noise | divide each channel by its own background (dilate + median blur), then a 3×3 median | flat, white paper |
| Grid | autocorrelation of row/column darkness profiles fitted to a lattice; 1 mm and 5 mm periods | `grid_period_px`, `grid_strength` |
| Choice | the candidate with the **most regular grid** wins (a wrong crop or warp breaks the lattice) | `paper_quad` |
| Scale | resize so 1 mm = `digitization.px_per_mm` (10) px | known paper scale |

Calibration information (the 1 mV pulse) is read from the waveform mask in section 8, because it is part of the trace
ink. Image quality metrics (brightness, contrast, sharpness) come from `quality_assessment.image_quality_metrics`.

**ECG-Image-Database variant codes** (from the dataset documentation and inspection of the files):

| Subset | Variants | What they are |
|---|---|---|
| D0 / D1 | 01 (PDF), 02 / 15 (PNG) | machine renders; 15 has a green grid |
| D0 / D1 | 04, 12 | colour scans |
| D0 / D1 | 05, 13 | black-and-white (binarised) scans: grid as black as the trace |
| D0 / D1 | 06, 10, 11 | phone photos of the printout (shadows, perspective, creases) |
| D0 / D1 | 07 | phone photo of the ECG on a computer monitor (moiré) |
| D0 | 14 | PDF with a green grid |
| D2 | l00–l02 / p00–p02 | Schiller limb page / chest page, scan and photos at three resolutions; 50 mm/s, 5 s |

**Digitisation examples use development records only** (`digitization.dev_records`, used while building the
pipeline, so they are excluded from evaluation). No test-split image is used anywhere in this milestone.
""")
code("""
from src.preprocessing.image_cleaning import (load_image, find_paper_quads, warp_quad, estimate_skew, rotate,
                                              normalise_illumination, preprocess_image, _resize_max, WORK_MAX_SIDE)
from src.digitization.reconstruction import digitize_image
from src.digitization.segmentation import lead_masks
from src.evaluation.digitization_metrics import build_eval_jobs, evaluate_digitization, trace_vs_signal, EXPECTED_LAYOUT

DIG = cfg["digitization"]; PX = DIG["px_per_mm"]
IDB_ROOT = cfg["datasets"]["ecg_image_db"]["root"]
dev = imgs[imgs.record_id.isin(DIG["dev_records"])].assign(variant=lambda d: d.variant.astype(str))
print("development records:", DIG["dev_records"])
print("their splits:", splits[splits.record_id.isin(DIG["dev_records"])].set_index("record_id").split.to_dict())

def _img_path(rec, var):
    row = dev[(dev.record_id == rec) & (dev.variant.str.zfill(2) == var)].iloc[0]
    return IDB_ROOT / row.rel_path

def _rgb(im):
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB) if im.ndim == 3 else im
""")
viz("Every preprocessing stage on three capture types (render, scan, phone photo)", """
examples = [("D0_000022", "02", "render"), ("D0_000022", "04", "colour scan"), ("D1_000001", "06", "phone photo")]
fig, ax = plt.subplots(len(examples), 5, figsize=(19, 3.3 * len(examples)))
for i, (rec, var, kind) in enumerate(examples):
    raw = _resize_max(load_image(_img_path(rec, var)), WORK_MAX_SIDE)
    final, info = preprocess_image(raw, PX)
    quad = dict(find_paper_quads(raw)).get(info["paper_quad"])
    warped = warp_quad(raw, quad) if quad is not None else raw
    deskew = rotate(warped, info["rotation_deg"])
    flat = normalise_illumination(deskew)
    shown = raw.copy()
    if quad is not None:
        cv2.polylines(shown, [quad.astype(np.int32)], True, (255, 0, 0), 8)
    crop = final[: int(60 * PX), : int(90 * PX)].copy()   # 60 x 90 mm corner with the measured grid drawn over it
    for k in range(0, crop.shape[1], int(round(5 * PX))):
        cv2.line(crop, (k, 0), (k, crop.shape[0]), (255, 160, 0), 1)
    for k in range(0, crop.shape[0], int(round(5 * PX))):
        cv2.line(crop, (0, k), (crop.shape[1], k), (255, 160, 0), 1)
    panels = [(shown, f"original ({kind})\\nboundary: {info['paper_quad']}"), (warped, "perspective corrected"),
              (deskew, f"rotation {info['rotation_deg']:+.1f}°"), (flat, "shadows normalised"),
              (crop, f"grid {info['grid_period_px'] / 5:.2f} px/mm → {PX:g} px/mm\\nstrength {info['grid_strength']:.2f}")]
    for a, (im, t) in zip(ax[i], panels):
        a.imshow(_rgb(im)); a.set_title(f"{rec}_{var}: {t}" if a is ax[i][0] else t, fontsize=8); a.axis("off")
plt.tight_layout(); plt.show()
""", "m3_stages")

# ============================================================ Section 8 (Milestone 3)
md("""
## 8. Lead Detection and Waveform Segmentation

| Step | Module | Method |
|---|---|---|
| Waveform pixels | `segmentation.waveform_mask` | cascade, first stage with ink ≤ 3 % of pixels wins: **colour** (`255 − max(B,G,R)`, Otsu + hysteresis: coloured grids drop out) → **darkest** (second Otsu inside the ink: photos) → **geometry** (thin-line opening: black-and-white scans). Every stage removes solid blobs ≥ 2 mm (redaction boxes, QR codes) and long straight lines (grid, frames) |
| Rows | `layout_detection.detect_rows` | peaks of horizontal ink coverage; a row must be thin and not ruler-straight (rejects frames, edges); rows < 60 % of the longest dropped (header text) |
| Calibration | `layout_detection.find_calibration_pulse` | two equal vertical edges 7–13.5 mm tall with level tops; height in mm = printed gain (mm/mV) |
| Layout | `detect_layout` | row count → `3x4+1`, `3x4`, `6x1`, `12x1`; anything else = **abstain**. Scale check: median row length 250 mm ± 8 % |
| Leads | `lead_detection.detect_leads` | the layout's standard print order (no OCR). `6x1` pages need `page="limb"/"chest"`; without it: `needs_page`, no leads |
| Lead masks | `segmentation.lead_masks` | mask pixels labelled by lead box |
| Waveform | `waveform_tracing.trace_box` | one point per column, the ink run nearest the previous point (skips labels and neighbouring rows); tall strokes emitted end-to-end so QRS peaks keep full height |

Statuses: `ok`; `scale_check` (traces returned but flagged: row length disagrees with the layout); abstentions
`no_grid`, `no_layout`, `needs_page` return no leads. Abstaining is preferred to a confident wrong signal.

Traces are in **paper millimetres**. Conversion to mV and seconds (calibration) is Milestone 4.
""")
viz("Original, waveform mask, lead boxes and lead-specific masks", """
cases = [("D0_000022", "02", None), ("D1_000001", "06", None), ("D2_000001", "l00", "limb")]
fig, ax = plt.subplots(len(cases), 3, figsize=(19, 4.4 * len(cases)))
dig_examples = {}
for i, (rec, var, page) in enumerate(cases):
    res = digitize_image(_img_path(rec, var), PX, page=page, keep_images=True)
    dig_examples[(rec, var)] = res
    im, m = res["image"], res["mask"]
    boxed = im.copy()
    for b in res["leads"]:
        cv2.rectangle(boxed, (b["x0"], b["y"] - int(12 * PX)), (b["x1"], b["y"] + int(12 * PX)), (255, 80, 0), 3)
        cv2.putText(boxed, b["lead"], (b["x0"] + 10, b["y"] - int(8 * PX)), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 80, 0), 4)
    for r in res["layout"]["rows"]:
        if r["pulse"]:
            p = r["pulse"]; cv2.rectangle(boxed, (p["x0"], p["y_top"]), (p["x1"], r["y"]), (0, 160, 0), 4)
    lab = lead_masks(m, res["leads"])
    lut = (np.array([[0, 0, 0]] + [[int(255 * c) for c in plt.cm.tab20(k % 20)[:3]] for k in range(len(res["leads"]))]))
    L = res["layout"]
    ax[i][0].imshow(_rgb(im)); ax[i][0].set_title(f"{rec}_{var}: corrected", fontsize=9)
    ax[i][1].imshow(m, cmap="gray"); ax[i][1].set_title(f"mask (stage: {res['info']['mask_stage']}, ink {100 * res['info']['ink_frac']:.1f} %)", fontsize=9)
    ax[i][2].imshow(_rgb(boxed))
    ax[i][2].imshow(np.dstack([lut[lab], np.where(lab > 0, 255, 0)]).astype(np.uint8))  # lead pixels only
    ax[i][2].set_title(f"layout {L['layout']}, {L['n_rows']} rows, {L['row_length_mm']:.0f} mm; status {res['status']}\\n"
                       "blue = lead boxes, green = calibration pulses, colours = lead masks", fontsize=9)
    for a in ax[i]: a.axis("off")
plt.tight_layout(); plt.show()
""", "m3_masks")
viz("Traced waveforms against the paired WFDB signal (scan, development record)", """
rec, var = "D0_000022", "04"
res = digitize_image(_img_path(rec, var), PX)
truth, meta = load_record(IDB_ROOT / "D0" / rec / rec)
names = [n.upper() for n in meta["lead_names"]]
fig, ax = plt.subplots(3, 1, figsize=(15, 7))
for a, lead in zip(ax, ["II", "V2", "aVR"]):
    b = next(b for b in res["leads"] if b["lead"] == lead and b["row"] < 3)
    speed = (b["x1"] - b["x0"]) / PX / (b["t1_s"] - b["t0_s"])
    m = trace_vs_signal(b["time_mm"], b["amp_mm"], truth[:, names.index(lead.upper())], meta["fs"], b["t0_s"], speed)
    t = b["t0_s"] + b["time_mm"] / speed + m["lag_s"]
    seg = truth[int(b["t0_s"] * meta["fs"]): int(b["t1_s"] * meta["fs"]), names.index(lead.upper())]
    ts = b["t0_s"] + np.arange(len(seg)) / meta["fs"]
    a.plot(ts, (seg - np.median(seg)) * 10, color=PALETTE[1], lw=1.2, label="WFDB signal × 10 mm/mV")
    a.plot(t, b["amp_mm"], color=PALETTE[0], lw=0.9, label="traced from the image")
    a.set_ylabel(f"{lead} (mm)"); a.set_title(f"{lead}: r = {m['r']:.2f}, lag {1000 * m['lag_s']:.0f} ms", fontsize=9, loc="left")
ax[0].legend(loc="upper right", fontsize=8); ax[-1].set_xlabel("time in record (s)")
plt.tight_layout(); plt.show()
""", "m3_trace")
md("""
### 8.1 Evaluation against paired signals

The database has **no segmentation masks or lead boxes**, but every image has its WFDB signal. Each traced lead is
compared with the signal printed in its time window: **Pearson r after linear detrending**, best over a ±0.1 s lag.
r is scale-free, so it tests segmentation, layout and lead identity without calibration (Milestone 4). Paper speed
is taken from the box width, so a wrong grid scale shows up in the layout scale check, not in r.

* Images: all variants of **12 random validation-split records per subset** (`digitization` config, seed 42). The
  development records are excluded. The **test split is not used**.
* `layout_correct`: detected layout = the subset's documented layout (`3x4+1` for D0/D1, `6x1` for D2).
* `lead_identified`: the assigned lead's r is within 0.05 of the best of all 12 leads in the same window. Near-copies
  (II/aVF/III, I/−aVR) often differ by less than tracing noise, so the strict top-1 rate (`lead_top1`) understates
  correct assignments.
""")
code("""
REBUILD_DIGITIZATION = False   # True = re-run on every evaluation image (~6 min on 8 cores); False = cached CSV
jobs = build_eval_jobs(cfg, imgs, splits)
assert set(jobs.split) == {DIG["eval_split"]} and not jobs.record_id.isin(DIG["dev_records"]).any()
ev = evaluate_digitization(cfg, jobs, rebuild=REBUILD_DIGITIZATION)
ev["variant"] = ev["variant"].astype(str).str.zfill(2)
ev_img = ev.drop_duplicates(["record_id", "variant"])
ev_lead = ev[ev.lead.notna() & (ev.status == "ok")]
print(f"{len(ev_img)} images from {ev_img.record_id.nunique()} records; {len(ev_lead):,} traced leads with status ok")
display(ev_img.groupby("subset").agg(images=("variant", "size"), records=("record_id", "nunique")).T)
""")
viz("Outcome per image variant", """
st = pd.crosstab([ev_img.subset, ev_img.variant], ev_img.status, normalize="index").mul(100)
st = st[[c for c in ["ok", "scale_check", "needs_page", "no_layout", "no_grid"] if c in st]]
fig, ax = plt.subplots(figsize=(12, 3.8))
st.plot.bar(stacked=True, ax=ax, width=0.8, color=[PALETTE[0], PALETTE[3], PALETTE[4], PALETTE[7], PALETTE[6]][: st.shape[1]])
ax.set_xticklabels([f"{s} {v}" for s, v in st.index], rotation=60, fontsize=8)
ax.set_ylabel("% of images"); ax.set_xlabel(""); ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.3))
ax.set_title("Digitisation status per variant (validation split)")
plt.show()
tab = ev_img.groupby(["subset", "variant"]).agg(images=("status", "size"), ok_pct=("status", lambda s: 100 * (s == "ok").mean()),
    layout_correct_pct=("layout_correct", lambda s: 100 * s.mean()), mask_stage=("mask_stage", lambda s: s.mode().iat[0]),
    row_mm=("row_length_mm", "median"), pulse_mm=("pulse_height_mm", "median"), rotation=("rotation_deg", lambda s: s.abs().median()))
display(tab.round(1))
""", "m3_status")
viz("Agreement of traced leads with the paired signal", """
order = list(ev_img.groupby(["subset", "variant"]).size().index)
data = [ev_lead[(ev_lead.subset == s) & (ev_lead.variant == v)].r.dropna().values for s, v in order]
fig, ax = plt.subplots(figsize=(12, 3.8))
bp = ax.boxplot([d if len(d) else [np.nan] for d in data], showfliers=False, patch_artist=True, widths=0.6)
for patch in bp["boxes"]: patch.set_facecolor(PALETTE[0]); patch.set_alpha(0.6)
ax.set_xticks(range(1, len(order) + 1), [f"{s} {v}\\n(n={len(d)})" for (s, v), d in zip(order, data)], rotation=60, fontsize=7)
ax.axhline(0.8, color="grey", ls="--", lw=0.8); ax.set_ylim(-0.5, 1.02)
ax.set_ylabel("Pearson r (detrended)"); ax.set_title("Traced lead vs WFDB signal, status-ok images only")
plt.show()
summ = ev_lead.groupby(["subset", "variant"]).agg(leads=("r", "size"), r_median=("r", "median"),
    r_gt_0_8_pct=("r", lambda s: 100 * (s > 0.8).mean()), lead_id_pct=("lead_identified", lambda s: 100 * s.mean()),
    lead_top1_pct=("lead_top1", lambda s: 100 * s.mean()), coverage=("coverage", "median"))
display(summ.round(2))
print(f"All status-ok leads: median r {ev_lead.r.median():.3f}, r > 0.8 in {100 * (ev_lead.r > 0.8).mean():.0f} %, "
      f"lead identified {100 * ev_lead.lead_identified.mean():.0f} % (top-1 {100 * ev_lead.lead_top1.mean():.0f} %)")
""", "m3_r")
viz("Calibration pulse and scale check", """
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
ph = ev_img.pulse_height_mm.dropna()
ax[0].hist(ph, bins=40, range=(6, 14), color=PALETTE[0]); ax[0].axvline(10, color="grey", ls="--")
ax[0].set_xlabel("detected pulse height (mm); printed 10 mm = 1 mV"); ax[0].set_ylabel("images")
ax[0].set_title(f"Pulse found on {100 * ev_img.pulse_height_mm.notna().mean():.0f} % of images")
rl = ev_img.row_length_mm.dropna()
ax[1].hist(rl.clip(150, 320), bins=50, color=PALETTE[1]); ax[1].axvspan(230, 270, color="grey", alpha=0.15)
ax[1].set_xlabel("median row length (mm); shaded = 250 ± 8 % accepted"); ax[1].set_title("Row length (grid scale check)")
plt.tight_layout(); plt.show()
print(f"pulse height median {ph.median():.2f} mm (IQR {ph.quantile(.25):.2f}–{ph.quantile(.75):.2f})")
""", "m3_pulse")
md("""
### 8.2 Known failure modes
Computed above, not assumed. Listed so later milestones do not silently inherit them:

* **Black-and-white scans (05, 13)**: binarisation makes the grid exactly as dark and nearly as thick as the trace;
  the geometry stage cannot separate them, so layout detection abstains.
* **Monitor photos (07)** and **creased / shadowed phone photos (06, 10, 11)**: moiré and paper folds break the grid
  lattice and add dark line fragments; many abstain, and accepted ones have lower r.
* **D2 Schiller pages**: no lead labels can be read without OCR, so the page type must be supplied (here from the file
  name). Their chest page lets large QRS complexes overlap the next row, so tracing can jump rows.
* **Lead identity is positional** (standard print order). A non-standard print order would give wrong lead names
  with high confidence. Only layouts present in the data are supported; others abstain.

### 8.3 Why abstain instead of guessing
A wrong lead name or a grid read at the wrong scale produces a plausible-looking but wrong signal. Downstream
models would then report findings on it. Every abstention is counted above, with its reason.

### 8.4 Learned detection / segmentation (YOLO, U-Net): investigated, not implemented
The ECG-Image-Database ships **images and paired signals only: no pixel masks, no lead bounding boxes**. Training a
U-Net or YOLO would need such annotations. Making them from the signals (rendering synthetic ECGs) would train on
synthetic images rather than real annotations. The classical pipeline above already reaches r ≈ 0.9 on renders, and
its failures are diagnosable. A learned segmenter is justified once real masks exist or a synthetic-to-real study is
designed (Milestone 9, research experiments).
""")

# ============================================================ Section 9 (Milestone 4)
md("""
## 9. ECG Image-to-Signal Reconstruction

`digitize_image` now ends with `src/digitization/calibration.py` and `reconstruction.reconstruct_signal`:

| Step | Method |
|---|---|
| Grid scale | 1 mm / 5 mm grid period from section 7 (page rescaled to 10 px/mm) |
| Paper speed | each row prints a known duration (layout template: 10 s per 3x4+1 row, 5 s per Schiller row), so **s per mm = row duration / measured row length**. Reported speed is snapped to 12.5 / 25 / 50 mm/s only if within 10 %. Cross-check: the calibration pulse width in seconds |
| Voltage calibration | **pulse height − ink line width** (the pulse edge includes the stroke), measured per row. No pulse → standard 10 mm/mV scaled by the page-scale error and **flagged `assumed`**, never silently |
| Pixel → time / voltage | t = box start + time_mm × s/mm of its row; mV = amp_mm / (mm/mV of its row). Measuring both on the same rescaled page cancels grid-scale error (a photo read 4 % too coarse has 4 % taller pulses and 4 % longer rows) |
| Individual leads | each box → samples on the record's time grid; output `[10 s × fs, 12]` mV, **NaN where a lead was not printed** (3x4: 2.5 s per lead; II also 10 s rhythm). "−aVR" is inverted back |
| Missing segments | columns with no trace ink are bridged by linear interpolation and measured |
| Continuity check | a lead is **valid** only if its longest gap ≤ 40 ms (a longer gap could hide a QRS) and ≤ 10 % of it is missing; invalid leads stay NaN |

**Reference comparison** (`src/evaluation/reconstruction_metrics.py`), per lead box against the same lead of the paired
WFDB record, on the box's core (0.2 s trimmed at each end), both linearly detrended (paper has no DC level):

| Metric | Meaning |
|---|---|
| temporal alignment error (`lag_ms`) | shift of the reference (±200 ms) that best matches; MAE, RMSE, r, SNR use that shift |
| MAE, RMSE (mV) | sample error |
| Pearson r | shape agreement |
| SNR (dB) | 10·log10(reference power / error power) |
| amplitude error (mV) | reconstructed − reference peak-to-peak |
| DTW (mV) | mean absolute error along the dynamic-time-warping path (100 Hz, ±0.1 s band), unshifted: tolerant of small local timing errors |

Same images as section 8.1 (validation split, development records excluded, **no test images**).
""")
code("""
from src.digitization.reconstruction import box_to_signal, MAX_GAP_S, MAX_GAP_FRACTION
from src.evaluation.reconstruction_metrics import compare_leads
REC_METRICS = {"rec_r": "Pearson r", "rec_mae_mv": "MAE (mV)", "rec_rmse_mv": "RMSE (mV)", "rec_snr_db": "SNR (dB)",
               "rec_amp_error_mv": "amplitude error (mV)", "rec_lag_ms": "alignment error (ms)", "rec_dtw_mv": "DTW (mV)"}
ev_lead["rec_valid"] = ev_lead.rec_valid.astype(bool)
ev_valid = ev_lead[ev_lead.rec_valid]
print(f"status-ok leads: {len(ev_lead):,}; pass the continuity check: {len(ev_valid):,} ({100 * len(ev_valid) / len(ev_lead):.0f} %)")
""")
viz("Calibration measured on the page", """
fig, ax = plt.subplots(1, 3, figsize=(16, 3.4))
pw = ev_img.dropna(subset=["cal_pulse_width_s"])
for k, (sub, g) in enumerate(pw.groupby("subset")):
    ax[0].hist(g.cal_pulse_width_s, bins=30, range=(0.05, 0.3), alpha=0.7, color=PALETTE[k], label=f"{sub} (n={len(g)})")
ax[0].axvline(0.2, color="grey", ls="--"); ax[0].legend(fontsize=8)
ax[0].set_xlabel("pulse width (s) at the measured paper speed"); ax[0].set_ylabel("images"); ax[0].set_title("Time-scale cross-check")
g = ev_lead.drop_duplicates(["record_id", "variant", "row"])
for k, (src, gg) in enumerate(g.groupby("gain_source")):
    ax[1].hist(gg.mm_per_mv, bins=40, range=(7, 13), alpha=0.7, color=PALETTE[k], label=f"{src} (rows={len(gg)})")
ax[1].axvline(10, color="grey", ls="--"); ax[1].legend(fontsize=8)
ax[1].set_xlabel("mm per mV used (on the rescaled page)"); ax[1].set_title("Voltage calibration per row")
ax[2].hist(ev_img.cal_line_mm.dropna(), bins=20, color=PALETTE[2]); ax[2].set_xlabel("ink line width (mm)")
ax[2].set_title("Measured trace line width")
plt.tight_layout(); plt.show()
cal_tab = ev_img.assign(speed=ev_img.cal_paper_speed_mm_s.fillna(-1), gain=ev_img.cal_gain_mm_per_mv.fillna(-1)).groupby(
    ["subset", "speed", "gain", "cal_gain_source"], dropna=False).size().rename("images").reset_index()
display(cal_tab.replace(-1, "not standard / none"))
""", "m4_cal")
viz("Original (WFDB) versus reconstructed 12-lead ECG: colour scan, development record", """
rec, var = "D0_000022", "04"
truth, meta = load_record(IDB_ROOT / "D0" / rec / rec)
res = digitize_image(_img_path(rec, var), PX, fs=meta["fs"])
sigr, t = res["signal"], np.arange(len(res["signal"])) / meta["fs"]
ref = truth[:, [[n.upper() for n in meta["lead_names"]].index(l.upper()) for l in STANDARD_LEADS]]  # reference in standard order
fig, ax = plt.subplots(6, 2, figsize=(16, 12), sharex=True)
for j, lead in enumerate(STANDARD_LEADS):
    a = ax[j % 6][j // 6]
    ok = np.isfinite(sigr[:, j])
    a.plot(t, ref[:, j] - np.median(ref[ok, j]) if ok.any() else ref[:, j], color="0.6", lw=0.8, label="WFDB reference")
    a.plot(t, sigr[:, j], color=PALETTE[0], lw=1.0, label="reconstructed from image")
    a.set_ylabel(f"{lead} (mV)", fontsize=8)
ax[0][0].legend(fontsize=7, loc="upper right"); ax[-1][0].set_xlabel("time (s)"); ax[-1][1].set_xlabel("time (s)")
cal = res["calibration"]
fig.suptitle(f"{rec}_{var}: {cal['paper_speed_mm_s']} mm/s, {cal['gain_mm_per_mv']} mm/mV ({cal['gain_source']}), "
             f"pulse {cal['pulse_width_s']:.3f} s; II also printed as the 10 s rhythm strip", fontsize=10)
plt.tight_layout(); plt.show()
rows = []
for b in res["leads"]:
    seg = box_to_signal(b, cal["rows"][b["row"]], meta["fs"])
    rows.append({"lead": b["lead"], "window_s": f"{b['t0_s']}-{b['t1_s']}", "valid": seg["valid"],
                 **compare_leads(seg["values"], ref[:, STANDARD_LEADS.index(b["lead"])], meta["fs"], seg["i0"])})
display(pd.DataFrame(rows).round(3))
""", "m4_example")
viz("Reconstruction error per image variant (valid leads of status-ok images)", """
order = list(ev_img.groupby(["subset", "variant"]).size().index)
labels = [f"{s} {v}" for s, v in order]
fig, ax = plt.subplots(2, 2, figsize=(16, 7), sharex=True)
for a, (col, title, ref) in zip(ax.ravel(), [("rec_r", "Pearson r", 0.8), ("rec_mae_mv", "MAE (mV)", None),
                                            ("rec_amp_error_mv", "amplitude error (mV)", 0), ("rec_lag_ms", "|alignment error| (ms)", 40)]):
    data = [ev_valid[(ev_valid.subset == s) & (ev_valid.variant == v)][col].dropna().abs().values if col == "rec_lag_ms"
            else ev_valid[(ev_valid.subset == s) & (ev_valid.variant == v)][col].dropna().values for s, v in order]
    bp = a.boxplot([d if len(d) else [np.nan] for d in data], showfliers=False, patch_artist=True, widths=0.6)
    for patch in bp["boxes"]: patch.set_facecolor(PALETTE[0]); patch.set_alpha(0.6)
    if ref is not None: a.axhline(ref, color="grey", ls="--", lw=0.8)
    a.set_title(title, fontsize=10)
for a in ax[1]: a.set_xticks(range(1, len(labels) + 1), labels, rotation=70, fontsize=7)
plt.tight_layout(); plt.show()
summ = ev_valid.groupby(["subset", "variant"]).agg(leads=("rec_r", "size"), **{
    k: (k, (lambda s: s.abs().median()) if k == "rec_lag_ms" else "median") for k in REC_METRICS}).rename(columns=REC_METRICS)
summ = summ.join(ev_lead.groupby(["subset", "variant"]).rec_valid.mean().mul(100).rename("valid_%"))
display(summ.round(3))
print("All valid leads (median):", {v: round(ev_valid[k].abs().median() if k == "rec_lag_ms" else ev_valid[k].median(), 3)
                                     for k, v in REC_METRICS.items()})
""", "m4_metrics")
viz("Does the continuity check separate good from bad reconstructions?", """
fig, ax = plt.subplots(1, 2, figsize=(13, 3.4))
for k, (flag, g) in enumerate(ev_lead.groupby("rec_valid")):
    ax[0].hist(g.rec_r.dropna(), bins=40, range=(-0.5, 1), alpha=0.65, color=PALETTE[0] if flag else PALETTE[7],
               label=f"{'valid' if flag else 'rejected'} (n={len(g)}, median r {g.rec_r.median():.2f})")
ax[0].set_xlabel("Pearson r of the reconstructed lead"); ax[0].set_ylabel("leads"); ax[0].legend(fontsize=8)
ax[1].hist(ev_lead.rec_max_gap_s.clip(0, 0.5) * 1000, bins=50, color=PALETTE[1]); ax[1].axvline(MAX_GAP_S * 1000, color="grey", ls="--")
ax[1].set_xlabel("longest missing segment (ms, clipped at 500)"); ax[1].set_title("Missing waveform segments")
plt.tight_layout(); plt.show()
display(ev_lead.groupby("rec_valid").agg(leads=("rec_r", "size"), r_median=("rec_r", "median"),
        r_gt_0_8_pct=("rec_r", lambda s: 100 * (s > 0.8).mean()), mae_median=("rec_mae_mv", "median")).round(3))
""", "m4_valid")
md("""
### 9.1 Interpretation and limitations
* **What these numbers are:** waveform agreement on the validation sample (36 records, 21 capture variants), not
  diagnostic accuracy. Whether a classifier gives the same answer on reconstructed signals is Experiment B
  (Milestone 9).
* **Time origin:** every box's start is placed proportionally along its row. Scanners and phone cameras stretch the
  page non-uniformly, so a box can be shifted by tens of ms (median |alignment error| above). Intervals measured on
  reconstructed signals (PR, QT) inherit this; per-box alignment marks would be needed to fix it.
* **No DC level and no wander:** a printout has no absolute zero; both signals are detrended before comparison, and the
  reconstruction's baseline is its median. Baseline wander slower than a 2.5 s window cannot be judged.
* **D2 (Schiller):** limb pages print no calibration pulse at the row start, so gain is the **assumed** 10 mm/mV
  (flagged). The few D2 pulses found are 0.1 s wide (Schiller format), so the 0.2 s cross-check does not apply to D2.
  Overlapping rows on D2 pages are the main source of rejected leads.
* **Rejected leads are not repaired:** they stay NaN, and the downstream model must handle missing leads instead of
  receiving an invented waveform.
""")

# ============================================================ Section 10
md("""
## 10. ECG Feature Extraction

`src/features/ecg_measurements.py`, `extract_features(signal, fs)`: one cleaned record (`clean_ecg`, 500 Hz, mV) →
clinical measurements, plus `flags` naming every measurement that could not be made reliably.

| Measurement | Method |
|---|---|
| Heart rate, RR mean / SDNN / RMSSD | R peaks on lead II (NeuroKit2 `ecg_peaks`) |
| QRS duration | **global**: 12-lead median beat; summed absolute slope of all leads falls below 15 % of its QRS peak and stays there for 20 ms |
| PR, QT, P-wave duration | P onset/offset and T offset from NeuroKit2 DWT delineation on lead II (per beat), measured to the global QRS onset; median over beats |
| QTc | Bazett and Fridericia, from the median RR |
| P, QRS, ST, T characteristics | per-lead median beat against the PR-segment baseline: R and S amplitude, ST level at J + 60 ms, T-wave peak (signed), P amplitude in II |
| QRS morphology | frontal axis (net QRS in I and aVF), Sokolow-Lyon (S V1 + max R V5/V6), Cornell (R aVL + S V3) |

**Reliability rules (nothing is filled in):** an interval is reported only if ≥ 3 beats, and at least half of all
beats, give a value in a physiological range (PR 80–400, QRS 40–200, QT 200–650, P 40–200 ms). Otherwise it is NaN and
listed in `flags`. Records with fewer than 4 detected beats, no QRS boundaries or inconsistent beats
(median beat-to-template r < 0.8) are flagged. PR, P duration and P amplitude are reported only if the median beat
shows a P wave (|P| ≥ 0.05 mV in II) **and** the PR is consistent beat to beat (interquartile range ≤ 60 ms);
otherwise the record is flagged `no_consistent_p_wave`.

**How the two thresholds were chosen** (training-split sample only: 300 NORM, 150 CRBBB, 100 CLBBB, 200 AFIB,
150 1AVB records):

| QRS slope threshold | NORM median QRS | CRBBB median | CRBBB ≥ 120 ms | NORM ≥ 120 ms |
|---|---|---|---|---|
| 15 % (first version) | 70 ms | 114 ms | 40 % | 0 % |
| 10 % | 78 ms | 134 ms | 77 % | 0 % |
| **5 % (used)** | **90 ms** | **150 ms** | **92 %** | **0 %** |

| P-wave rule | PR reported: NORM | AFIB (should be ~0) | 1AVB |
|---|---|---|---|
| none (DWT alone) | 100 % | 94 % | 93 % |
| PR spread ≤ 60 ms | 97 % | 41 % | 88 % |
| **PR spread ≤ 60 ms and \\|P\\| ≥ 0.05 mV (used)** | **92 %** | **7 %** | **81 %** |

Without the rule, the DWT delineator "finds" a P wave in almost every atrial-fibrillation record: an invented value.
The remaining 7 % are a known residual error.

**Limitations:**
* P and T boundaries come from one lead, and DWT delineation is the least reliable step.
* Paced rhythms, atrial fibrillation (no P waves) and bundle-branch morphologies are not special-cased.
* No reference measurements are available locally (PTB-XL+ is not in the data folder), so validity is checked
  indirectly below: measurements should separate the PTB-XL statements that are *defined* by them.
""")
code("""
from src.features.ecg_measurements import build_ptbxl_features
from src.data.signal_cache import build_ptbxl_cache
REBUILD_FEATURES = False   # True = re-measure every record (about 20-30 min on 4 cores); False = cached table
sig_cache, cache_idx = build_ptbxl_cache(cfg, splits, pd.read_csv(META / "excluded_records.csv"))
feats = build_ptbxl_features(cfg, cache_idx, rebuild=REBUILD_FEATURES)
MEAS = ["hr_bpm", "rr_sdnn_ms", "pr_ms", "p_dur_ms", "qrs_ms", "qt_ms", "qtc_bazett_ms", "qrs_axis_deg",
        "sokolow_lyon_mv", "cornell_mv", "st_V2_mv", "t_V5_mv", "p_amp_ii_mv"]
print(f"{len(feats):,} PTB-XL records measured (every modelling record, all splits; no fitting involved)")
display(feats[MEAS].describe(percentiles=[.05, .5, .95]).T[["count", "5%", "50%", "95%"]].round(2))
""")
viz("Measurement availability and reliability flags", """
fig, ax = plt.subplots(1, 2, figsize=(15, 3.6))
avail = feats[MEAS].notna().mean().mul(100).sort_values()
ax[0].barh(avail.index, avail.values, color=PALETTE[0]); ax[0].set_xlim(0, 100); ax[0].set_title("records with a reliable value (%)")
for i, v in enumerate(avail.values):
    ax[0].text(v + 1, i, f"{v:.1f}", va="center", fontsize=7)
fl = feats["flags"].fillna("").str.split(";").explode().loc[lambda s: s != ""].value_counts()
ax[1].barh(fl.index[::-1], fl.values[::-1] / len(feats) * 100, color=PALETTE[1]); ax[1].set_title("flags (% of records)")
plt.tight_layout(); plt.show()
print(f"records with no flag: {(feats["flags"].fillna('') == '').mean():.1%}")
""", "m10_reliability")
viz("Indirect validity: measurements against the PTB-XL statements they define", """
from sklearn.metrics import roc_auc_score
codes = ptb.loc[feats.ecg_id, "scp_codes"].values
has = lambda c: np.array([c in d for d in codes])
norm = has("NORM")
checks = [("qrs_ms", ["CRBBB", "CLBBB", "IVCD"], "QRS duration (ms)"), ("pr_ms", ["1AVB"], "PR interval (ms)"),
          ("qtc_bazett_ms", ["LNGQT"], "QTc Bazett (ms)"), ("sokolow_lyon_mv", ["LVH"], "Sokolow-Lyon (mV)")]
fig, ax = plt.subplots(1, 5, figsize=(20, 3.6))
rows = []
for a, (col, stmts, label) in zip(ax, checks):
    groups = {"NORM": norm, **{s: has(s) for s in stmts}}
    data = [feats.loc[m, col].dropna() for m in groups.values()]
    a.boxplot(data, showfliers=False); a.set_xticks(range(1, len(groups) + 1), [f"{g}\\nn={len(d):,}" for g, d in zip(groups, data)])
    a.set_title(label)
    for s in stmts:
        m = (norm | has(s)) & ~(norm & has(s)) & feats[col].notna().values
        rows.append({"measurement": col, "statement": s, "median NORM": feats.loc[norm, col].median(), "median statement": feats.loc[has(s), col].median(),
                     "AUC statement vs NORM": roc_auc_score(has(s)[m], feats.loc[m, col])})
axis_grp = ptb.loc[feats.ecg_id, "heart_axis"].values
order = [g for g in ["ALAD", "LAD", "MID", "RAD", "ARAD"] if (axis_grp == g).sum() >= 30]
ax[4].boxplot([feats.qrs_axis_deg[axis_grp == g].dropna() for g in order], showfliers=False)
ax[4].set_xticks(range(1, len(order) + 1), order); ax[4].set_title("QRS axis (deg) by PTB-XL heart_axis")
plt.tight_layout(); plt.show()
display(pd.DataFrame(rows).round(3))
""", "m10_validity")

# ============================================================ Section 11 (Milestone 5)
md("""
## 11. Deep Learning Model Development (Experiment A: original signals)

**Task:** five independent yes/no outputs (NORM, MI, STTC, CD, HYP), sigmoid per output, so one ECG can carry several
findings. **Data:** PTB-XL records with at least one superclass label. Every record goes through `clean_ecg`
(0.5–40 Hz band-pass) at `model.input_fs` = 100 Hz. The signal holds nothing above 40 Hz, so 100 Hz (Nyquist 50 Hz)
loses no information and makes CPU training five times faster. Amplitudes are normalised with the training-split lead
statistics (section 6.4). Train = folds 1–8, validation = fold 9, test = fold 10 (untouched until section 13).

| | 1D CNN (`src/models/cnn.py`) | 1D ResNet (`src/models/resnet.py`) | ECG Transformer (`src/models/transformer.py`) |
|---|---|---|---|
| Input → output | `[batch, 12, 1000]` → `[batch, 5]` logits | same | same |
| Body | 4 × (conv k7 → BN → ReLU → max-pool 2) | stem conv k15/2, 4 residual stages (2 convs k7 each, stride 2, widths w, w, 2w, 2w → 4w) | conv patch embedding: 0.1 s patches → 100 tokens, learned positions, pre-norm encoder (GELU) |
| Pooling | global mean ‖ max | global mean ‖ max | token mean |
| Tuned | width, dropout | width, dropout | dim, depth, dropout |

**Training** (`src/models/train.py`):
* optimiser AdamW
* LR halved when validation macro ROC-AUC stalls for 2 epochs
* early stopping after `model.patience` epochs without improvement (max `model.max_epochs`)
* best-epoch checkpoint saved with its configuration
* fixed seeds

**Class imbalance:** the tuner chooses between plain BCE, BCE with `pos_weight` = negatives/positives per class
(training split), and focal loss (γ = 2). No resampling or SMOTE: interpolating raw ECGs creates non-physiological
waveforms.

**Reproduce:** `python scripts/train_models.py` (CPU, about 2–3 h for all three). The notebook loads the saved
checkpoints unless `REBUILD_MODELS = True`.
""")
code("""
import subprocess, warnings, torch
warnings.filterwarnings("ignore", message="IProgress not found")  # tqdm notice on optuna import
import optuna, mlflow
from src.data.signal_cache import build_ptbxl_cache, load_model_splits
from src.models.train import build_model, predict_logits, SEARCH_SPACE
from src.models.predict import load_model, predict_proba
from src.evaluation.metrics import (evaluate_multilabel_model, optimise_thresholds, calibration_bins, error_analysis)
from sklearn.metrics import roc_curve, precision_recall_curve
optuna.logging.set_verbosity(optuna.logging.WARNING)

MC = cfg["model"]; ARCHS = MC["architectures"]; ART = cfg["paths"]["artifacts_dir"]; MODEL_DIR = ART / "models"
ARCH_COLORS = dict(zip(ARCHS, [PALETTE[0], PALETTE[1], PALETTE[6]]))
REBUILD_MODELS = False   # True = re-run tuning + training (about 2-3 h on CPU); False = load checkpoints
if REBUILD_MODELS or not all((MODEL_DIR / a / "best.pt").exists() for a in ARCHS):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_models.py")], check=True)
sig_cache, cache_idx = build_ptbxl_cache(cfg, splits, pd.read_csv(META / "excluded_records.csv"))
print("PTB-XL model inputs:", sig_cache.shape, f"({MC['input_fs']} Hz, mV)")
display(cache_idx.assign(used=cache_idx.row >= 0, reason=cache_idx.unused_reason.fillna("used"))
        .groupby(["reason", "split"], dropna=False).size().unstack(fill_value=0))
ckpt = {a: load_model(MODEL_DIR / a / "best.pt") for a in ARCHS}
arch_tab = pd.DataFrame([{"model": a, "parameters": sum(p.numel() for p in m.parameters()),
                          "input": "[b, 12, 1000]", "output": str(list(m(torch.zeros(1, 12, 1000)).shape)),
                          **{k: (round(v, 5) if isinstance(v, float) else v) for k, v in c["params"].items()},
                          "best_epoch": c["best_epoch"], "epochs_run": len(c["history"]),
                          "val_macro_roc_auc": round(c["val_macro_auc"], 4)} for a, (m, c) in ckpt.items()]).set_index("model")
display(arch_tab)
""")
viz("Training and validation curves", """
fig, ax = plt.subplots(1, 3, figsize=(17, 3.6))
for a, (m, c) in ckpt.items():
    h = pd.DataFrame(c["history"])
    ax[0].plot(h.epoch, h.train_loss, color=ARCH_COLORS[a], label=f"{a} train"); ax[0].plot(h.epoch, h.val_loss, "--", color=ARCH_COLORS[a], label=f"{a} val")
    ax[1].plot(h.epoch, h.val_macro_auc, color=ARCH_COLORS[a], marker="o", ms=3, label=a)
    ax[1].axvline(c["best_epoch"], color=ARCH_COLORS[a], lw=0.8, ls=":")
    ax[2].plot(h.epoch, h.lr, color=ARCH_COLORS[a], label=a)
ax[0].set_title("loss (each model's own loss function)"); ax[0].set_xlabel("epoch"); ax[0].legend(fontsize=7, ncol=3)
ax[1].set_title("validation macro ROC-AUC (dotted = checkpoint)"); ax[1].set_xlabel("epoch"); ax[1].legend(fontsize=8)
ax[2].set_title("learning rate"); ax[2].set_yscale("log"); ax[2].set_xlabel("epoch")
plt.tight_layout(); plt.show()
""", "m5_curves")

# ============================================================ Section 12 (Milestone 5)
md("""
## 12. Model Optimisation

* **Hyperparameter tuning:** Optuna TPE, `model.tuning.n_trials` trials per architecture. Each trial trains for
  `epochs_per_trial` epochs on a random half of the training split and is scored on the **full validation split**.
  Median pruning stops trials that fall behind. The best configuration is then retrained on the whole training split.
  This is a small search, sized for a CPU; its limits are discussed below.
* **Experiment tracking:** every trial and final run is logged to MLflow (`artifacts/mlflow/mlflow.db`; view with
  `mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db`). The Optuna studies are in
  `artifacts/optuna/optuna.db`.
* **Model selection:** highest validation macro ROC-AUC (threshold-free, so it does not depend on the next step).
* **Class thresholds:** per class, the threshold maximising validation F1. It is fixed before the test split is opened.
""")
viz("Hyperparameter search (Optuna)", """
storage = "sqlite:///" + (ART / "optuna" / "optuna.db").as_posix()
trials = pd.concat([optuna.load_study(study_name=f"tune-{a}", storage=storage).trials_dataframe().assign(model=a) for a in ARCHS])
trials["state"] = trials.state.astype(str)
fig, ax = plt.subplots(figsize=(10, 3.4))
for a, g in trials.groupby("model", sort=False):
    done = g[g.state == "COMPLETE"]; pr = g[g.state == "PRUNED"]
    ax.scatter(done.number, done.value, color=ARCH_COLORS[a], label=f"{a} complete", s=40)
    ax.scatter(pr.number, pr.value, color=ARCH_COLORS[a], marker="x", label=f"{a} pruned", s=40)
ax.set_xlabel("trial"); ax.set_ylabel("validation macro ROC-AUC (short run)"); ax.legend(fontsize=7, ncol=3)
ax.set_title("Optuna trials per architecture"); plt.show()
pcols = [c for c in trials.columns if c.startswith("params_")]
display(trials[["model", "number", "state", "value", *pcols]].rename(columns=lambda c: c.replace("params_", "")).round(5))
""", "m5_tuning")
code("""
mlflow.set_tracking_uri("sqlite:///" + (ART / "mlflow" / "mlflow.db").as_posix())
runs = mlflow.search_runs(experiment_names=["cardiolens-m5"])
print(f"MLflow: {len(runs)} tracked runs in experiment cardiolens-m5")
final = runs[runs["tags.mlflow.runName"].isin(ARCHS) & runs["params.checkpoint"].notna()]
display(final[["tags.mlflow.runName", "metrics.best_val_macro_auc", "metrics.best_epoch", "params.n_params", "params.loss",
               "params.lr", "params.checkpoint"]].rename(columns=lambda c: c.split(".", 1)[-1]).round(4)
        .assign(checkpoint=lambda d: d.checkpoint.map(lambda c: Path(c).relative_to(ROOT).as_posix())))
print("Checkpoints:", {a: f"{(MODEL_DIR / a / 'best.pt').stat().st_size / 1e6:.1f} MB" for a in ARCHS})
""")
viz("Validation comparison and model selection", """
val = {a: np.load(MODEL_DIR / a / "preds_val.npz") for a in ARCHS}
y_val = val[ARCHS[0]]["y"]
assert all((v["y"] == y_val).all() for v in val.values())
thresholds = {a: optimise_thresholds(y_val, v["p"]) for a, v in val.items()}
val_rows, val_class = [], []
for a, v in val.items():
    for name, th in [("0.5", 0.5), ("val-optimised", thresholds[a])]:
        t, o = evaluate_multilabel_model(y_val, v["p"], th)
        val_rows.append({"model": a, "thresholds": name, **o})
        val_class.append(t.assign(model=a, thresholds=name))
val_tab = pd.DataFrame(val_rows).set_index(["model", "thresholds"])
SELECTED = val_tab.xs("0.5", level="thresholds").macro_roc_auc.idxmax()
fig, ax = plt.subplots(1, 2, figsize=(14, 3.4))
vc = pd.concat(val_class).reset_index()
pv = vc[vc.thresholds == "0.5"].pivot(index="class", columns="model", values="roc_auc").loc[SUPERCLASSES, ARCHS]
pv.plot.bar(ax=ax[0], color=[ARCH_COLORS[a] for a in ARCHS], rot=0, width=0.8); ax[0].set_ylim(0.75, 1); ax[0].set_title("validation ROC-AUC per class")
pf = vc[vc.thresholds == "val-optimised"].pivot(index="class", columns="model", values="f1").loc[SUPERCLASSES, ARCHS]
pf.plot.bar(ax=ax[1], color=[ARCH_COLORS[a] for a in ARCHS], rot=0, width=0.8, legend=False); ax[1].set_ylim(0.3, 1); ax[1].set_title("validation F1 per class (optimised thresholds)")
plt.tight_layout(); plt.show()
display(val_tab.round(4))
print("Selected model (highest validation macro ROC-AUC):", SELECTED)
display(pd.DataFrame(thresholds, index=SUPERCLASSES).T.rename_axis("val-optimised thresholds"))
""", "m5_compare")
viz("Threshold analysis on validation (selected model)", """
pv_sel = val[SELECTED]["p"]
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
fig, ax = plt.subplots(1, 5, figsize=(19, 3.2), sharey=True)
for k, c in enumerate(SUPERCLASSES):
    yk = y_val[:, k] == 1
    sens = [((pv_sel[:, k] >= t) & yk).sum() / yk.sum() for t in grid]
    spec = [((pv_sel[:, k] < t) & ~yk).sum() / (~yk).sum() for t in grid]
    f1 = [evaluate_multilabel_model(y_val[:, [k]], pv_sel[:, [k]], t, [c])[0].f1.iat[0] for t in grid]
    ax[k].plot(grid, sens, label="sensitivity", color=PALETTE[0]); ax[k].plot(grid, spec, label="specificity", color=PALETTE[2])
    ax[k].plot(grid, f1, label="F1", color=PALETTE[1]); ax[k].axvline(thresholds[SELECTED][k], color="grey", ls="--")
    ax[k].axvline(0.5, color="grey", ls=":"); ax[k].set_title(f"{c}: chosen {thresholds[SELECTED][k]:.2f}"); ax[k].set_xlabel("threshold")
ax[0].legend(fontsize=7); plt.tight_layout(); plt.show()
""", "m5_thresholds")
md("""
### 12.4 Improvement round: measured features and ensembles

After Milestone 5, the section 10 measurements (plus age and sex) were tested as a way to improve on the CNN. All
candidates are fitted on the training split and compared on **validation only** (`scripts/train_hybrid.py`):

| Candidate | What it is |
|---|---|
| `cnn` | the Milestone 5 selected model |
| `ensemble` | mean probability of CNN, ResNet and Transformer (no training) |
| `features` | gradient-boosted trees (one per class) on the measurements + age + sex; unreliable values stay missing |
| `cnn+features`, `ensemble+features` | weighted mean of the deep model and `features`; the weight is chosen on validation |
| `hybrid` | gradient-boosted trees on the CNN's penultimate representation + measurements + age + sex |

The trees stop early on a hold-out of the *training* data. `hybrid` learns from CNN representations of records the CNN
was trained on, which look more certain than on new records, so it may under-use the measurements. The blends avoid
that: `features` is trained independently of the CNN.
""")
code("""
import json
from src.models.hybrid import tabular, embeddings, candidate_proba
HYB_DIR = MODEL_DIR / "hybrid"
if REBUILD_MODELS or not (HYB_DIR / "summary.json").exists():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_hybrid.py")], check=True)
hyb_summary = json.loads((HYB_DIR / "summary.json").read_text())
hyb_val = np.load(HYB_DIR / "preds_val.npz")
assert (hyb_val["y"] == y_val).all()
CANDS = list(hyb_summary["val_macro_auc"])
SELECTED_2 = hyb_summary["selected"]
thresholds_2 = {k: optimise_thresholds(y_val, hyb_val[k]) for k in CANDS}
print("blend weight of the deep model (chosen on validation):", hyb_summary["blend_weight_deep"])
print("selected on validation:", SELECTED_2)
mlflow.set_tracking_uri("sqlite:///" + (ART / "mlflow" / "mlflow.db").as_posix())
imp_runs = mlflow.search_runs(experiment_names=["cardiolens-m5-improvement"])
display(imp_runs[["tags.mlflow.runName", "params.blend_weight_deep", "params.selected", "metrics.val_macro_roc_auc",
                  "metrics.val_macro_f1", "params.components"]].rename(columns=lambda c: c.split(".", 1)[-1])
        .sort_values("val_macro_roc_auc", ascending=False).round(4))
""")
viz("Improvement round on validation", """
rows, per_cls = [], {}
for k in CANDS:
    t, o = evaluate_multilabel_model(y_val, hyb_val[k], thresholds_2[k])
    rows.append({"candidate": k, **o}); per_cls[k] = t.roc_auc
imp_tab = pd.DataFrame(rows).set_index("candidate").sort_values("macro_roc_auc", ascending=False)
fig, ax = plt.subplots(1, 2, figsize=(15, 3.6))
ax[0].barh(imp_tab.index[::-1], imp_tab.macro_roc_auc[::-1], color=[PALETTE[1] if k == SELECTED_2 else PALETTE[0] for k in imp_tab.index[::-1]])
ax[0].set_xlim(imp_tab.macro_roc_auc.min() - 0.02, imp_tab.macro_roc_auc.max() + 0.005); ax[0].set_title("validation macro ROC-AUC")
for i, v in enumerate(imp_tab.macro_roc_auc[::-1]):
    ax[0].text(v, i, f" {v:.4f}", va="center", fontsize=7)
delta = pd.DataFrame(per_cls).sub(per_cls["cnn"], axis=0).drop(columns="cnn").loc[SUPERCLASSES]
delta.plot.bar(ax=ax[1], rot=0, width=0.8); ax[1].axhline(0, color="grey", lw=0.8); ax[1].set_title("per-class ROC-AUC minus CNN (validation)")
plt.tight_layout(); plt.show()
display(imp_tab.round(4))
""", "m12_improve")

# ============================================================ Section 13 (Milestone 5)
md("""
## 13. Model Evaluation (held-out PTB-XL test fold)

Everything above (architecture choice, hyperparameters, epochs, thresholds) was decided on the validation split.
The test fold (10) is opened **here, once**, for all three models with their validation thresholds. The selected
model is analysed in detail. Each class is evaluated on its own. External datasets (Chapman-Shaoxing, the image
database) are Milestone 9.

⚠️ These are classification metrics against PTB-XL report labels. They do not establish clinical validity, and a
negative output does not rule out cardiac disease.
""")
code("""
test = load_model_splits(cfg, ("test",))
y_test = test["y_test"]
p_test = {}
for a, (m, c) in ckpt.items():
    p_test[a] = 1 / (1 + np.exp(-predict_logits(m, test["x_test"])))
    np.savez(MODEL_DIR / a / "preds_test.npz", ecg_id=test["ids_test"], y=y_test, p=p_test[a])
rows = []
for a in ARCHS:
    for name, th in [("0.5", 0.5), ("val-optimised", thresholds[a])]:
        rows.append({"model": a, "thresholds": name, **evaluate_multilabel_model(y_test, p_test[a], th)[1]})
test_tab = pd.DataFrame(rows).set_index(["model", "thresholds"])
print(f"test records: {len(y_test):,}; selected on validation: {SELECTED}")
display(test_tab.round(4))
cls_tab, overall = evaluate_multilabel_model(y_test, p_test[SELECTED], thresholds[SELECTED])
print(f"{SELECTED}, test, validation thresholds:")
display(cls_tab[["threshold", "n_pos", "prevalence", "sensitivity", "specificity", "precision", "recall", "f1",
                 "roc_auc", "pr_auc", "brier", "ece"]].round(3))
""")
viz("Class-wise confusion matrices (selected model, test, validation thresholds)", """
fig, ax = plt.subplots(1, 5, figsize=(18, 3.2))
for a, (c, r) in zip(ax, cls_tab.iterrows()):
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    a.imshow(cm, cmap=SEQ_CMAP)
    for (i, j), v in np.ndenumerate(cm):
        a.text(j, i, f"{int(v):,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=10)
    a.set_xticks([0, 1], ["pred no", "pred yes"]); a.set_yticks([0, 1], ["true no", "true yes"])
    a.set_title(f"{c}  sens {r.sensitivity:.2f}  spec {r.specificity:.2f}", fontsize=9)
plt.tight_layout(); plt.show()
""", "m5_confusion")
viz("ROC and precision-recall curves (test)", """
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for k, c in enumerate(SUPERCLASSES):
    fpr, tpr, _ = roc_curve(y_test[:, k], p_test[SELECTED][:, k]); pr, rc, _ = precision_recall_curve(y_test[:, k], p_test[SELECTED][:, k])
    ax[0].plot(fpr, tpr, color=CLASS_COLORS[c], label=f"{c} AUC {cls_tab.roc_auc[c]:.3f}")
    ax[1].plot(rc, pr, color=CLASS_COLORS[c], label=f"{c} AP {cls_tab.pr_auc[c]:.3f} (prev {cls_tab.prevalence[c]:.2f})")
    ax[0].scatter(1 - cls_tab.specificity[c], cls_tab.sensitivity[c], color=CLASS_COLORS[c], edgecolor="black", zorder=3)
ax[0].plot([0, 1], [0, 1], color="grey", ls=":"); ax[0].set_xlabel("1 − specificity"); ax[0].set_ylabel("sensitivity")
ax[0].set_title(f"ROC ({SELECTED}); dots = chosen thresholds"); ax[0].legend(fontsize=8)
ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-recall"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()
display(pd.DataFrame({a: evaluate_multilabel_model(y_test, p_test[a], thresholds[a])[0].roc_auc for a in ARCHS}).round(3).rename_axis("test ROC-AUC"))
""", "m5_roc_pr")
viz("Calibration (reliability) on the test fold", """
fig, ax = plt.subplots(1, 5, figsize=(19, 3.4), sharey=True)
for a, (k, c) in zip(ax, enumerate(SUPERCLASSES)):
    cb = calibration_bins(y_test[:, k], p_test[SELECTED][:, k])
    a.plot([0, 1], [0, 1], color="grey", ls=":")
    a.plot(cb.mean_pred, cb.frac_pos, marker="o", color=CLASS_COLORS[c])
    a2 = a.twinx(); a2.bar(cb.mean_pred, cb.n, width=0.05, alpha=0.2, color="grey"); a2.set_yticks([])
    a.set_title(f"{c}: ECE {cls_tab.ece[c]:.3f}, Brier {cls_tab.brier[c]:.3f}", fontsize=9); a.set_xlabel("mean predicted probability")
ax[0].set_ylabel("observed frequency"); plt.tight_layout(); plt.show()
""", "m5_calibration")
viz("Threshold comparison on test: 0.5 vs validation-optimised", """
t05, _ = evaluate_multilabel_model(y_test, p_test[SELECTED], 0.5)
comp = pd.concat({"0.5": t05[["sensitivity", "specificity", "f1"]], "val-optimised": cls_tab[["sensitivity", "specificity", "f1"]]}, axis=1)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.2), sharey=True)
for a, m in zip(ax, ["sensitivity", "specificity", "f1"]):
    comp.xs(m, axis=1, level=1).plot.bar(ax=a, rot=0, color=[PALETTE[7], PALETTE[0]], width=0.75, legend=a is ax[0]); a.set_title(m)
plt.tight_layout(); plt.show()
display(comp.round(3))
""", "m5_test_thresholds")
viz("Error analysis: where the selected model fails (test)", """
meta = ptb.loc[test["ids_test"], ["age", "sex", "scp_codes"]].reset_index()
meta["age_group"] = pd.cut(meta.age.where(meta.age < 300, 90), [0, 40, 60, 75, 120], labels=["<40", "40-59", "60-74", "75+"])
meta["sex_label"] = meta.sex.map({0: "male", 1: "female"})  # PTB-XL coding
meta["n_superclasses"] = y_test.sum(1).astype(int).clip(max=3).astype(str)
qmap = q[q.dataset == "ptbxl"].set_index("rel_path").quality_status
meta["signal_quality"] = ptb.loc[test["ids_test"], "filename_hr"].map(qmap).values
th = thresholds[SELECTED]
groups = ["age_group", "sex_label", "n_superclasses", "signal_quality"]
fig, ax = plt.subplots(1, 4, figsize=(19, 3.4), sharey=True)
for a, by in zip(ax, groups):
    ea = error_analysis(meta, y_test, p_test[SELECTED], th, by)
    piv = ea.pivot(index=by, columns="class", values="sensitivity")[SUPERCLASSES]
    piv.reindex([g for g in meta[by].dropna().sort_values().unique() if g in piv.index]).plot.bar(ax=a, rot=0, color=[CLASS_COLORS[c] for c in SUPERCLASSES], width=0.8, legend=a is ax[0])
    a.set_title(f"sensitivity by {by}"); a.set_ylim(0, 1)
plt.tight_layout(); plt.show()
display(pd.concat([error_analysis(meta, y_test, p_test[SELECTED], th, by).rename(columns={by: "group"}).assign(by=by) for by in groups])
        .pivot_table(index=["by", "group"], columns="class", values=["sensitivity", "specificity"]).round(2))
pred = p_test[SELECTED] >= th
fn_codes = {c: pd.Series([code for i in np.flatnonzero((y_test[:, k] == 1) & ~pred[:, k]) for code in meta.scp_codes[i]]).value_counts().head(5)
            for k, c in enumerate(SUPERCLASSES)}
print("Most frequent SCP statements in false negatives (record counts):")
display(pd.DataFrame({c: [f"{i} ({n})" for i, n in v.items()] + [""] * (5 - len(v)) for c, v in fn_codes.items()}))
""", "m5_errors")
md("""
### 13.1 Second test look: improvement round

The candidate and its thresholds were fixed on validation (section 12.4) before this cell runs. This is the
**second** time the test fold is used (the first was the Milestone 5 evaluation above), so it is reported next to the
first result, not as a replacement chosen after seeing both.
""")
viz("Selected improvement vs Milestone 5 CNN (test)", """
X_all = tabular(feats, ptb).set_index(feats.ecg_id.values)
F_test = X_all.loc[test["ids_test"]]   # named columns: each tree model picks the measurements it was fitted on
E_test = embeddings(ckpt["cnn"][0], test["x_test"]) if "hybrid" in SELECTED_2 else None
p_sel2 = candidate_proba(SELECTED_2, p_test, F_test, E_test, HYB_DIR, hyb_summary["blend_weight_deep"])
np.savez(HYB_DIR / "preds_test.npz", ecg_id=test["ids_test"], y=y_test, p=p_sel2)
t1, o1 = evaluate_multilabel_model(y_test, p_test[SELECTED], thresholds[SELECTED])
t2, o2 = evaluate_multilabel_model(y_test, p_sel2, thresholds_2[SELECTED_2])
display(pd.DataFrame({f"M5: {SELECTED}": o1, f"improvement: {SELECTED_2}": o2}).T.round(4))
comp2 = pd.concat({f"M5: {SELECTED}": t1[["sensitivity", "specificity", "f1", "roc_auc", "pr_auc"]],
                   f"improvement: {SELECTED_2}": t2[["sensitivity", "specificity", "f1", "roc_auc", "pr_auc"]]}, axis=1)
display(comp2.round(3))
fig, ax = plt.subplots(1, 2, figsize=(14, 3.4))
comp2.xs("roc_auc", axis=1, level=1).plot.bar(ax=ax[0], rot=0, width=0.8); ax[0].set_ylim(0.85, 1); ax[0].set_title("test ROC-AUC per class")
comp2.xs("sensitivity", axis=1, level=1).plot.bar(ax=ax[1], rot=0, width=0.8, legend=False); ax[1].set_ylim(0, 1); ax[1].set_title("test sensitivity per class (validation thresholds)")
plt.tight_layout(); plt.show()
""", "m13_second_look")
md("""
The detailed evaluation of section 13 is repeated below for the **final selected model** (`SELECTED_2`, validation
thresholds `thresholds_2`), with the Milestone 5 CNN as the reference.
""")
viz("Final model: class-wise confusion matrices and calibration (test)", """
fig, ax = plt.subplots(2, 5, figsize=(19, 6.6))
for k, (c, r) in enumerate(t2.iterrows()):
    cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    ax[0, k].imshow(cm, cmap=SEQ_CMAP)
    for (i, j), v in np.ndenumerate(cm):
        ax[0, k].text(j, i, f"{int(v):,}", ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=10)
    ax[0, k].set_xticks([0, 1], ["pred no", "pred yes"]); ax[0, k].set_yticks([0, 1], ["true no", "true yes"])
    ax[0, k].set_title(f"{c}  sens {r.sensitivity:.2f}  spec {r.specificity:.2f}", fontsize=9)
    for name, p, col in [(f"M5 {SELECTED}", p_test[SELECTED][:, k], PALETTE[0]), (SELECTED_2, p_sel2[:, k], PALETTE[1])]:
        cb = calibration_bins(y_test[:, k], p)
        ax[1, k].plot(cb.mean_pred, cb.frac_pos, marker="o", ms=3, color=col, label=name)
    ax[1, k].plot([0, 1], [0, 1], ":", color="grey"); ax[1, k].set_xlabel("mean predicted probability")
    ax[1, k].set_title(f"ECE {t1.ece[c]:.3f} -> {r.ece:.3f}, Brier {t1.brier[c]:.3f} -> {r.brier:.3f}", fontsize=9)
ax[1, 0].set_ylabel("observed frequency"); ax[1, 0].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(t2[["threshold", "n_pos", "sensitivity", "specificity", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier", "ece"]].round(3))
""", "m13_final_cm_cal")
viz("Final model: ROC and precision-recall curves (test)", """
fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for k, c in enumerate(SUPERCLASSES):
    fpr, tpr, _ = roc_curve(y_test[:, k], p_sel2[:, k])
    ax[0].plot(fpr, tpr, color=CLASS_COLORS[c], label=f"{c} AUC {t2.roc_auc[c]:.3f}")
    r = t2.loc[c]; ax[0].scatter(1 - r.specificity, r.sensitivity, color=CLASS_COLORS[c], edgecolor="black", zorder=3)
    pr, rc, _ = precision_recall_curve(y_test[:, k], p_sel2[:, k])
    ax[1].plot(rc, pr, color=CLASS_COLORS[c], label=f"{c} AP {t2.pr_auc[c]:.3f} (prev {r.prevalence:.2f})")
ax[0].plot([0, 1], [0, 1], ":", color="grey"); ax[0].set_xlabel("1 - specificity"); ax[0].set_ylabel("sensitivity")
ax[0].set_title(f"ROC ({SELECTED_2}); dots = chosen thresholds"); ax[0].legend(fontsize=7)
ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-recall"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
""", "m13_final_roc_pr")
viz("Final model: error analysis by subgroup (test)", """
th2 = thresholds_2[SELECTED_2]
ea_rows = []
for by in groups:
    for name, p, t in [(f"M5 {SELECTED}", p_test[SELECTED], th), (SELECTED_2, p_sel2, th2)]:
        ea_rows.append(error_analysis(meta, y_test, p, t, by).rename(columns={by: "group"}).assign(by=by, model=name))
ea2 = pd.concat(ea_rows)
sens2 = ea2.pivot_table(index=["by", "group"], columns=["class", "model"], values="sensitivity").round(2)
fig, ax = plt.subplots(1, 4, figsize=(19, 3.4), sharey=True)
for a, by in zip(ax, groups):
    piv = ea2[(ea2.by == by) & (ea2.model == SELECTED_2)].pivot(index="group", columns="class", values="sensitivity")[SUPERCLASSES]
    piv.reindex([g for g in meta[by].dropna().sort_values().unique() if g in piv.index]).plot.bar(
        ax=a, rot=0, color=[CLASS_COLORS[c] for c in SUPERCLASSES], width=0.8, legend=a is ax[0])
    a.set_title(f"sensitivity by {by} ({SELECTED_2})"); a.set_ylim(0, 1)
plt.tight_layout(); plt.show()
print("Sensitivity per subgroup, Milestone 5 CNN vs final model (NaN = fewer than 10 positives):")
display(sens2[SUPERCLASSES])
spec2 = ea2.pivot_table(index=["by", "group"], columns=["class", "model"], values="specificity").round(2)
print("Specificity per subgroup:")
display(spec2[SUPERCLASSES])
""", "m13_final_errors")
md("""
### 13.2 Limitations
* **Single dataset:** PTB-XL comes from one centre and one era of devices. Generalisation is tested in Milestone 9
  (Chapman-Shaoxing, image-database signals).
* **Labels are report-derived superclasses.** They are not adjudicated by multiple cardiologists, and the
  superclasses are broad: an "MI" output covers old and acute infarcts.
* **Small, CPU-sized search:** six short trials per architecture on half the training data. A wider search or
  ensembling could add a little; none of the conclusions here depends on the last 0.01 of AUC.
* **Calibration** is reported but not corrected here. Post-hoc calibration and uncertainty are in sections 14–15.
* **Thresholds** maximise F1, which balances precision and recall. A screening deployment would choose them for a
  target sensitivity instead, and that choice needs clinical input.
""")


# ============================================================ Section 14 (Milestone 6)
md("""
## 14. Explainable AI (Integrated Gradients)

`src/explainability/integrated_gradients.py` (Captum). For one class output of the CNN (the deep part of the final
model, weight 0.7), Integrated Gradients assigns every input sample (lead × time) a share of
`logit(ECG) − logit(flat baseline)`. The baseline is each lead at its training mean: "no waveform".

Views computed from the attributions:
* **temporal saliency:** where in time the output came from, all leads together
* **lead importance:** each lead's share of the attribution
* **beat phases:** the share falling in the P/PR (−250 to −60 ms), QRS (±60 ms) and ST-T (+60 to +450 ms) windows
  around each R peak

**Data:** validation records the CNN classified correctly as positive (true positives), up to
`uncertainty.explain_records` per class. The test fold is not used for explanations.

**Checks:**
* *Faithfulness:* flattening the most-attributed samples should lower the output faster than flattening random ones.
* *Plausibility:* does attribution follow known ECG physiology (QRS for conduction disorders, ST-T for ST/T change,
  inferior leads for inferior MI)?

⚠️ An attribution shows what the model relied on. It is not proof that the region is abnormal, and it never confirms a
diagnosis.
""")
code("""
import neurokit2 as nk
from src.explainability.integrated_gradients import (attribute, temporal_saliency, lead_importance, phase_shares,
                                                     deletion_curve, PHASES_S)
from src.preprocessing.normalization import load_stats
from src.models.train import to_input
UC = cfg["uncertainty"]; FS_IN = MC["input_fs"]; LEADS12 = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
cnn = ckpt["cnn"][0]
stats = load_stats(ART / "preprocessing" / "lead_stats.json")
val_idx = cache_idx[(cache_idx.row >= 0) & (cache_idx.split == "val")]
assert (val_idx.ecg_id.values == hyb_val["ecg_id"]).all()
sig_val = np.asarray(sig_cache[val_idx.row.values])          # mV, [n, 1000, 12]
x_val = to_input(sig_val, stats)
pred_val_cnn = val["cnn"]["p"] >= thresholds["cnn"]
IG_FILE = ART / "explainability" / "ig_val.npz"
rng = np.random.default_rng(UC["seed"])
expl_idx = {c: np.sort(rng.permutation(np.flatnonzero((y_val[:, k] == 1) & pred_val_cnn[:, k]))[:UC["explain_records"]])
            for k, c in enumerate(SUPERCLASSES)}
if IG_FILE.exists() and all((np.load(IG_FILE)[f"idx_{c}"] == expl_idx[c]).all() for c in SUPERCLASSES):
    z = np.load(IG_FILE); attrs = {c: z[f"attr_{c}"].astype(np.float32) for c in SUPERCLASSES}; deltas = {c: z[f"delta_{c}"] for c in SUPERCLASSES}
else:
    attrs, deltas = {}, {}
    for k, c in enumerate(SUPERCLASSES):
        attrs[c], deltas[c] = attribute(cnn, x_val[expl_idx[c]], k, steps=UC["ig_steps"])
    IG_FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(IG_FILE, **{f"idx_{c}": expl_idx[c] for c in SUPERCLASSES}, **{f"attr_{c}": attrs[c].astype(np.float16) for c in SUPERCLASSES},
                        **{f"delta_{c}": deltas[c] for c in SUPERCLASSES})
logit_gap = {c: np.abs(predict_logits(cnn, x_val[expl_idx[c]])[:, k] - predict_logits(cnn, torch.zeros_like(x_val[expl_idx[c][:1]]))[0, k])
             for k, c in enumerate(SUPERCLASSES)}
rpk = {}
def r_peaks(i):
    if i not in rpk:
        try: rpk[i] = np.asarray(nk.ecg_peaks(sig_val[i, :, 1], sampling_rate=FS_IN)[1]["ECG_R_Peaks"], int)
        except Exception: rpk[i] = np.array([], int)
    return rpk[i]
display(pd.DataFrame({"records explained": {c: len(expl_idx[c]) for c in SUPERCLASSES},
                      "median |completeness gap| / |logit gap|": {c: float(np.median(np.abs(deltas[c]) / np.maximum(logit_gap[c], 1e-6))) for c in SUPERCLASSES}}).round(4))
""")
viz("Example explanations: one correctly detected validation ECG per class", """
fig, ax = plt.subplots(5, 2, figsize=(18, 13), gridspec_kw={"width_ratios": [4, 1]})
t = np.arange(sig_val.shape[1]) / FS_IN
for k, c in enumerate(SUPERCLASSES):
    j = int(np.argsort(val["cnn"]["p"][expl_idx[c], k])[len(expl_idx[c]) // 2])   # median-confidence true positive
    i, a = expl_idx[c][j], attrs[c][j]
    li = lead_importance(a[None])[0]; top = int(li.argmax())
    sal = temporal_saliency(a[None], FS_IN)[0]
    ax[k, 0].plot(t, sig_val[i, :, top], color="#191919", lw=0.8)
    lo, hi = ax[k, 0].get_ylim()
    ax[k, 0].fill_between(t, lo, hi, where=sal > 0.3, color=CLASS_COLORS[c], alpha=0.25, step="mid")
    ax[k, 0].plot(t, lo + (hi - lo) * 0.25 * sal, color=CLASS_COLORS[c], lw=1)
    ax[k, 0].set_ylim(lo, hi); ax[k, 0].set_ylabel("mV")
    codes = ", ".join(k_ for k_ in ptb.loc[val_idx.ecg_id.values[i], "scp_codes"] if k_ not in ("SR",))
    ax[k, 0].set_title(f"{c}: ecg_id {val_idx.ecg_id.values[i]} ({codes}), lead {LEADS12[top]}, p = {val['cnn']['p'][i, k]:.2f}; shaded = saliency > 0.3", fontsize=9)
    ax[k, 1].barh(LEADS12[::-1], li[::-1], color=CLASS_COLORS[c]); ax[k, 1].set_title("lead importance", fontsize=9)
ax[-1, 0].set_xlabel("time (s)"); plt.tight_layout(); plt.show()
""", "m14_examples")
viz("Lead importance per class, and inferior vs anterior MI", """
LI = pd.DataFrame({c: lead_importance(attrs[c]).mean(0) for c in SUPERCLASSES}, index=LEADS12).T
fig, ax = plt.subplots(1, 2, figsize=(16, 3.8), gridspec_kw={"width_ratios": [3, 1.2]})
im = ax[0].imshow(LI.values, cmap=SEQ_CMAP, aspect="auto"); plt.colorbar(im, ax=ax[0], fraction=0.02)
ax[0].set_xticks(range(12), LEADS12); ax[0].set_yticks(range(5), SUPERCLASSES)
for (i, j), v in np.ndenumerate(LI.values):
    ax[0].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > LI.values.max() * 0.6 else "black")
ax[0].set_title("mean share of attribution per lead (validation true positives); uniform = 0.083")
mi_codes = ptb.loc[val_idx.ecg_id.values[expl_idx["MI"]], "scp_codes"].values
groups_mi = {"inferior MI (IMI only)": [("IMI" in d) and not any(s in d for s in ("ASMI", "AMI", "ALMI")) for d in mi_codes],
             "anterior MI (ASMI/AMI, no IMI)": [any(s in d for s in ("ASMI", "AMI")) and "IMI" not in d for d in mi_codes]}
li_mi = lead_importance(attrs["MI"])
inf_, ant_ = [1, 2, 5], [6, 7, 8, 9]
rows = {g: {"n": int(np.sum(m)), "inferior leads (II, III, aVF)": li_mi[np.array(m)][:, inf_].sum(1).mean(),
            "anterior leads (V1-V4)": li_mi[np.array(m)][:, ant_].sum(1).mean()} for g, m in groups_mi.items()}
mi_tab = pd.DataFrame(rows).T
mi_tab[["inferior leads (II, III, aVF)", "anterior leads (V1-V4)"]].plot.bar(ax=ax[1], rot=0, color=[PALETTE[1], PALETTE[0]], width=0.7)
ax[1].set_xticklabels([f"{g.split(' (')[0]}\\nn={int(r.n)}" for g, r in mi_tab.iterrows()]); ax[1].set_title("MI: attribution share by lead group"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(mi_tab.round(3))
""", "m14_leads")
viz("Where in the heartbeat: attribution by beat phase", """
ph = {}
for c in SUPERCLASSES:
    ph[c] = np.nanmean(phase_shares(attrs[c], [r_peaks(i) for i in expl_idx[c]], FS_IN), 0)
PH = pd.DataFrame(ph, index=list(PHASES_S)).T
dur = np.array([hi - lo for lo, hi in PHASES_S.values()]); ref = dur / dur.sum()
fig, ax = plt.subplots(figsize=(10, 3.4))
left = np.zeros(len(PH))
for j, (name, col) in enumerate(zip(PH.columns, [PALETTE[2], PALETTE[0], PALETTE[1]])):
    ax.barh(PH.index, PH[name], left=left, color=col, label=f"{name} (window share {ref[j]:.2f})")
    for y_, (l_, v) in enumerate(zip(left, PH[name])):
        ax.text(l_ + v / 2, y_, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white")
    left += PH[name].values
ax.set_xlim(0, 1); ax.invert_yaxis(); ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, 1), ncol=3)
ax.set_title("share of attribution in each beat phase (time-window share = what uniform attribution would give)", fontsize=9)
plt.tight_layout(); plt.show()
display(PH.round(3))
""", "m14_phases")
viz("Faithfulness: deleting the most-attributed samples vs random samples", """
fig, ax = plt.subplots(1, 5, figsize=(19, 3.2), sharey=True)
del_rows = []
for k, c in enumerate(SUPERCLASSES):
    d = deletion_curve(cnn, x_val[expl_idx[c]], attrs[c], k, seed=UC["seed"])
    ax[k].plot(d["fraction"], d["attributed"], marker="o", color=CLASS_COLORS[c], label="most attributed first")
    ax[k].plot(d["fraction"], d["random"], marker="o", ls="--", color="grey", label="random")
    ax[k].set_title(c); ax[k].set_xlabel("share of samples flattened")
    del_rows.append({"class": c, "p before": d["attributed"][0], "p, 5% attributed removed": d["attributed"][2],
                     "p, 5% random removed": d["random"][2], "p, 20% attributed removed": d["attributed"][-1], "p, 20% random removed": d["random"][-1]})
ax[0].set_ylabel("mean predicted probability"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.show()
display(pd.DataFrame(del_rows).set_index("class").round(3))
""", "m14_faithfulness")
md("""
### 14.1 Limitations of the explanations
* Integrated Gradients depends on the baseline. A flat line is a natural "no ECG", but other baselines give other maps.
* Attributions explain the CNN (70 % of the final probability). The measured-feature part (30 %) is explained by the
  measurements themselves (section 10), which a clinician can check directly.
* Plausible-looking maps do not prove the model reasons like a cardiologist. Agreement with physiology is checked
  above only at group level.
* Phase windows are fixed around R peaks: at high heart rates the ST-T window can include the next P wave.
""")

# ============================================================ Section 15 (Milestone 6)
md("""
## 15. Uncertainty Assessment

`src/clinical/uncertainty.py`. Four layers decide when the final model's output should be trusted, or not given:

| Layer | Method | Fitted / tuned on |
|---|---|---|
| Probability calibration | per-class Platt or isotonic mapping; method chosen by 5-fold cross-validation **within validation** | validation |
| Predictive uncertainty | decision uncertainty (distance of each output from its threshold) and disagreement between four independent models (CNN, ResNet, Transformer, feature trees) | — |
| Out-of-distribution detection | Mahalanobis distance of the CNN representation from the training records; threshold = 99th percentile of validation distances | train / validation |
| Input-quality gate | reject if the signal is unusable (Milestone 2 rules), no heartbeat can be measured (section 10 flags), the QRS amplitude is implausibly small (< 0.5 mV in every lead), the limb leads show the arm-reversal pattern (I negative, aVR positive), or the input is out of distribution | rules / training-split quantiles / validation |
| Selective prediction | answer only below an uncertainty threshold that answers `uncertainty.target_coverage` of validation records | validation |

**Test data:** the test fold is used again here (a third time) to *evaluate* these layers. Every threshold and
method choice is fixed on validation first. Controlled input failures are applied to
`uncertainty.corruption_records` random test records (`src/evaluation/signal_corruptions.py`). PTB-XL's own
human annotations of recording noise give a natural poor-quality test.
""")
code("""
from src.models.hybrid import load_joblib
from src.clinical.uncertainty import apply_calibrators, uncertainty_scores, quality_gate, risk_coverage
from src.evaluation.signal_corruptions import build_corruption_set, KINDS
from src.evaluation.metrics import expected_calibration_error
W = hyb_summary["blend_weight_deep"][SELECTED_2]
p_val_final, p_test_final = hyb_val[SELECTED_2], p_sel2
feat_val = hyb_val["features"]
feat_test = candidate_proba("features", p_test, F_test, None, HYB_DIR, {})
members_val = [val[a]["p"] for a in ARCHS] + [feat_val]
members_test = [p_test[a] for a in ARCHS] + [feat_test]
# the uncertainty layer is fitted on train/validation by scripts/fit_uncertainty.py and loaded here, as the backend does
UB_FILE = MODEL_DIR / "uncertainty" / "uncertainty.joblib"
if REBUILD_MODELS or not UB_FILE.exists():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fit_uncertainty.py")], check=True)
UB = load_joblib(UB_FILE)
CAL_METHOD, cal_cv, cals, th_cal = UB["calibration_method"], UB["calibration_cv"], UB["calibrators"], UB["thresholds"]
pc_val, pc_test = apply_calibrators(cals, p_val_final), apply_calibrators(cals, p_test_final)
assert np.allclose(th_cal, optimise_thresholds(y_val, pc_val))
print("calibration method chosen by cross-validation within validation:", CAL_METHOD)
display(cal_cv.round(4))
""")
viz("Probability calibration (test): before and after", """
fig, ax = plt.subplots(1, 5, figsize=(19, 3.4), sharey=True)
cal_rows = []
for k, c in enumerate(SUPERCLASSES):
    for name, p, col in [("uncalibrated", p_test_final[:, k], PALETTE[0]), (CAL_METHOD, pc_test[:, k], PALETTE[1])]:
        cb = calibration_bins(y_test[:, k], p)
        ax[k].plot(cb.mean_pred, cb.frac_pos, marker="o", ms=3, color=col, label=name)
    ax[k].plot([0, 1], [0, 1], ":", color="grey"); ax[k].set_title(c); ax[k].set_xlabel("mean predicted probability")
    e0, e1 = expected_calibration_error(y_test[:, k], p_test_final[:, k]), expected_calibration_error(y_test[:, k], pc_test[:, k])
    cal_rows.append({"class": c, "ECE before": e0, "ECE after": e1, "Brier before": ((p_test_final[:, k] - y_test[:, k]) ** 2).mean(),
                     "Brier after": ((pc_test[:, k] - y_test[:, k]) ** 2).mean()})
ax[0].set_ylabel("observed frequency"); ax[0].legend(fontsize=7); plt.tight_layout(); plt.show()
display(pd.DataFrame(cal_rows).set_index("class").round(4))
o0 = evaluate_multilabel_model(y_test, p_test_final, thresholds_2[SELECTED_2])[1]; o1 = evaluate_multilabel_model(y_test, pc_test, th_cal)[1]
display(pd.DataFrame({"uncalibrated": o0, CAL_METHOD: o1}).T[["macro_f1", "macro_roc_auc", "macro_sensitivity", "macro_specificity"]].round(4))
""", "m15_calibration")
code("""
def record_error(y, p, th):
    return ((p >= np.asarray(th)) != (y == 1)).mean(1)       # share of the five decisions that are wrong
def missed(y, p, th):
    return ((p < np.asarray(th)) & (y == 1)).any(1)           # at least one finding missed
U_val = uncertainty_scores(pc_val, th_cal, members_val)
U_test = uncertainty_scores(pc_test, th_cal, members_test, UB["uncertainty_ref"])
err_val, err_test = record_error(y_val, pc_val, th_cal), record_error(y_test, pc_test, th_cal)
aurc_val, U_SEL, U_THR = UB["uncertainty_aurc_val"], UB["uncertainty_score"], UB["abstain_above"]
print("area under the risk-coverage curve on validation (lower = better):", {k: round(v, 4) for k, v in aurc_val.items()})
print(f"selected uncertainty score: {U_SEL}; abstain above {U_THR:.3f} (answers {UC['target_coverage']:.0%} of validation)")
""")
viz("Predictive uncertainty separates right from wrong decisions (test)", """
u = U_test[U_SEL]
fig, ax = plt.subplots(1, 2, figsize=(14, 3.6))
wrong = err_test > 0
bins = np.linspace(u.min(), u.max(), 30)
ax[0].hist(u[~wrong], bins=bins, alpha=0.6, color=PALETTE[0], label=f"all five decisions right (n={(~wrong).sum():,})", density=True)
ax[0].hist(u[wrong], bins=bins, alpha=0.6, color=PALETTE[1], label=f"at least one wrong (n={wrong.sum():,})", density=True)
ax[0].axvline(U_THR, color="grey", ls="--"); ax[0].set_xlabel(f"{U_SEL} uncertainty"); ax[0].legend(fontsize=7); ax[0].set_title("uncertainty by outcome")
dec = pd.qcut(u, 10, labels=False, duplicates="drop")
by = pd.DataFrame({"decile": dec, "err": err_test, "missed": missed(y_test, pc_test, th_cal)}).groupby("decile").mean()
ax[1].plot(by.index + 1, by.err, marker="o", color=PALETTE[1], label="share of decisions wrong")
ax[1].plot(by.index + 1, by.missed, marker="o", color=PALETTE[4], label="records with a missed finding")
ax[1].set_xlabel("uncertainty decile (1 = most certain)"); ax[1].legend(fontsize=7); ax[1].set_title("error rate by uncertainty decile")
plt.tight_layout(); plt.show()
from sklearn.metrics import roc_auc_score
display(pd.DataFrame({k: {"AUROC: uncertainty ranks wrong above right (test)": roc_auc_score(wrong, v),
                          "AUROC: ranks records with a missed finding": roc_auc_score(missed(y_test, pc_test, th_cal), v)} for k, v in U_test.items()}).round(3))
""", "m15_uncertainty")
viz("Selective prediction: risk-coverage (test)", """
fig, ax = plt.subplots(figsize=(8, 4))
for (k, u), col in zip(U_test.items(), [PALETTE[0], PALETTE[2], PALETTE[1]]):
    rc = risk_coverage(err_test, u); ax.plot(rc.coverage, rc.risk, color=col, label=f"{k}" + (" (selected)" if k == U_SEL else ""))
orc = risk_coverage(err_test, err_test); ax.plot(orc.coverage, orc.risk, ":", color="grey", label="oracle")
ax.axhline(err_test.mean(), color="black", lw=0.8, ls="--", label="no abstention")
answered = U_test[U_SEL] <= U_THR
ax.axvline(answered.mean(), color="grey", lw=0.8); ax.set_xlabel("coverage (share of records answered)"); ax.set_ylabel("share of decisions wrong")
ax.legend(fontsize=7); ax.set_title("risk-coverage; vertical line = validation-set abstention threshold"); plt.tight_layout(); plt.show()
sel_rows = []
for name, m in [("all records", np.ones(len(y_test), bool)), ("answered", answered), ("abstained", ~answered)]:
    t_, o_ = evaluate_multilabel_model(y_test[m], pc_test[m], th_cal)
    sel_rows.append({"set": name, "records": int(m.sum()), "share": m.mean(), "decision error": err_test[m].mean(),
                     "records with a missed finding": missed(y_test[m], pc_test[m], th_cal).mean(), **{f"sens {c}": t_.sensitivity[c] for c in SUPERCLASSES},
                     "macro specificity": o_["macro_specificity"]})
display(pd.DataFrame(sel_rows).set_index("set").round(3))
""", "m15_selective")
code("""
# OOD detector: fitted on the CNN representation of 5,000 random training records, threshold = validation p99
ood, OOD_THR = UB["ood"], UB["ood_threshold"]
d_test = ood.score(embeddings(cnn, test["x_test"]))
# controlled failures on random test records (raw signal corrupted, then the normal pipeline)
test_idx = cache_idx[(cache_idx.row >= 0) & (cache_idx.split == "test")]
csub = test_idx.sample(UC["corruption_records"], random_state=UC["seed"])
cset = build_corruption_set(cfg, [cfg["datasets"]["ptbxl"]["root"] / p for p in csub.filename_hr], csub.ecg_id.values, seed=UC["seed"])
pos = pd.Series(np.arange(len(test["ids_test"])), index=test["ids_test"]).loc[csub.ecg_id].values
y_c = y_test[pos]
QCOLS = ["nan_frac", "n_flat_leads", "max_abs_mv", "baseline_wander_mv", "powerline_ratio"]
cres = {}
for k, v in cset.items():
    xk = to_input(v["signals"], stats)
    pk = {a: predict_proba(ckpt[a][0], v["signals"], stats) for a in ARCHS}
    Fk = tabular(v["features"], ptb)
    pf = candidate_proba(SELECTED_2, pk, Fk, None, HYB_DIR, hyb_summary["blend_weight_deep"])
    dk = ood.score(embeddings(cnn, xk))
    gate = quality_gate(v["quality"][QCOLS], v["features"], dk, OOD_THR, QRULES, UC["min_qrs_amplitude_mv"])
    cres[k] = {"p": apply_calibrators(cals, pf), "dist": dk, "gate": gate}
print(f"OOD threshold (99th percentile of validation distances): {OOD_THR:.1f}")
""")
viz("Out-of-distribution detection and the input-quality gate on controlled failures", """
from sklearn.metrics import roc_auc_score
d0 = cres["none"]["dist"]
fig, ax = plt.subplots(1, 2, figsize=(17, 4), gridspec_kw={"width_ratios": [1.4, 1]})
order = ["none", *KINDS]
ax[0].boxplot([cres[k]["dist"] for k in order], showfliers=False); ax[0].set_yscale("log")
ax[0].set_xticks(range(1, len(order) + 1), ["clean" if k == "none" else k for k in order], rotation=30, ha="right", fontsize=8)
ax[0].axhline(OOD_THR, color=PALETTE[7], ls="--", label="OOD threshold (validation p99)"); ax[0].legend(fontsize=7)
ax[0].set_title("Mahalanobis distance of the CNN representation")
gate_rows = []
for k in order:
    g = cres[k]["gate"]; r = g.reject_reasons.str.split(";").explode()
    t_, o_ = evaluate_multilabel_model(y_c[g.accepted.values], cres[k]["p"][g.accepted.values], th_cal) if g.accepted.sum() > 50 else (None, {"macro_roc_auc": np.nan})
    gate_rows.append({"input": "clean" if k == "none" else k, "what it is": KINDS.get(k, "unchanged test record"),
                      "OOD AUROC vs clean": np.nan if k == "none" else roc_auc_score(np.r_[np.zeros(len(d0)), np.ones(len(cres[k]["dist"]))], np.r_[d0, cres[k]["dist"]]),
                      "rejected": 1 - g.accepted.mean(), "by signal rules": (r == "signal_unusable").sum() / len(g),
                      "by beat flags": (r == "no_measurable_beats").sum() / len(g), "by amplitude": (r == "implausible_amplitude").sum() / len(g),
                      "by limb reversal": (r == "possible_limb_reversal").sum() / len(g), "by OOD": (r == "out_of_distribution").sum() / len(g),
                      "macro AUC on accepted": o_["macro_roc_auc"]})
GT = pd.DataFrame(gate_rows).set_index("input")
GT["rejected"].plot.barh(ax=ax[1], color=[PALETTE[0] if k in ("clean", "baseline_wander", "powerline_50hz") else PALETTE[1] for k in GT.index])
ax[1].invert_yaxis(); ax[1].set_xlim(0, 1); ax[1].set_title("share rejected by the quality gate (blue = should pass)")
plt.tight_layout(); plt.show()
display(GT.round(3))
""", "m15_ood")
viz("Natural poor quality: PTB-XL's annotated recording problems (test fold)", """
NOISE = ["static_noise", "burst_noise", "electrodes_problems", "baseline_drift"]
qt = q[q.dataset == "ptbxl"].set_index("rel_path").loc[ptb.loc[test["ids_test"], "filename_hr"].values, QCOLS].reset_index(drop=True)
ft = feats.set_index("ecg_id").loc[test["ids_test"]].reset_index()
gate_test = quality_gate(qt, ft, d_test, OOD_THR, QRULES, UC["min_qrs_amplitude_mv"])
ann = ptb.loc[test["ids_test"], NOISE].notna()
grp = pd.Series("no noise annotated", index=range(len(ann)))
grp[ann.baseline_drift.values] = "baseline drift only"
grp[(ann.static_noise | ann.burst_noise | ann.electrodes_problems).values] = "static / burst noise or electrode problem"
grp[(ann.burst_noise | ann.electrodes_problems).values] = "burst noise or electrode problem"
rows = []
for g_ in ["no noise annotated", "baseline drift only", "static / burst noise or electrode problem", "burst noise or electrode problem"]:
    m = (grp == g_).values
    rows.append({"group": g_, "records": int(m.sum()), "rejected by gate": 1 - gate_test.accepted[m].mean(),
                 "abstained (uncertainty)": (U_test[U_SEL][m] > U_THR).mean(), "OOD distance (median)": np.median(d_test[m]),
                 "decision error": err_test[m].mean(), "records with a missed finding": missed(y_test[m], pc_test[m], th_cal).mean()})
NQ = pd.DataFrame(rows).set_index("group")
fig, ax = plt.subplots(1, 2, figsize=(14, 3.4))
NQ[["rejected by gate", "abstained (uncertainty)"]].plot.barh(ax=ax[0], color=[PALETTE[1], PALETTE[0]]); ax[0].invert_yaxis(); ax[0].set_title("share rejected or abstained")
NQ[["decision error", "records with a missed finding"]].plot.barh(ax=ax[1], color=[PALETTE[3], PALETTE[4]]); ax[1].invert_yaxis(); ax[1].set_title("errors of the model on these records")
plt.tight_layout(); plt.show()
display(NQ.round(3))
print(f"clean test fold: gate rejects {1 - gate_test.accepted.mean():.2%} ({(~gate_test.accepted).sum()} records):",
      gate_test.reject_reasons[~gate_test.accepted].str.split(";").explode().value_counts().to_dict())
""", "m15_quality")
md("""
### 15.1 Saved model and reproduction check
`src.models.predict.CardioLensModel` loads the saved artefacts: the three networks, the feature trees and blend weight,
and the uncertainty layer. `assess(raw, fs, lead_names, age, sex)` runs one raw recording through the whole pipeline:
cleaning, measurements, prediction, calibration, quality gate, OOD check, uncertainty and abstention. This is what the
backend will call. The cell below runs it on raw test recordings and checks that it reproduces the notebook's numbers.
""")
code("""
from src.models.predict import CardioLensModel
from src.data.wfdb_loader import load_record
CLM = CardioLensModel(cfg, "uncertainty")   # the Milestone 6 model evaluated in this section
chk = []
for j in range(10):
    eid = int(test["ids_test"][j]); x_raw, meta_raw = load_record(cfg["datasets"]["ptbxl"]["root"] / ptb.loc[eid, "filename_hr"])
    o = CLM.assess(x_raw, meta_raw["fs"], meta_raw["lead_names"], ptb.age[eid], ptb.sex[eid])
    pr = np.array(list(o["probabilities"].values())) if o["accepted"] else np.full(5, np.nan)
    chk.append({"ecg_id": eid, "accepted (assess / notebook)": f"{o['accepted']} / {bool(gate_test.accepted[j])}",
                "max |prob diff|": np.nanmax(np.abs(pr - pc_test[j])) if o["accepted"] else np.nan,
                "uncertainty diff": abs(o["uncertainty"] - U_test[U_SEL][j]), "OOD distance diff": abs(o["ood_distance"] - d_test[j])})
    assert o["accepted"] == bool(gate_test.accepted[j])
    assert (not o["accepted"]) or np.allclose(pr, pc_test[j], atol=1e-3)
    assert abs(o["uncertainty"] - U_test[U_SEL][j]) < 1e-3 and abs(o["ood_distance"] - d_test[j]) < 1e-2
display(pd.DataFrame(chk).set_index("ecg_id"))
print("CardioLensModel.assess reproduces the notebook on raw test recordings.")
""")
md("""
### 15.2 Limitations
* "Out of distribution" means unlike the PTB-XL training records. A different hospital's ECGs may score as unfamiliar
  without being wrong, and a plausible-looking error (e.g. swapped electrodes) may score as familiar. Dataset shift is
  measured in Milestone 9.
* The quality gate rejects only inputs that carry no usable ECG or no trustworthy reading. Usable-but-noisy recordings
  are passed on, with their uncertainty, rather than silently refused.
* The amplitude and limb-reversal rules were added after the first evaluation of this section showed that 10x-too-small
  signals and swapped arm electrodes passed the gate silently (accepted-record macro AUC 0.57 and 0.80). Their thresholds
  come from the training split only (amplitude: below 0.05 % of training records; the reversal pattern occurs in 0.58 %
  of training records, including dextrocardia, which also needs an electrode check).
* The cleaning filter (0.5–40 Hz, 2nd order) does not fully remove strong 50 Hz mains hum (0.3 mV). The residual breaks
  beat measurement, so such inputs are rejected: safe, but over-cautious. A notch filter in `clean_ecg` would fix it,
  but changes the preprocessing of every model, so it is left for a later revision.
* Selective prediction lowers the error on answered records, but abstained records still need a human read: abstaining
  is "cannot assess", never "normal".
* Calibration is fitted on the validation fold, so it is only as representative as that fold (one centre, one period).
""")

# ============================================================ Iteration 2 (revisits Milestones 5-6)
md("""
## Iteration 2: a better model (Milestones 5–6 revisited)

**Why:** after Milestone 6, HYP was the weakest class (test sensitivity 0.645). Atrial enlargement (LAO/LAE, RAO/RAE)
is defined by P waves the measurements did not describe, and the CNN learned the five superclasses only.

**Plan (each step kept only if it helps on validation, compared by paired bootstrap):**
1. Measurements v2: P-wave terms for atrial overload, Q waves and QRS area per lead, QRS voltage sum, R/S ratio in V1.
2. CNN training recipe: auxiliary outputs for the 22 PTB-XL diagnostic subclasses (LVH, LAO/LAE, IMI, CLBBB, ...) and
   random 2.5 s crops with noise; then five seeds of the best recipe, averaged.
3. Feature trees v2, tuned by cross-validation inside the training split; CNN + trees blend weight on validation.
4. Phase 6 refitted on the new model: calibration, thresholds, uncertainty, OOD detector, quality gate, explanations.
5. **One** test evaluation of the final model against the Milestone 6 model.

**Training hardware:** the iteration-2 CNNs were trained on a GPU (Google Colab, `notebooks/colab_training.ipynb`,
same code and seeds). GPU kernels round differently from CPU ones, so a CPU rerun gives slightly different weights.
The checkpoints themselves were verified on CPU: they reproduce their saved validation predictions to 4e-6.

**Test data:** the test fold is used a fourth time, once, after every choice below was fixed on validation.
""")
code("""
from scipy.special import expit
from src.evaluation.metrics import paired_bootstrap
from src.models.predict import load_members
from src.data.label_mapping import ptbxl_subclasses
V2_DIR, HYB2_DIR = MODEL_DIR / "v2", MODEL_DIR / "hybrid_v2"
UB2_FILE = MODEL_DIR / "uncertainty_v2" / "uncertainty.joblib"
if REBUILD_MODELS or not (HYB2_DIR / "summary.json").exists():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_fusion_v2.py"), "--recipe", "cnn_aux_crop"], check=True)
if REBUILD_MODELS or not UB2_FILE.exists():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fit_uncertainty.py"), "--hybrid", "hybrid_v2", "--out", "uncertainty_v2"], check=True)
hyb2 = json.loads((HYB2_DIR / "summary.json").read_text())
UB2 = load_joblib(UB2_FILE)
hv2 = np.load(HYB2_DIR / "preds_val.npz")
assert (hv2["ecg_id"] == hyb_val["ecg_id"]).all()
SEL_V2 = hyb2["selected"]
print("deployed model (configs/default.toml, model.deployed):", cfg["model"]["deployed"], "| selected candidate:", SEL_V2)
""")
viz("Measurements v2: do the new measurements separate their target abnormality from normal ECGs? (training split)", """
st = load_scp_statements(PTB_ROOT)
tr_ids = cache_idx[(cache_idx.row >= 0) & (cache_idx.split == "train")].ecg_id.values
sub = ptb.loc[tr_ids, "scp_codes"].map(lambda c: set(ptbxl_subclasses(c, st)))
ft = feats.set_index("ecg_id").loc[tr_ids]
PAIRS = [("p_amp_ii_mv", "RAO/RAE", "v1"), ("ptf_V1_mv_ms", "LAO/LAE", "new"), ("p_V1_neg_mv", "LAO/LAE", "new"),
         ("p_area_II_mv_ms", "LAO/LAE", "new"), ("p_dur_ms", "LAO/LAE", "v1"), ("rs_ratio_V1", "RVH", "new"),
         ("qrs_voltage_sum_mv", "LVH", "new"), ("sokolow_lyon_mv", "LVH", "v1"), ("q_III_mv", "IMI", "new"),
         ("q_aVF_mv", "IMI", "new"), ("q_V2_mv", "AMI", "new"), ("qrs_area_V2_mv_ms", "AMI", "new")]
rows = []
for col, sc, ver in PAIRS:
    pos_, neg_ = sub.map(lambda s: sc in s).values, sub.map(lambda s: s == {"NORM"}).values
    m = (pos_ | neg_) & ft[col].notna().values
    a = roc_auc_score(pos_[m], ft[col].values[m])
    rows.append({"measurement": col, "target": sc, "version": ver, "AUC (abnormal vs normal)": max(a, 1 - a),
                 "direction": "higher in abnormal" if a >= 0.5 else "lower in abnormal", "abnormal records": int(pos_[m].sum()),
                 "measurable": m.sum() / (pos_ | neg_).sum()})
MV2 = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(9, 4.5))
ax.barh(MV2.measurement + "  (" + MV2.target + ")", MV2["AUC (abnormal vs normal)"],
        color=[PALETTE[1] if v == "new" else PALETTE[0] for v in MV2.version])
ax.axvline(0.5, color="grey", ls=":"); ax.set_xlim(0.4, 1); ax.invert_yaxis(); ax.set_xlabel("ROC-AUC (orange = new in v2, blue = v1)")
plt.tight_layout(); plt.show()
display(MV2.set_index("measurement").round(3))
""", "i2_measurements")
viz("CNN training recipes vs the Milestone 5 CNN (validation, paired bootstrap)", """
base_p = val["cnn"]["p"]
runs2 = {d.name: np.load(d / "preds_val.npz") for d in sorted(V2_DIR.glob("*")) if (d / "summary.json").exists() and "_print" not in d.name}  # print runs belong to Iteration 3
ens_members = [k for k in runs2 if k.startswith("cnn_aux_crop")]
runs2_p = {k: v["p"] for k, v in runs2.items()} | {f"cnn_aux_crop, mean of {len(ens_members)} seeds": np.mean([runs2[k]["p"] for k in ens_members], 0)}
assert np.allclose(runs2_p[f"cnn_aux_crop, mean of {len(ens_members)} seeds"], hv2["cnn_v2"])
rec_rows = {}
for k, p in runs2_p.items():
    b = paired_bootstrap(y_val, base_p, p, n=500, seed=UC["seed"])
    s = json.loads((V2_DIR / k / "summary.json").read_text()) if k in runs2 else {}
    rec_rows[k] = {"val macro AUC": roc_auc_score(y_val, p, average="macro"), "val HYP AUC": roc_auc_score(y_val[:, 4], p[:, 4]),
                   **{f"Δ {c}": b.loc[c, "auc_diff"] for c in SUPERCLASSES}, "Δ macro": b.loc["macro", "auc_diff"],
                   "Δ macro 95% CI": f"[{b.loc['macro', 'ci_low']:+.4f}, {b.loc['macro', 'ci_high']:+.4f}]",
                   "Δ HYP 95% CI": f"[{b.loc['HYP', 'ci_low']:+.4f}, {b.loc['HYP', 'ci_high']:+.4f}]",
                   "_ci": (b.loc["macro", ["ci_low", "ci_high"]].values, b.loc["HYP", ["ci_low", "ci_high"]].values),
                   "best epoch": s.get("best_epoch"), "device": s.get("device")}
REC = pd.DataFrame(rec_rows).T
fig, ax = plt.subplots(1, 2, figsize=(15, 3.8), sharey=True)
for j, (lab, col) in enumerate([("Δ macro", 0), ("Δ HYP", 1)]):
    for i, k in enumerate(REC.index):
        lo, hi = REC.loc[k, "_ci"][col]; d = REC.loc[k, lab]
        ax[j].errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=PALETTE[1] if "mean of" in k else PALETTE[0], capsize=3)
    ax[j].axvline(0, color="grey", ls=":"); ax[j].set_title(f"{lab} ROC-AUC vs Milestone 5 CNN (95% CI)")
ax[0].set_yticks(range(len(REC)), REC.index); ax[0].invert_yaxis(); plt.tight_layout(); plt.show()
display(REC.drop(columns="_ci").astype({c: float for c in REC.columns if c.startswith(("val", "Δ")) and "CI" not in c}).round(4))
""", "i2_recipes")
viz("Fusion: CNN v2 seed ensemble + feature trees v2 (validation)", """
tun = pd.read_csv(HYB2_DIR / "tree_tuning.csv")
print("feature-tree hyperparameters chosen by 4-fold CV within the training split:", hyb2["tree_params"])
display(tun.head(5).round(4))
cand2 = {"Milestone 6 final (cnn+features v1)": hyb_val[SELECTED_2], "CNN v2 (5 seeds)": hv2["cnn_v2"],
         "feature trees v2": hv2["features"], f"CNN v2 + trees v2 (selected)": hv2[SEL_V2]}
FU = pd.DataFrame({k: {**{c: roc_auc_score(y_val[:, j], p[:, j]) for j, c in enumerate(SUPERCLASSES)},
                       "macro": roc_auc_score(y_val, p, average="macro")} for k, p in cand2.items()}).T
fig, ax = plt.subplots(figsize=(11, 3.8))
FU.T.plot.bar(ax=ax, color=PALETTE[:len(FU)], width=0.8); ax.set_ylim(0.85, 0.97); ax.set_ylabel("validation ROC-AUC")
ax.legend(fontsize=7, ncol=2); ax.tick_params(axis="x", rotation=0); plt.tight_layout(); plt.show()
display(FU.round(4))
print("blend weight of the CNN:", hyb2["blend_weight_deep"], "| per-class weights used:", hyb2["per_class_weights"],
      "| out-of-fold per-class vs global (within validation):", hyb2["oof_per_class_vs_global"])
""", "i2_fusion")
code("""
# Phase 6 refitted for the iteration-2 model (scripts/fit_uncertainty.py on train/validation only)
pv2 = hv2[SEL_V2]; pcv2 = apply_calibrators(UB2["calibrators"], pv2); TH2 = UB2["thresholds"]
assert np.allclose(TH2, optimise_thresholds(y_val, pcv2))
display(pd.DataFrame({"Milestone 6": {"calibration": UB["calibration_method"], "uncertainty score": UB["uncertainty_score"],
                                      "abstain above": UB["abstain_above"], "OOD threshold": UB["ood_threshold"], **dict(zip(SUPERCLASSES, UB["thresholds"]))},
                      "iteration 2": {"calibration": UB2["calibration_method"], "uncertainty score": UB2["uncertainty_score"],
                                      "abstain above": UB2["abstain_above"], "OOD threshold": UB2["ood_threshold"], **dict(zip(SUPERCLASSES, TH2))}}))
# screening operating point for HYP, fixed on validation: highest threshold with validation sensitivity >= 0.80
hyp_val_p = pcv2[:, 4]
cands_t = np.unique(hyp_val_p)
TH_HYP_SCREEN = max(t for t in cands_t if (hyp_val_p[y_val[:, 4] == 1] >= t).mean() >= 0.80)
print(f"HYP screening threshold (validation sensitivity >= 0.80): {TH_HYP_SCREEN:.4f}")
""")
code("""
# ---- the single test evaluation of iteration 2 ----
nets2 = {a: load_members([MODEL_DIR / c for c in UB2["checkpoints"][a]]) for a in UB2["checkpoints"]}
p_test2 = {a: expit(predict_logits(m, test["x_test"])) for a, m in nets2.items()}
F_test = X_all.loc[test["ids_test"]]
p_fin2 = candidate_proba(SEL_V2, p_test2, F_test, None, HYB2_DIR, hyb2["blend_weight_deep"])
np.savez(HYB2_DIR / "preds_test.npz", ecg_id=test["ids_test"], y=y_test, p=p_fin2)
pct2 = apply_calibrators(UB2["calibrators"], p_fin2)
feat_test2 = candidate_proba("features", p_test2, F_test, None, HYB2_DIR, {})
members_test2 = [p_test2[a] for a in UB2["checkpoints"]] + [feat_test2]
""")
viz("Final test comparison: iteration 2 vs the Milestone 6 model (same test records, paired bootstrap)", """
bt = paired_bootstrap(y_test, p_sel2, p_fin2, n=1000, seed=UC["seed"])
t1, o1 = evaluate_multilabel_model(y_test, pc_test, th_cal)
t2_, o2_ = evaluate_multilabel_model(y_test, pct2, TH2)
FIN = pd.DataFrame({"AUC M6": t1.roc_auc, "AUC v2": t2_.roc_auc, "Δ AUC": bt.auc_diff.loc[SUPERCLASSES],
                    "Δ 95% CI": [f"[{bt.loc[c, 'ci_low']:+.4f}, {bt.loc[c, 'ci_high']:+.4f}]" for c in SUPERCLASSES],
                    "P(v2 better)": bt.p_better.loc[SUPERCLASSES], "PR-AUC M6": t1.pr_auc, "PR-AUC v2": t2_.pr_auc,
                    "sens M6": t1.sensitivity, "sens v2": t2_.sensitivity, "spec M6": t1.specificity, "spec v2": t2_.specificity,
                    "F1 M6": t1.f1, "F1 v2": t2_.f1})
fig, ax = plt.subplots(1, 2, figsize=(16, 3.8))
for i, c in enumerate(SUPERCLASSES):
    d, lo, hi = bt.loc[c, ["auc_diff", "ci_low", "ci_high"]]
    ax[0].errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=CLASS_COLORS.get(c, PALETTE[0]), capsize=3)
d, lo, hi = bt.loc["macro", ["auc_diff", "ci_low", "ci_high"]]
ax[0].errorbar(d, 5, xerr=[[d - lo], [hi - d]], fmt="s", color="black", capsize=3)
ax[0].set_yticks(range(6), [*SUPERCLASSES, "macro"]); ax[0].invert_yaxis(); ax[0].axvline(0, color="grey", ls=":")
ax[0].set_title("test ROC-AUC: iteration 2 minus Milestone 6 (95% CI)")
FIN[["sens M6", "sens v2", "F1 M6", "F1 v2"]].plot.bar(ax=ax[1], color=[PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[3]], width=0.8)
ax[1].set_ylim(0.4, 1); ax[1].tick_params(axis="x", rotation=0); ax[1].legend(fontsize=7, ncol=4); ax[1].set_title("at each model's validation thresholds")
plt.tight_layout(); plt.show()
display(FIN.round(4))
display(pd.DataFrame({"Milestone 6": o1, "iteration 2": o2_}).T[["macro_roc_auc", "macro_pr_auc", "macro_f1", "macro_sensitivity", "macro_specificity"]].round(4))
""", "i2_final_test")
viz("HYP in detail (test): sensitivity by hypertrophy subtype, and a screening operating point", """
st = load_scp_statements(PTB_ROOT)
sub_t = ptb.loc[test["ids_test"], "scp_codes"].map(lambda c: set(ptbxl_subclasses(c, st)))
rows = []
for sc in ["LVH", "LAO/LAE", "RVH", "RAO/RAE", "SEHYP"]:
    m = sub_t.map(lambda s: sc in s).values & (y_test[:, 4] == 1)
    rows.append({"subtype": sc, "test records": int(m.sum()),
                 "sens M6": (pc_test[m, 4] >= th_cal[4]).mean() if m.sum() >= 10 else np.nan,
                 "sens v2": (pct2[m, 4] >= TH2[4]).mean() if m.sum() >= 10 else np.nan,
                 "sens v2 screening": (pct2[m, 4] >= TH_HYP_SCREEN).mean() if m.sum() >= 10 else np.nan})
HS = pd.DataFrame(rows).set_index("subtype")
op = []
for name, p, t in [("M6, F1 threshold", pc_test[:, 4], th_cal[4]), ("v2, F1 threshold", pct2[:, 4], TH2[4]), ("v2, screening threshold", pct2[:, 4], TH_HYP_SCREEN)]:
    yp, yt = p >= t, y_test[:, 4] == 1
    op.append({"operating point": name, "threshold": t, "sensitivity": yp[yt].mean(), "specificity": (~yp[~yt]).mean(),
               "PPV": yt[yp].mean(), "flagged share": yp.mean()})
OP = pd.DataFrame(op).set_index("operating point")
fig, ax = plt.subplots(1, 2, figsize=(15, 3.6))
HS[["sens M6", "sens v2", "sens v2 screening"]].dropna(how="all").plot.bar(ax=ax[0], color=[PALETTE[0], PALETTE[1], PALETTE[3]])
ax[0].set_ylim(0, 1); ax[0].tick_params(axis="x", rotation=0); ax[0].set_title("HYP sensitivity by subtype (n ≥ 10 only)"); ax[0].legend(fontsize=7)
OP[["sensitivity", "specificity", "PPV"]].plot.barh(ax=ax[1], color=[PALETTE[1], PALETTE[0], PALETTE[2]]); ax[1].invert_yaxis(); ax[1].set_xlim(0, 1)
ax[1].set_title("HYP operating points (test)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(HS.round(3)); display(OP.round(3))
""", "i2_hyp")
viz("Phase 6 on the iteration-2 model (test): calibration, uncertainty, abstention", """
U2_test = uncertainty_scores(pct2, TH2, members_test2, UB2["uncertainty_ref"])
err2 = record_error(y_test, pct2, TH2); wrong2 = err2 > 0
U2SEL, U2THR = UB2["uncertainty_score"], UB2["abstain_above"]
ans2 = U2_test[U2SEL] <= U2THR
rows = []
for name, y_, p_raw, p_cal, th_, u_, uthr, err_ in [("Milestone 6", y_test, p_test_final, pc_test, th_cal, U_test[U_SEL], U_THR, err_test),
                                                     ("iteration 2", y_test, p_fin2, pct2, TH2, U2_test[U2SEL], U2THR, err2)]:
    a_ = u_ <= uthr
    rows.append({"model": name, "macro ECE before": np.mean([expected_calibration_error(y_[:, k], p_raw[:, k]) for k in range(5)]),
                 "macro ECE after": np.mean([expected_calibration_error(y_[:, k], p_cal[:, k]) for k in range(5)]),
                 "uncertainty AUROC (wrong vs right)": roc_auc_score(err_ > 0, u_), "answered share": a_.mean(),
                 "decision error, all": err_.mean(), "decision error, answered": err_[a_].mean(),
                 "missed finding, answered": missed(y_[a_], p_cal[a_], th_).mean()})
P6 = pd.DataFrame(rows).set_index("model")
fig, ax = plt.subplots(1, 2, figsize=(14, 3.6))
for k, c in enumerate(SUPERCLASSES):
    cb = calibration_bins(y_test[:, k], pct2[:, k]); ax[0].plot(cb.mean_pred, cb.frac_pos, marker="o", ms=3, label=c, color=CLASS_COLORS.get(c))
ax[0].plot([0, 1], [0, 1], ":", color="grey"); ax[0].set_title(f"iteration 2 calibrated ({UB2['calibration_method']})"); ax[0].legend(fontsize=7)
ax[0].set_xlabel("mean predicted probability"); ax[0].set_ylabel("observed frequency")
for (name, e_, u_), col in zip([("Milestone 6", err_test, U_test[U_SEL]), ("iteration 2", err2, U2_test[U2SEL])], [PALETTE[0], PALETTE[1]]):
    rc = risk_coverage(e_, u_); ax[1].plot(rc.coverage, rc.risk, color=col, label=name)
ax[1].set_xlabel("coverage"); ax[1].set_ylabel("share of decisions wrong"); ax[1].legend(fontsize=7); ax[1].set_title("risk-coverage")
plt.tight_layout(); plt.show()
display(P6.round(4))
""", "i2_phase6")
viz("Iteration 2: OOD detector and quality gate on controlled failures (same corrupted test records)", """
ood2, OOD2 = UB2["ood"], UB2["ood_threshold"]
ood_net2 = load_model(MODEL_DIR / UB2["ood_model"])[0]
d_test2 = ood2.score(embeddings(ood_net2, test["x_test"]))
rows = []
for k, v in cset.items():
    pk = {a: predict_proba(m, v["signals"], stats) for a, m in nets2.items()}
    Fk = tabular(v["features"], ptb)
    pf = apply_calibrators(UB2["calibrators"], candidate_proba(SEL_V2, pk, Fk, None, HYB2_DIR, hyb2["blend_weight_deep"]))
    dk = ood2.score(embeddings(ood_net2, to_input(v["signals"], stats)))
    g = quality_gate(v["quality"][QCOLS], v["features"], dk, OOD2, QRULES, UC["min_qrs_amplitude_mv"])
    acc = g.accepted.values
    rows.append({"input": "clean" if k == "none" else k, "rejected M6": 1 - cres[k]["gate"].accepted.mean(), "rejected v2": 1 - acc.mean(),
                 "OOD AUROC vs clean v2": np.nan if k == "none" else roc_auc_score(np.r_[np.zeros(len(d_test2[pos])), np.ones(len(dk))], np.r_[d_test2[pos], dk]),
                 "macro AUC accepted M6": evaluate_multilabel_model(y_c[cres[k]["gate"].accepted.values], cres[k]["p"][cres[k]["gate"].accepted.values], th_cal)[1]["macro_roc_auc"] if cres[k]["gate"].accepted.sum() > 50 else np.nan,
                 "macro AUC accepted v2": evaluate_multilabel_model(y_c[acc], pf[acc], TH2)[1]["macro_roc_auc"] if acc.sum() > 50 else np.nan})
GT2 = pd.DataFrame(rows).set_index("input")
fig, ax = plt.subplots(figsize=(10, 4))
GT2[["macro AUC accepted M6", "macro AUC accepted v2"]].plot.barh(ax=ax, color=[PALETTE[0], PALETTE[1]]); ax.invert_yaxis(); ax.set_xlim(0.4, 1)
ax.set_title("macro ROC-AUC on records the gate accepted (empty = fewer than 50 accepted)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
display(GT2.round(3))
print(f"OOD threshold v2 (validation p99): {OOD2:.1f}; clean test records flagged OOD: {(d_test2 > OOD2).mean():.2%}")
""", "i2_gate")
viz("Explanations of the iteration-2 model vs the Milestone 5 CNN (same validation records)", """
ens2 = nets2["cnn_v2"]
pred_v2_val = pcv2 >= TH2
N_IG = 60
ig2_file = ART / "explainability" / "ig_val_v2.npz"
sel2 = {c: np.array([i for i in expl_idx[c] if pred_v2_val[i, k]][:N_IG]) for k, c in enumerate(SUPERCLASSES)}
if ig2_file.exists() and all((np.load(ig2_file)[f"idx_{c}"] == sel2[c]).all() for c in SUPERCLASSES):
    z = np.load(ig2_file); attrs2 = {c: z[f"attr_{c}"].astype(np.float32) for c in SUPERCLASSES}
else:
    attrs2 = {c: attribute(ens2, x_val[sel2[c]], k, steps=UC["ig_steps"])[0] for k, c in enumerate(SUPERCLASSES)}
    np.savez_compressed(ig2_file, **{f"idx_{c}": sel2[c] for c in SUPERCLASSES}, **{f"attr_{c}": attrs2[c].astype(np.float16) for c in SUPERCLASSES})
pos_in_v1 = {c: np.searchsorted(expl_idx[c], sel2[c]) for c in SUPERCLASSES}
rows = []
for k, c in enumerate(SUPERCLASSES):
    rp = [r_peaks(i) for i in sel2[c]]
    ph1 = np.nanmean(phase_shares(attrs[c][pos_in_v1[c]], rp, FS_IN), 0); ph2 = np.nanmean(phase_shares(attrs2[c], rp, FS_IN), 0)
    d1 = deletion_curve(cnn, x_val[sel2[c]], attrs[c][pos_in_v1[c]], k, seed=UC["seed"])
    d2 = deletion_curve(ens2, x_val[sel2[c]], attrs2[c], k, seed=UC["seed"])
    li1, li2 = lead_importance(attrs[c][pos_in_v1[c]]).mean(0), lead_importance(attrs2[c]).mean(0)
    rows.append({"class": c, "records": len(sel2[c]), **{f"{p} share M5": ph1[j] for j, p in enumerate(PHASES_S)},
                 **{f"{p} share v2": ph2[j] for j, p in enumerate(PHASES_S)},
                 "top lead M5": LEADS12[int(li1.argmax())], "top lead v2": LEADS12[int(li2.argmax())],
                 "prob drop top-10% M5": d1["attributed"][0] - d1["attributed"][3], "prob drop top-10% v2": d2["attributed"][0] - d2["attributed"][3],
                 "prob drop random-10% v2": d2["random"][0] - d2["random"][3]})
XP = pd.DataFrame(rows).set_index("class")
fig, ax = plt.subplots(1, 2, figsize=(15, 3.6))
ph_cols = list(PHASES_S)
XP[[f"{p} share v2" for p in ph_cols]].set_axis(ph_cols, axis=1).plot.barh(ax=ax[0], stacked=True, color=PALETTE[:3]); ax[0].invert_yaxis()
ax[0].set_title("iteration 2: share of attribution per beat phase"); ax[0].legend(fontsize=7)
XP[["prob drop top-10% M5", "prob drop top-10% v2", "prob drop random-10% v2"]].plot.barh(ax=ax[1], color=[PALETTE[0], PALETTE[1], "grey"])
ax[1].invert_yaxis(); ax[1].set_title("faithfulness: probability drop after deleting 10% of samples"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(XP.round(3))
""", "i2_explain")
code("""
# The deployed model (config model.deployed) reproduces this section's test predictions from raw recordings
CLM2 = CardioLensModel(cfg, "uncertainty_v2")   # the iteration-2 bundle (deployed until iteration 3)
chk = []
for j in np.random.default_rng(UC["seed"]).choice(len(test["ids_test"]), 10, replace=False):
    eid = int(test["ids_test"][j]); x_raw, meta = load_record(PTB_ROOT / ptb.loc[eid, "filename_hr"])
    o = CLM2.assess(x_raw, meta["fs"], meta["lead_names"], ptb.age[eid], ptb.sex[eid])
    pr = np.array(list(o["probabilities"].values())) if o["accepted"] else np.full(5, np.nan)
    chk.append({"ecg_id": eid, "accepted": o["accepted"], "max |prob diff|": np.nanmax(np.abs(pr - pct2[j])) if o["accepted"] else np.nan,
                "OOD distance diff": abs(o["ood_distance"] - d_test2[j])})
    assert (not o["accepted"]) or np.allclose(pr, pct2[j], atol=1e-3)
    assert abs(o["ood_distance"] - d_test2[j]) < 1e-2
display(pd.DataFrame(chk).set_index("ecg_id"))
print("CardioLensModel (iteration-2 bundle) reproduces the notebook on raw test recordings.")
""")
md("""
### Iteration 2: limitations
* The test fold has now been looked at four times. Every choice in this iteration was fixed on validation first, but
  repeated looks still make the test numbers slightly optimistic; the external datasets in Milestone 9 are the honest check.
* One recipe search, small: two changes and their combination, five seeds of the winner. Wider networks and other
  augmentations were not tried.
* The subclass outputs are trained but not reported or used: they are a training signal only, and subclass labels
  (e.g. RAO/RAE, 99 records in all of PTB-XL) are too rare to evaluate.
* GPU-trained checkpoints: a CPU retrain from the same code and seed gives slightly different weights and scores.
* The HYP screening operating point trades specificity for sensitivity; which point to use is a clinical decision,
  not a modelling one.
""")

# ============================================================ Iteration 3 (printed-page gaps)
md("""
## Iteration 3: training with printed-page gaps

Experiment B′ (section 19) showed that most of the loss on ECG images comes from the page layout, not from
digitisation: a standard 3×4 page prints 2.5 s of 11 leads, and the iteration-2 model, trained on complete 10 s
recordings, reads the gaps as an infarction pattern. Iteration 3 trains on both forms:

* **CNN** (`cnn_aux_crop_print`, five seeds on a Colab GPU): the iteration-2 recipe, with half of every training batch
  replaced by the printed-page version of the same records (`printed_copies`: the same gaps, gap filling and band-pass
  the app applies to a reconstructed page). The best epoch is chosen on full and printed validation records equally.
* **Feature trees**: trained on measurements of both versions (iteration-2 settings; no re-tuning, because the two
  versions of a record would fall on both sides of the CV folds).
* **Blend weight, calibration, thresholds, uncertainty and OOD detector**: refitted on validation rows of both views.
  The Milestone 5 ResNet and Transformer are no longer uncertainty members (they never saw printed pages).

**Decision rule, fixed before the comparison:** deploy iteration 3 if, on validation, it is clearly better on printed
pages (paired 95% interval above zero) and loses at most 0.003 macro ROC-AUC on full recordings.
""")
code("""
from src.digitization.lead_detection import printed_copies
HYB3_DIR, UB3_FILE = MODEL_DIR / "hybrid_v3", MODEL_DIR / "uncertainty_v3" / "uncertainty.joblib"
if REBUILD_MODELS or not (HYB3_DIR / "summary.json").exists():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_fusion_v2.py"), "--recipe", "cnn_aux_crop_print",
                    "--printed", "--out", "hybrid_v3"], check=True)
if REBUILD_MODELS or not UB3_FILE.exists():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "fit_uncertainty.py"), "--hybrid", "hybrid_v3", "--out", "uncertainty_v3"], check=True)
hyb3, UB3 = json.loads((HYB3_DIR / "summary.json").read_text()), load_joblib(UB3_FILE)
hv3 = np.load(HYB3_DIR / "preds_val.npz"); PRV = hv3["printed"]; SEL_V3 = hyb3["selected"]
assert (hv3["ecg_id"][~PRV] == hv2["ecg_id"]).all() and (hv3["ecg_id"][PRV] == hv2["ecg_id"]).all()
feats_pr = build_ptbxl_features(cfg, cache_idx, layout="3x4+1")   # measurements of the printed-page versions
X_pr = tabular(feats_pr, ptb).set_index(feats_pr.ecg_id.values)
x_val_pr = load_model_splits(cfg, ("val",), printed=True)["x_val_printed"]
pv2_pr = candidate_proba(SEL_V2, {"cnn_v2": expit(predict_logits(nets2["cnn_v2"], x_val_pr))}, X_pr.loc[hv2["ecg_id"]],
                         None, HYB2_DIR, hyb2["blend_weight_deep"])
print("iteration-3 CNN members:", hyb3["cnn_v2_members"], "| blend weight of the CNN:", hyb3["blend_weight_deep"],
      "| calibration:", UB3["calibration_method"], "| OOD threshold:", round(UB3["ood_threshold"], 1))
""")
viz("Iteration 3 vs iteration 2 on validation: full recordings and printed-page versions of the same records", """
V3 = {"full recordings": (hv2[SEL_V2], hv3[SEL_V3][~PRV]), "printed pages": (pv2_pr, hv3[SEL_V3][PRV])}
rows, bts = {}, {}
for view, (p2_, p3_) in V3.items():
    for name, p_ in (("iteration 2", p2_), ("iteration 3", p3_)):
        rows[(view, name)] = {**{c: roc_auc_score(y_val[:, k], p_[:, k]) for k, c in enumerate(SUPERCLASSES)},
                              "macro": roc_auc_score(y_val, p_, average="macro"), "mean p(MI) without MI": p_[y_val[:, 1] == 0, 1].mean()}
    bts[view] = paired_bootstrap(y_val, p2_, p3_, n=1000, seed=UC["seed"])
VT = pd.DataFrame(rows).T
fig, ax = plt.subplots(1, 2, figsize=(15, 3.8), sharey=True)
for a_, view in zip(ax, V3):
    VT.loc[view][[*SUPERCLASSES, "macro"]].T.plot.bar(ax=a_, color=[PALETTE[7], PALETTE[0]], width=0.8)
    a_.set_title(view); a_.set_ylim(0.6, 1); a_.tick_params(axis="x", rotation=0); a_.legend(fontsize=7)
ax[0].set_ylabel("validation ROC-AUC"); plt.tight_layout(); plt.show()
display(VT.round(4))
for view, b in bts.items():
    print(f"iteration 3 minus iteration 2, {view} (paired bootstrap):"); display(b.round(4))
I3_PASS = bool(bts["printed pages"].loc["macro", "ci_low"] > 0 and bts["full recordings"].loc["macro", "auc_diff"] >= -0.003)
print("decision rule met:", I3_PASS, "| deployed model (config):", cfg["model"]["deployed"])
assert I3_PASS == (cfg["model"]["deployed"] == "uncertainty_v3")
""", "i3_val")
code("""
# ---- test evaluation of iteration 3 (the fifth use of the PTB-XL test fold; every choice above made on validation) ----
x_test_pr = load_model_splits(cfg, ("test",), printed=True)["x_test_printed"]
nets3 = {a: load_members([MODEL_DIR / c for c in UB3["checkpoints"][a]]) for a in UB3["checkpoints"]}
p_test3 = {a: expit(predict_logits(m, test["x_test"])) for a, m in nets3.items()}
p_test3_pr = {a: expit(predict_logits(m, x_test_pr)) for a, m in nets3.items()}
F_test_pr = X_pr.loc[test["ids_test"]]
p_fin3 = candidate_proba(SEL_V3, p_test3, F_test, None, HYB3_DIR, hyb3["blend_weight_deep"])
np.savez(HYB3_DIR / "preds_test.npz", ecg_id=test["ids_test"], y=y_test, p=p_fin3)
p_fin3_pr = candidate_proba(SEL_V3, p_test3_pr, F_test_pr, None, HYB3_DIR, hyb3["blend_weight_deep"])
p_fin2_pr = candidate_proba(SEL_V2, {"cnn_v2": expit(predict_logits(nets2["cnn_v2"], x_test_pr))}, F_test_pr, None, HYB2_DIR, hyb2["blend_weight_deep"])
pct3, TH3 = apply_calibrators(UB3["calibrators"], p_fin3), UB3["thresholds"]
members_test3 = [p_test3[a] for a in UB3["checkpoints"]] + [candidate_proba("features", p_test3, F_test, None, HYB3_DIR, {})]
U3_test = uncertainty_scores(pct3, TH3, members_test3, UB3["uncertainty_ref"])
ood_net3 = load_model(MODEL_DIR / UB3["ood_model"])[0]
d_test3 = UB3["ood"].score(embeddings(ood_net3, test["x_test"]))
""")
viz("Iteration 3 vs iteration 2 on the PTB-XL test fold: full recordings and printed-page versions", """
T3 = {}
for view, cases in {"full recordings": [("iteration 2", p_fin2, UB2), ("iteration 3", p_fin3, UB3)],
                    "printed pages": [("iteration 2", p_fin2_pr, UB2), ("iteration 3", p_fin3_pr, UB3)]}.items():
    for name, p_raw, ub in cases:
        pc_ = apply_calibrators(ub["calibrators"], p_raw)
        pcls, ov = evaluate_multilabel_model(y_test, pc_, ub["thresholds"])
        T3[(view, name)] = {"macro ROC-AUC": ov["macro_roc_auc"], "macro F1": ov["macro_f1"], "macro sensitivity": ov["macro_sensitivity"],
                            "macro specificity": ov["macro_specificity"], "HYP ROC-AUC": roc_auc_score(y_test[:, 4], p_raw[:, 4]),
                            "MI ROC-AUC": roc_auc_score(y_test[:, 1], p_raw[:, 1]), "mean p(MI) without MI": pc_[y_test[:, 1] == 0, 1].mean()}
T3 = pd.DataFrame(T3).T
bt_full, bt_pr = paired_bootstrap(y_test, p_fin2, p_fin3, n=1000, seed=UC["seed"]), paired_bootstrap(y_test, p_fin2_pr, p_fin3_pr, n=1000, seed=UC["seed"])
fig, ax = plt.subplots(figsize=(11, 3.8))
T3[["macro ROC-AUC", "macro F1", "HYP ROC-AUC", "MI ROC-AUC"]].T.plot.bar(ax=ax, color=[PALETTE[7], PALETTE[0], PALETTE[3], PALETTE[1]], width=0.8)
ax.set_ylim(0.5, 1); ax.tick_params(axis="x", rotation=0); ax.legend([" / ".join(i) for i in T3.index], fontsize=7, ncol=2)
plt.tight_layout(); plt.show()
display(T3.round(4))
print("iteration 3 minus iteration 2, full recordings:"); display(bt_full.round(4))
print("iteration 3 minus iteration 2, printed pages:"); display(bt_pr.round(4))
""", "i3_test")
code("""
# Deployed model from here on (sections 16-20, backend): iteration 3. It reproduces this section from raw recordings.
CLMD = CardioLensModel(cfg)
assert cfg["model"]["deployed"] == "uncertainty_v3"
PD, THD, UD, UDTHR, DD, OODD = pct3, TH3, U3_test[UB3["uncertainty_score"]], UB3["abstain_above"], d_test3, UB3["ood_threshold"]
chk = []
for j in np.random.default_rng(UC["seed"]).choice(len(test["ids_test"]), 10, replace=False):
    eid = int(test["ids_test"][j]); x_raw, meta = load_record(PTB_ROOT / ptb.loc[eid, "filename_hr"])
    o = CLMD.assess(x_raw, meta["fs"], meta["lead_names"], ptb.age[eid], ptb.sex[eid])
    pr = np.array(list(o["probabilities"].values())) if o["accepted"] else np.full(5, np.nan)
    chk.append({"ecg_id": eid, "accepted": o["accepted"], "max |prob diff|": np.nanmax(np.abs(pr - PD[j])) if o["accepted"] else np.nan,
                "uncertainty diff": abs(o["uncertainty"] - UD[j]), "OOD distance diff": abs(o["ood_distance"] - DD[j])})
    assert (not o["accepted"]) or np.allclose(pr, PD[j], atol=1e-3)
    assert abs(o["ood_distance"] - DD[j]) < 1e-2
display(pd.DataFrame(chk).set_index("ecg_id"))
print("CardioLensModel (deployed iteration-3 bundle) reproduces the notebook on raw test recordings.")
""")
md("""
### Iteration 3: limitations
* The PTB-XL test fold has now been used five times. The decision was fixed on validation before this look.
* Training uses a simulated page (`printed_copies`), not digitised images; it is close to, but not identical with,
  what the digitiser produces (mean per-record correlation 0.976–0.999 on spot checks). Section 19 measures the effect on
  real page images.
* Only the 3×4 + rhythm-strip layout is simulated; other layouts (6×2, 12×1) were not trained on.
* Uncertainty now compares the CNN ensemble with the feature trees only (two members), a weaker disagreement signal
  than the four members of iteration 2.
""")

# ============================================================ Section 16
md("""
## 16. Clinical Interpretation

`src/clinical/interpretation.py` turns one `CardioLensModel.assess` result into structured, plain-language findings:
a status (assessed / low confidence / not assessed), the flagged categories with what they can and cannot mean, and
the measurements against adult reference ranges. It never states a diagnosis, never reports a measurement it could not
make reliably, and attaches the no-reassurance statement to every negative result.

⚠️ **Review status:** the wording and reference ranges were drafted from published ECG standards (AHA/ACCF/HRS 2007–2009
recommendations, Fourth Universal Definition of MI) **without clinician input**. They are working assumptions until a
cardiologist reviews them (`docs/clinical_content.md`, `docs/review_packet/`).
""")
code("""
from src.clinical.interpretation import interpret, CATEGORY_INFO, MEASUREMENTS, REVIEW_STATUS
display(pd.DataFrame({c: {"shown as": i["title"], "what it does not mean": i["not_meaning"], "sources": ", ".join(i["sources"])}
                      for c, i in CATEGORY_INFO.items()}).T)
display(pd.DataFrame([{"measurement": m[1], "key": m[0], "low": m[3], "high": m[4], "unit": m[2], "source": m[7]} for m in MEASUREMENTS]))
# the deployed model's outputs on the test fold, in the same structure assess() returns
ft_test = feats.set_index("ecg_id").loc[test["ids_test"]].reset_index()   # `ft` was reused for training rows above
gate_test2 = quality_gate(qt, ft_test, DD, OODD, QRULES, UC["min_qrs_amplitude_mv"])
meas_test = feats.set_index("ecg_id").loc[test["ids_test"]]
def assessed(j):
    acc = bool(gate_test2.accepted[j])
    return {"accepted": acc, "reject_reasons": [r for r in gate_test2.reject_reasons[j].split(";") if r],
            "probabilities": dict(zip(SUPERCLASSES, PD[j].round(4))) if acc else None,
            "positive": dict(zip(SUPERCLASSES, PD[j] >= THD)) if acc else None, "thresholds": dict(zip(SUPERCLASSES, THD)),
            "abstain": acc and UD[j] > UDTHR, "uncertainty": float(UD[j]),
            "measurements": meas_test.iloc[j].to_dict()}
A_test = [assessed(j) for j in range(len(y_test))]
I_test = [interpret(a, ptb.sex[int(e)]) for a, e in zip(A_test, test["ids_test"])]
""")
viz("Interpretation outcomes on the test fold", """
st_ = pd.Series([i["status"] for i in I_test])
nf = np.array([len(i["findings"]) for i in I_test]); ntrue = (y_test[:, 1:] == 1).sum(1)
fig, ax = plt.subplots(1, 3, figsize=(17, 3.6))
st_.value_counts().reindex(["assessed", "low_confidence", "not_assessed"]).plot.bar(ax=ax[0], color=[PALETTE[0], PALETTE[3], PALETTE[7]])
ax[0].set_title("interpretation status"); ax[0].tick_params(axis="x", rotation=0)
pd.crosstab(np.minimum(ntrue, 3), np.minimum(nf, 3)).rename(index={3: "3+"}, columns={3: "3+"}).plot.bar(ax=ax[1], stacked=True, color=PALETTE[:4])
ax[1].set_xlabel("abnormal categories in the label"); ax[1].set_title("flagged findings (colour) vs labelled abnormalities"); ax[1].legend(title="flagged", fontsize=7)
ms = pd.DataFrame([{m["label"]: m["status"] for m in i["measurements"] if m["key"] != "flags"} for i in I_test])
(ms == "unreliable").mean().sort_values().plot.barh(ax=ax[2], color=PALETTE[4]); ax[2].set_title("share of measurements reported as 'not measured reliably'")
plt.tight_layout(); plt.show()
display(st_.value_counts(normalize=True).round(3).to_frame("share"))
norm_only = (y_test[:, 0] == 1) & (ntrue == 0)
print("records labelled normal only:", norm_only.sum(), "| of these shown with >= 1 abnormal finding:", (nf[norm_only] > 0).mean().round(3))
print("records with >= 1 labelled abnormality:", (ntrue > 0).sum(), "| of these with no finding shown:", (nf[ntrue > 0] == 0).mean().round(3))
for j in [int(np.flatnonzero((nf > 0) & (st_ == "assessed").values)[0]), int(np.flatnonzero(st_ == "not_assessed")[0])]:
    i = I_test[j]; print(f"\\n--- test record {int(test['ids_test'][j])} ({i['status']}) ---\\n{i['headline']}\\n{i['summary']}")
""", "m16_interpretation")

# ============================================================ Section 17
md("""
## 17. Urgency Assessment

`src/clinical/urgency_rules.py` is a separate safety layer. Emergency symptoms (chest pain, pain spreading to the arm or
jaw, severe breathlessness, fainting, cold sweat with chest discomfort) give emergency advice **before and without**
any AI processing. Otherwise the highest level among the rules that fire wins: `emergency`, `prompt` (doctor within
24–48 h) or `routine`. There is no "all clear" level, and every output carries the no-reassurance statement.

⚠️ The rules are **working assumptions, not clinician-approved** (no cardiologist was available for this milestone).
Their rationale and basis are listed with each rule in `docs/clinical_content.md`.
""")
code("""
from src.clinical.urgency_rules import assess_urgency, symptom_triage, RULES, SYMPTOMS
display(pd.DataFrame(RULES, columns=["id", "level", "when", "rationale", "basis"]).set_index("id"))
# scenario matrix: every symptom level x typical model outcomes (deterministic)
def fake(pos=(), accepted=True, **m):
    return {"accepted": accepted, "reject_reasons": [] if accepted else ["signal_unusable"], "abstain": False,
            "positive": {c: c in pos for c in SUPERCLASSES} if accepted else None, "measurements": {"hr_bpm": 70.0, "qtc_bazett_ms": 420.0, **m}}
OUTCOMES = {"no finding": fake(["NORM"]), "MI": fake(["MI"]), "STTC": fake(["STTC"]), "CD or HYP": fake(["HYP"]),
            "QTc 520 ms": fake(["NORM"], qtc_bazett_ms=520.0), "HR 35 bpm": fake(["NORM"], hr_bpm=35.0), "not assessed": fake(accepted=False)}
SYMS = {"none": [], "fatigue": ["fatigue"], "palpitations": ["palpitations"], "chest pain": ["chest_pain"]}
display(pd.DataFrame({s: {o: assess_urgency(v, a)["level"] for o, a in OUTCOMES.items()} for s, v in SYMS.items()}))
U_levels = pd.Series([assess_urgency([], a)["level"] for a in A_test])
assert all(assess_urgency(["chest_pain"], a)["level"] == "emergency" for a in A_test[:200])   # symptoms always dominate
assert all(assess_urgency([], a)["no_reassurance"] for a in A_test)
""")
viz("Urgency guidance on the test fold (no symptoms reported), by labelled category", """
lv = ["routine", "prompt", "emergency"]
rows = {}
for k, c in enumerate(SUPERCLASSES):
    m = y_test[:, k] == 1
    if c == "NORM":
        m &= (y_test[:, 1:] == 0).all(1); c = "NORM only"
    rows[c] = U_levels[m].value_counts(normalize=True).reindex(lv).fillna(0)
UL = pd.DataFrame(rows).T
fig, ax = plt.subplots(figsize=(9, 3.6))
UL.plot.barh(ax=ax, stacked=True, color=[PALETTE[0], PALETTE[3], PALETTE[1]]); ax.invert_yaxis(); ax.set_xlim(0, 1)
ax.set_xlabel("share of test records"); ax.legend(fontsize=7, ncol=3); ax.set_title("urgency level without symptoms")
plt.tight_layout(); plt.show()
display(UL.round(3))
print("no rule raises emergency without symptoms (by design); emergencies without symptoms:",
      (U_levels == "emergency").sum(), "emergencies without symptoms")
""", "m17_urgency")

# ============================================================ Section 18
md("""
## 18. Complete Pipeline Integration

`src/pipeline.analyze_image` runs the whole chain on one image or PDF, the same function the backend calls:

ECG image → image preprocessing → lead detection → waveform segmentation → signal reconstruction
(`digitize_image`) → signal preprocessing → feature extraction → deep-learning prediction → uncertainty and quality gate
(`CardioLensModel.assess`) → explainability (`CardioLensModel.explain`) → clinical interpretation → urgency guidance.

Every stage records its status and time; a failing stage stops the analysis with a reason (the backend shows "could not
be assessed") instead of producing an unreliable interpretation. Below: one test-fold record captured three ways, then
the backend API is run on the same file and must return the same numbers.
""")
code("""
from src.pipeline import analyze_image
img_root = cfg["datasets"]["ecg_image_db"]["root"]
tdb = pd.read_csv(META / "targets_ecg_image_db.csv")
d0_test = tdb[(tdb.subset == "D0") & tdb.ptbxl_ecg_id.isin(test["ids_test"]) & (tdb.label_status == "labelled")]
demo = d0_test[(d0_test.MI == 1) | (d0_test.HYP == 1)].sort_values("record_id").iloc[0]
eid = int(demo.ptbxl_ecg_id); jt = int(np.flatnonzero(test["ids_test"] == eid)[0])
age_ = None if ptb.age[eid] > 120 else int(ptb.age[eid])   # PTB-XL codes ages over 89 as 300
runs = {}
for var, kind in [("02", "machine render"), ("04", "colour scan"), ("06", "phone photo")]:
    path = next((img_root / "D0" / demo.record_id).glob(f"{demo.record_id}_{var}.*"))
    runs[kind] = analyze_image(path, CLMD, symptoms=[], age=age_, sex=ptb.sex[eid])
print(f"record {demo.record_id} (PTB-XL {eid}); labels:", [c for c in SUPERCLASSES if demo[c] == 1])
display(pd.DataFrame({k: {s["stage"]: f"{s['status']} ({s.get('seconds', '-')} s)" for s in r["stages"]} | {"result": r["status"]}
                      for k, r in runs.items()}))
""")
viz("One ECG through the full pipeline: detected leads, reconstruction and outputs", """
fig = plt.figure(figsize=(18, 9)); gs = fig.add_gridspec(3, 3, height_ratios=[1.3, 1, 1])
for c_, (kind, r) in enumerate(runs.items()):
    ax = fig.add_subplot(gs[0, c_]); d = r["digitization"]
    if d.get("image") is not None:
        im = d["image"].copy()
        for b in d["lead_boxes"]:
            cv2.rectangle(im, (b["x0"], b["y0"]), (b["x1"], b["y1"]), (40, 120, 220), 4)
        ax.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
    ax.set_title(f"{kind}: {d['status']}, {d['leads_reconstructed']} leads"); ax.axis("off")
x_true, meta_true = load_record(PTB_ROOT / ptb.loc[eid, "filename_hr"])
for r_, lead in enumerate(["II", "V2"]):
    ax = fig.add_subplot(gs[1 + r_, :]); li = LEADS12.index(lead); t = np.arange(5000) / 500
    ax.plot(t, x_true[:5000, li], color="black", lw=1.2, label="original WFDB signal")
    for (kind, r), col in zip(runs.items(), [PALETTE[0], PALETTE[1], PALETTE[3]]):
        if r["digitization"].get("signal") is not None:
            ax.plot(t, r["digitization"]["signal"][:, li], lw=0.8, color=col, alpha=0.85, label=kind)
    ax.set_ylabel(f"{lead} (mV)"); ax.legend(fontsize=7, ncol=4, loc="upper right")
ax.set_xlabel("time (s)"); plt.tight_layout(); plt.show()
rows = {"original signal (notebook, Experiment A)": dict(zip(SUPERCLASSES, PD[jt].round(3)))}
for kind, r in runs.items():
    a = r["assessment"]
    rows[kind] = (a["probabilities"] if a and a["accepted"] else {c: np.nan for c in SUPERCLASSES}) | \
                 {"status": r["status"], "headline": (r["interpretation"] or {}).get("headline", r["reason"]), "urgency": r["urgency"]["level"]}
display(pd.DataFrame(rows).T)
""", "m18_pipeline")
code("""
# Consistency: the backend API returns exactly what the pipeline returns for the same file and configuration
import os, tempfile, time as _t
from fastapi.testclient import TestClient
os.environ["CARDIOLENS_STORAGE_DIR"] = tempfile.mkdtemp()
from backend.main import create_app
src_file = next((img_root / "D0" / demo.record_id).glob(f"{demo.record_id}_02.*"))
with TestClient(create_app()) as api_client:
    aid = api_client.post("/api/ecg/upload", files={"file": (src_file.name, src_file.read_bytes(), "image/png")}).json()["analysis_id"]
    api_client.post("/api/ecg/analyze", json={"analysis_id": aid, "age": age_, "sex": "female" if ptb.sex[eid] == 1 else "male"})
    while (res_api := api_client.get(f"/api/ecg/results/{aid}").json())["status"] in ("queued", "running"):
        _t.sleep(0.5)
p_api = res_api["result"]["assessment"]["probabilities"]; p_nb = runs["machine render"]["assessment"]["probabilities"]
display(pd.DataFrame({"notebook pipeline": p_nb, "backend API": p_api}))
assert all(abs(p_api[c] - p_nb[c]) < 1e-6 for c in SUPERCLASSES) and res_api["result"]["urgency"]["level"] == runs["machine render"]["urgency"]["level"]
print("Backend and notebook produce identical predictions, interpretation status and guidance for the same input.")
""")

# ============================================================ Section 19
md("""
## 19. Research Experiments (Milestone 9: validation)

> *How reliably can multiple cardiac abnormalities be identified from real-world ECG images using image-to-signal
> reconstruction and uncertainty-aware deep learning?*

All runs below score the **deployed model (iteration 3)** through the same code the backend uses
(`scripts/run_validation.py`, results cached in `artifacts/validation/<bundle>/`). The same runs for the iteration-2
model, which was deployed when this section was first written, are shown alongside: Experiment B′ below found its
printed-layout weakness, which iteration 3 addresses. Nothing is trained or tuned on these data, except the
Experiment C image model, which is trained on training-split pages only.

| Experiment | Data | What is compared |
|---|---|---|
| A: original signals | PTB-XL test fold (2,158 records) | reference (section "Iteration 2") |
| B: reconstructed signals | every ECG-Image-Database D0 page of the PTB-XL test-fold records (110 records × 12 capture variants) | same records, original vs rebuilt signal |
| C: direct image classification | D0 pages; 2D CNN trained on training-split pages (`scripts/train_image_model.py`) | same test pages as B |
| D: image robustness | 60 test-fold machine renders × 7 degradations × 2 severities (`src/evaluation/image_corruptions.py`) | against the clean render |
| E: uncertainty | all of the above + external data | abstention / rejection vs error |
| External | Chapman-Shaoxing signals (6,000 random labelled records; China) and ECG-Image-Database D1 pages (Emory, USA; 300 records × 3 variants) | against PTB-XL test |

**Labels on external data.** Chapman-Shaoxing and D1 use other coding systems; many records carry codes with no
superclass (e.g. sinus bradycardia, atrial fibrillation). An absent superclass is therefore **not** treated as a
confirmed negative: each class is scored as *records labelled with the class* versus *records labelled normal*
("class vs normal" ROC-AUC). The same measure is computed on PTB-XL for comparison.

**Patient-level separation.** Every D0 page inherits the PTB-XL patient split of its source record, so all capture
variants of an ECG are on the same side; Experiment C trains on training-split pages only.
""")
code("""
VAL_DIR = ART / "validation" / cfg["model"]["deployed"]
need = [VAL_DIR / f"{p}.csv" for p in ("expB", "external_images", "robustness", "chapman")]
if REBUILD_MODELS or not all(p.exists() for p in need):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_validation.py")], check=True)
IMG_DIR = MODEL_DIR / "image_cnn"
if REBUILD_MODELS or not (IMG_DIR / "preds_test.npz").exists():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "train_image_model.py")], check=True)
EB = pd.read_csv(VAL_DIR / "expB.csv", dtype={"variant": str}); EX = pd.read_csv(VAL_DIR / "external_images.csv", dtype={"variant": str})
VAL2 = ART / "validation" / "uncertainty_v2"   # iteration-2 model, same runs (scripts/run_validation.py --bundle uncertainty_v2)
if REBUILD_MODELS or not all((VAL2 / f"{p}.csv").exists() for p in ("expB", "external_images", "robustness", "chapman")):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "run_validation.py"), "--bundle", "uncertainty_v2"], check=True)
EB2, EX2 = pd.read_csv(VAL2 / "expB.csv", dtype={"variant": str}), pd.read_csv(VAL2 / "external_images.csv", dtype={"variant": str})
RB2, CH2 = pd.read_csv(VAL2 / "robustness.csv"), pd.read_csv(VAL2 / "chapman.csv")
RB = pd.read_csv(VAL_DIR / "robustness.csv"); CH = pd.read_csv(VAL_DIR / "chapman.csv")
PC = [f"p_{c}" for c in SUPERCLASSES]
VARIANT_NAME = {"01": "PDF render", "02": "PNG render", "15": "PNG render, green grid", "14": "PDF, green grid", "04": "colour scan",
                "12": "colour scan 2", "05": "B&W scan", "13": "B&W scan 2", "06": "phone photo", "10": "phone photo 2",
                "11": "phone photo 3", "07": "photo of monitor"}

def macro_auc_safe(y, p):
    ks = [k for k in range(y.shape[1]) if 0 < y[:, k].sum() < len(y)]
    return np.mean([roc_auc_score(y[:, k], p[:, k]) for k in ks]) if ks else np.nan

def vs_normal(y, p, min_pos=10):
    # class k: records labelled k vs records labelled NORM and nothing else (absent labels are not negatives)
    norm = (y[:, 0] == 1) & (y[:, 1:].sum(1) == 0)
    out = {}
    for k, c in enumerate(SUPERCLASSES[1:], 1):
        pos = y[:, k] == 1
        out[c] = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(norm.sum())], np.r_[p[pos, k], p[norm, k]]) if pos.sum() >= min_pos and norm.sum() >= min_pos else np.nan
    out["NORM vs any labelled abnormality"] = roc_auc_score(norm[norm | (y[:, 1:].sum(1) > 0)], p[norm | (y[:, 1:].sum(1) > 0), 0])
    return out
test_pos = pd.Series(np.arange(len(test["ids_test"])), index=test["ids_test"])
""")
viz("Experiment A vs B: original vs reconstructed signals of the same test-fold records, by capture type", """
rows = []
for v, g in EB.groupby("variant"):
    acc = g[g.status == "complete"]
    j = test_pos.loc[acc.ptbxl_ecg_id].values
    yb = acc[SUPERCLASSES].values
    g2 = EB2[EB2.variant == v]; acc2 = g2[g2.status == "complete"]
    rows.append({"variant": v, "capture": VARIANT_NAME.get(v, v), "pages": len(g), "digitised (grid + layout)": (g.dig_status == "ok").mean(),
                 "assessed, iteration 2": (g2.status == "complete").mean(),
                 "macro AUC, B (iteration 2)": macro_auc_safe(acc2[SUPERCLASSES].values, acc2[PC].values) if len(acc2) >= 30 else np.nan,
                 "assessed (passed gate)": (g.status == "complete").mean(), "abstained (of assessed)": acc.abstain.mean() if len(acc) else np.nan,
                 "macro AUC, B (reconstructed)": macro_auc_safe(yb, acc[PC].values) if len(acc) >= 30 else np.nan,
                 "macro AUC, A (original, same records)": macro_auc_safe(yb, PD[j]) if len(acc) >= 30 else np.nan})
AB = pd.DataFrame(rows).set_index("variant").sort_values("assessed (passed gate)", ascending=False)
acc_all = EB[EB.status == "complete"]; j_all = test_pos.loc[acc_all.ptbxl_ecg_id].values
bt_ab = paired_bootstrap(acc_all[SUPERCLASSES].values, PD[j_all], acc_all[PC].values, n=500, seed=UC["seed"])
fig, ax = plt.subplots(1, 2, figsize=(17, 4.2))
AB[["digitised (grid + layout)", "assessed (passed gate)"]].set_index(AB.capture).plot.barh(ax=ax[0], color=[PALETTE[7], PALETTE[0]])
ax[0].invert_yaxis(); ax[0].set_xlim(0, 1); ax[0].set_title("share of pages processed"); ax[0].legend(fontsize=7)
AB[["macro AUC, A (original, same records)", "macro AUC, B (iteration 2)", "macro AUC, B (reconstructed)"]].set_index(AB.capture).plot.barh(ax=ax[1], color=["black", PALETTE[7], PALETTE[1]])
ax[1].invert_yaxis(); ax[1].set_xlim(0.5, 1); ax[1].set_title("macro ROC-AUC on assessed pages (variants with >= 30)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(AB.round(3))
print("all assessed pages pooled: B minus A per class (paired bootstrap):"); display(bt_ab.round(4))
""", "m19_ab")
md("""
**Experiment B′: what the page layout alone costs.** A standard 3×4 page prints each lead for 2.5 s (only lead II
has a 10 s rhythm strip). Scoring the *original* signals of the same records cut to exactly what such a page shows
(`printed_view`, no digitisation error at all) separates the two causes of the A → B drop: missing signal versus
reconstruction error. Run first on the iteration-2 model (trained on complete 10 s recordings only), this experiment
is what led to iteration 3; both models are shown.
""")
viz("Experiment B′: original signals, full vs cut to the printed 3×4 layout", """
from src.digitization.lead_detection import printed_view
rows = []
for e in sorted(set(EB.ptbxl_ecg_id.astype(int))):
    x, h = load_record(PTB_ROOT / ptb.loc[e, "filename_hr"])
    ag = None if ptb.age[e] > 120 else ptb.age[e]
    for view, xv in (("full 10 s", x), ("printed layout", printed_view(x, 500.0, LEADS12))):
        for model_name, mdl in (("iteration 2", CLM2), ("iteration 3", CLMD)):
            a = mdl.assess(xv, 500.0, LEADS12, ag, ptb.sex[e])
            rows.append({"ptbxl_ecg_id": e, "view": f"{model_name}: {view}", "accepted": a["accepted"],
                         **{f"p_{c}": (a["probabilities"] or {}).get(c, np.nan) for c in SUPERCLASSES}})
LV = pd.DataFrame(rows)
ok = LV.groupby("ptbxl_ecg_id").accepted.all(); ok = ok[ok].index
yl = EB.drop_duplicates("ptbxl_ecg_id").set_index("ptbxl_ecg_id").loc[ok, SUPERCLASSES].values
res = {}
for view, g in LV[LV.ptbxl_ecg_id.isin(ok)].groupby("view"):
    pv = g.set_index("ptbxl_ecg_id").loc[ok, PC].values
    res[view] = {**{c: roc_auc_score(yl[:, k], pv[:, k]) for k, c in enumerate(SUPERCLASSES)}, "macro": macro_auc_safe(yl, pv),
                 "mean p(MI) without MI label": pv[yl[:, 1] == 0, 1].mean()}
for model_name, eb in (("iteration 2", EB2), ("iteration 3", EB)):
    b_acc = eb[(eb.status == "complete") & eb.ptbxl_ecg_id.isin(ok)]
    res[f"{model_name}: reconstructed pages (B)"] = {**{c: roc_auc_score(b_acc[c], b_acc[f"p_{c}"]) for c in SUPERCLASSES},
                                                     "macro": macro_auc_safe(b_acc[SUPERCLASSES].values, b_acc[PC].values),
                                                     "mean p(MI) without MI label": b_acc.p_MI[b_acc.MI == 0].mean()}
LB = pd.DataFrame(res).T[["NORM", "MI", "STTC", "CD", "HYP", "macro", "mean p(MI) without MI label"]]
fig, ax = plt.subplots(figsize=(11, 3.8))
LB = LB.loc[sorted(LB.index, key=lambda i: (i.split(":")[1], i))]
LB[["NORM", "MI", "STTC", "CD", "HYP", "macro"]].T.plot.bar(ax=ax, color=["#999999", "black", PALETTE[7], PALETTE[3], PALETTE[4], PALETTE[1]], width=0.85)
ax.set_ylim(0.5, 1); ax.set_ylabel("ROC-AUC"); ax.tick_params(axis="x", rotation=0); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
print(f"records accepted in both views: {len(ok)} of {LV.ptbxl_ecg_id.nunique()}"); display(LB.round(3))
""", "m19_layout")
viz("Experiment C: direct image classification vs reconstruction (same test pages)", """
zc = np.load(IMG_DIR / "preds_test.npz", allow_pickle=True)
C = pd.DataFrame({"record_id": zc["record_id"], "variant": zc["variant"]}).assign(**{f"c_{c}": zc["p"][:, k] for k, c in enumerate(SUPERCLASSES)})
C[SUPERCLASSES] = zc["y"]
img_sum = json.loads((IMG_DIR / "summary.json").read_text())
M = EB.merge(C[["record_id", "variant", *[f"c_{c}" for c in SUPERCLASSES]]], on=["record_id", "variant"], how="left")
rows = []
for v, g in M.groupby("variant"):
    a_ = g[g.status == "complete"]; yv, ya = g[SUPERCLASSES].values, a_[SUPERCLASSES].values
    cc = [f"c_{c}" for c in SUPERCLASSES]
    rows.append({"capture": VARIANT_NAME.get(v, v), "pages": len(g), "C: all pages": macro_auc_safe(yv, g[cc].values),
                 "C: pages B assessed": macro_auc_safe(ya, a_[cc].values) if len(a_) >= 30 else np.nan,
                 "B: assessed pages": macro_auc_safe(ya, a_[PC].values) if len(a_) >= 30 else np.nan, "B coverage": len(a_) / len(g)})
CB = pd.DataFrame(rows).set_index("capture")
fig, ax = plt.subplots(figsize=(11, 4.2))
CB[["C: all pages", "C: pages B assessed", "B: assessed pages"]].plot.barh(ax=ax, color=[PALETTE[4], PALETTE[2], PALETTE[1]])
ax.invert_yaxis(); ax.set_xlim(0.4, 1); ax.set_xlabel("macro ROC-AUC (test pages)"); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
display(CB.round(3))
print("image CNN:", {k: img_sum[k] for k in ("best_epoch", "val_macro_auc", "n")}, "| pooled test macro AUC, all pages:",
      round(macro_auc_safe(C[SUPERCLASSES].values, C[[f'c_{c}' for c in SUPERCLASSES]].values), 4))
""", "m19_c")
viz("Experiment D: robustness to image degradations (60 test-fold renders)", """
from src.evaluation.image_corruptions import KINDS as IKINDS
clean = RB[RB.kind == "clean"].set_index("record_id")
rows = []
for (k, s), g in RB[RB.kind != "clean"].groupby(["kind", "severity"]):
    g = g.set_index("record_id"); both = g.index[(g.status == "complete") & (clean.loc[g.index].status == "complete")]
    pc_, pd_ = clean.loc[both, PC].values, g.loc[both, PC].values
    rows.append({"degradation": k, "severity": s, "assessed": (g.status == "complete").mean(), "digitised": (g.dig_status == "ok").mean(),
                 "mean |Δp| vs clean": np.abs(pd_ - pc_).mean() if len(both) else np.nan,
                 "decisions unchanged vs clean": ((pd_ >= THD) == (pc_ >= THD)).all(1).mean() if len(both) else np.nan,
                 "top reject reason": g.reject_reasons.dropna().str.split(";").explode().value_counts().index[0] if g.reject_reasons.notna().any() else
                                      (g.dig_status[g.dig_status != "ok"].value_counts().index[0] if (g.dig_status != "ok").any() else "")})
RD = pd.DataFrame(rows)
print(f"clean renders assessed: {(clean.status == 'complete').mean():.2f}")
fig, ax = plt.subplots(1, 2, figsize=(16, 4))
RD.pivot(index="degradation", columns="severity", values="assessed").plot.barh(ax=ax[0], color=[PALETTE[0], PALETTE[1]])
ax[0].set_xlim(0, 1); ax[0].set_title("share assessed (1 = mild, 2 = strong)"); ax[0].legend(title="severity", fontsize=7)
RD.pivot(index="degradation", columns="severity", values="decisions unchanged vs clean").plot.barh(ax=ax[1], color=[PALETTE[0], PALETTE[1]])
ax[1].set_xlim(0, 1); ax[1].set_title("records whose 5 decisions match the clean render (assessed in both)"); ax[1].legend(title="severity", fontsize=7)
plt.tight_layout(); plt.show()
display(RD.set_index(["degradation", "severity"]).round(3))
""", "m19_d")
viz("External validation: Chapman-Shaoxing signals and D1 (Emory) pages vs the PTB-XL test fold", """
ok_ch = CH[CH.accepted]
EXT = {"PTB-XL test (signals)": vs_normal(y_test[gate_test2.accepted.values], PD[gate_test2.accepted.values]),
       "Chapman-Shaoxing (signals)": vs_normal(ok_ch[SUPERCLASSES].values, ok_ch[PC].values)}
for v in ["01", "04", "06"]:
    g = EX[(EX.variant == v) & (EX.status == "complete")]
    EXT[f"D1 Emory: {VARIANT_NAME[v]}"] = vs_normal(g[SUPERCLASSES].values, g[PC].values)
EXT = pd.DataFrame(EXT).T
cov = {"PTB-XL test (signals)": (gate_test2.accepted.mean(), (UD[gate_test2.accepted.values] > UDTHR).mean(), (DD > OODD).mean()),
       "Chapman-Shaoxing (signals)": (CH.accepted.mean(), ok_ch.abstain.mean(), (CH.ood_distance > OODD).mean())}
for v in ["01", "04", "06"]:
    g = EX[EX.variant == v]; a_ = g[g.status == "complete"]
    cov[f"D1 Emory: {VARIANT_NAME[v]}"] = ((g.status == "complete").mean(), a_.abstain.mean(), (g.ood_distance > OODD).mean())
EXT[["assessed", "abstained (of assessed)", "OOD flagged"]] = pd.DataFrame(cov, index=["a", "b", "c"]).T.values
EXT["records"] = [len(y_test), len(CH)] + [int((EX.variant == v).sum()) for v in ["01", "04", "06"]]
fig, ax = plt.subplots(1, 2, figsize=(17, 4))
EXT[["MI", "STTC", "CD", "HYP"]].plot.bar(ax=ax[0], color=[CLASS_COLORS.get(c) for c in ["MI", "STTC", "CD", "HYP"]], width=0.8)
ax[0].set_ylim(0.5, 1); ax[0].set_ylabel("class vs normal ROC-AUC"); ax[0].tick_params(axis="x", rotation=20); ax[0].legend(fontsize=7, ncol=4)
EXT[["assessed", "abstained (of assessed)", "OOD flagged"]].plot.bar(ax=ax[1], color=[PALETTE[0], PALETTE[3], PALETTE[1]], width=0.8)
ax[1].set_ylim(0, 1); ax[1].tick_params(axis="x", rotation=20); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(EXT.round(3))
print("Chapman reject reasons:", CH.reject_reasons.dropna().str.split(";").explode().value_counts().to_dict())
print("Chapman positives per class among accepted:", {c: int(ok_ch[c].sum()) for c in SUPERCLASSES})
""", "m19_external")
viz("Experiment E: does the system know when not to answer? (all evaluation sets)", """
def known_errors(df, probs, th):
    # decision errors only where the label is informative: labelled classes are positives; a normal-only record makes every abnormal class a negative
    y = df[SUPERCLASSES].values; norm = (y[:, 0] == 1) & (y[:, 1:].sum(1) == 0)
    known = (y == 1) | norm[:, None]
    wrong = ((probs >= th) != (y == 1)) & known
    return wrong.sum(1) / np.maximum(known.sum(1), 1), known.any(1)
rows = []
sets = {"PTB-XL test": (pd.DataFrame(y_test[gate_test2.accepted.values], columns=SUPERCLASSES).assign(abstain=(UD > UDTHR)[gate_test2.accepted.values]), PD[gate_test2.accepted.values]),
        "Exp. B pages": (EB[EB.status == "complete"], EB[EB.status == "complete"][PC].values),
        "Chapman-Shaoxing": (ok_ch, ok_ch[PC].values), "D1 Emory pages": (EX[EX.status == "complete"], EX[EX.status == "complete"][PC].values)}
for name, (df, pr) in sets.items():
    e, k_ = known_errors(df, pr, THD); ab = df.abstain.values.astype(bool)
    rows.append({"set": name, "assessed records": len(df), "abstained": ab.mean(), "error, answered": e[~ab & k_].mean(), "error, abstained": e[ab & k_].mean(),
                 })
ER = pd.DataFrame(rows).set_index("set")
rej = {"PTB-XL test": 1 - gate_test2.accepted.mean(), "Exp. B pages": (EB.status != "complete").mean(),
       "Chapman-Shaoxing": 1 - CH.accepted.mean(), "D1 Emory pages": (EX.status != "complete").mean(),
       "Exp. D strong degradations": (RB[RB.severity == 2].status != "complete").mean()}
fig, ax = plt.subplots(1, 2, figsize=(15, 3.8))
pd.Series(rej).plot.barh(ax=ax[0], color=PALETTE[7]); ax[0].set_xlim(0, 1); ax[0].invert_yaxis(); ax[0].set_title("share not assessed (stopped or rejected)")
ER[["error, answered", "error, abstained"]].plot.barh(ax=ax[1], color=[PALETTE[0], PALETTE[1]]); ax[1].invert_yaxis(); ax[1].set_title("decision error (informative labels only)"); ax[1].legend(fontsize=7)
plt.tight_layout(); plt.show()
display(ER.round(3)); display(pd.Series(rej, name="not assessed").round(3).to_frame())
""", "m19_e")
viz("Iteration 2 vs iteration 3 on every evaluation set (same pages and records)", """
def pooled(df):
    a_ = df[df.status == "complete"]
    return a_, (df.status == "complete").mean()
cmp = {}
for model_name, eb, ex, ch, rb in (("iteration 2", EB2, EX2, CH2, RB2), ("iteration 3", EB, EX, CH, RB)):
    a_, cov = pooled(eb)
    cmp[(model_name, "D0 test pages: macro AUC")] = macro_auc_safe(a_[SUPERCLASSES].values, a_[PC].values)
    cmp[(model_name, "D0 test pages: assessed")] = cov
    a_, cov = pooled(ex)
    cmp[(model_name, "D1 Emory pages: class vs normal, mean")] = np.nanmean([v for k, v in vs_normal(a_[SUPERCLASSES].values, a_[PC].values).items() if k in ("MI", "STTC", "CD", "HYP")])
    cmp[(model_name, "D1 Emory pages: assessed")] = cov
    ok_ = ch[ch.accepted]
    cmp[(model_name, "Chapman signals: class vs normal, mean")] = np.nanmean([v for k, v in vs_normal(ok_[SUPERCLASSES].values, ok_[PC].values).items() if k in ("MI", "STTC", "CD", "HYP")])
    cmp[(model_name, "Chapman signals: assessed")] = ch.accepted.mean()
    cmp[(model_name, "D0 renders, strong degradations: assessed")] = (rb[rb.severity == 2].status == "complete").mean()
CMP = pd.Series(cmp).unstack(0)
fig, ax = plt.subplots(figsize=(11, 4))
CMP.plot.barh(ax=ax, color=[PALETTE[7], PALETTE[0]]); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.legend(fontsize=7)
plt.tight_layout(); plt.show()
display(CMP.round(3))
""", "m19_v2v3")
code("""
# Failure analysis and cardiologist review packet (docs/review_packet/): the cases a clinician should see first
RP = ROOT / "docs" / "review_packet"; RP.mkdir(parents=True, exist_ok=True)
acc_m = gate_test2.accepted.values
rows = []
for j in range(len(y_test)):
    if not acc_m[j]:
        kind = "rejected by quality gate"
    else:
        fn = [c for k, c in enumerate(SUPERCLASSES) if y_test[j, k] == 1 and PD[j, k] < THD[k] and c != "NORM"]
        fp = [c for k, c in enumerate(SUPERCLASSES) if y_test[j, k] == 0 and PD[j, k] >= THD[k] and c != "NORM"]
        kind = "false negative: " + ",".join(fn) if fn else ("false positive: " + ",".join(fp) if fp else ("abstained" if A_test[j]["abstain"] else "correct"))
    rows.append({"ptbxl_ecg_id": int(test["ids_test"][j]), "case_type": kind, "labels": ",".join(c for k, c in enumerate(SUPERCLASSES) if y_test[j, k]),
                 **{f"p_{c}": round(float(PD[j, k]), 3) for k, c in enumerate(SUPERCLASSES)}, "uncertainty": round(float(UD[j]), 3),
                 "reject_reasons": gate_test2.reject_reasons[j], "headline_shown": I_test[j]["headline"],
                 "urgency_no_symptoms": U_levels[j], "reviewer_agrees_with_label": "", "reviewer_agrees_with_output": "", "reviewer_comment": ""})
CASES = pd.DataFrame(rows)
rng_ = np.random.default_rng(UC["seed"])
pick = pd.concat([g.sample(min(len(g), 15), random_state=UC["seed"]) for _, g in CASES[CASES.case_type != "correct"].groupby(CASES.case_type.str.split(":").str[0])]
                 + [CASES[CASES.case_type == "correct"].sample(15, random_state=UC["seed"])])
pick.to_csv(RP / "cases_ptbxl_test.csv", index=False)
FA = CASES.case_type.str.split(":").str[0].value_counts().to_frame("test records")
FA["share"] = FA["test records"] / len(CASES)
fn_cls = CASES.case_type[CASES.case_type.str.startswith("false negative")].str.split(": ").str[1].str.split(",").explode().value_counts()
display(FA.round(3)); print("false negatives by class (records):", fn_cls.to_dict())
print(f"review packet: {len(pick)} cases written to docs/review_packet/cases_ptbxl_test.csv (public PTB-XL ids only)")
""")

# ============================================================ Section 20
md("""
## 20. Final Research Results

The tables below are assembled from the results computed above (nothing is re-estimated here). The written summary
follows the tables.
""")
code("""
tD_, oD_ = evaluate_multilabel_model(y_test, PD, THD)   # deployed model (iteration 3)
final = pd.DataFrame({
    "PTB-XL test, original signals (A)": {"macro ROC-AUC": oD_["macro_roc_auc"], "macro F1": oD_["macro_f1"], "HYP sensitivity": tD_.sensitivity["HYP"],
                                          "assessed": gate_test2.accepted.mean()},
    "PTB-XL test, printed-page versions (B′ on the full test fold)": {"macro ROC-AUC": T3.loc[("printed pages", "iteration 3"), "macro ROC-AUC"],
                                                                     "macro F1": T3.loc[("printed pages", "iteration 3"), "macro F1"]},
    "D0 pages, reconstructed (B), pooled": {"macro ROC-AUC": macro_auc_safe(acc_all[SUPERCLASSES].values, acc_all[PC].values),
                                            "assessed": (EB.status == "complete").mean()},
    "D0 pages, direct image CNN (C), pooled": {"macro ROC-AUC": macro_auc_safe(C[SUPERCLASSES].values, C[[f"c_{c}" for c in SUPERCLASSES]].values), "assessed": 1.0},
    "Chapman-Shaoxing signals (external), class vs normal mean": {"macro ROC-AUC": EXT.loc["Chapman-Shaoxing (signals)", ["MI", "STTC", "CD", "HYP"]].mean(),
                                                                  "assessed": CH.accepted.mean()},
}).T
display(final.round(3))
""")
md(OBS.get("s20_text", "_(pending: run notebook)_"))

md("## Milestone 1 summary\n\n" + OBS.get("summary", "_(pending)_"))
md("## Milestone 2 summary\n\n" + OBS.get("summary_m2", "_(pending)_"))
md("## Milestone 3 summary\n\n" + OBS.get("summary_m3", "_(pending)_"))
md("## Milestone 4 summary\n\n" + OBS.get("summary_m4", "_(pending)_"))
md("## Milestone 5 summary\n\n" + OBS.get("summary_m5", "_(pending)_"))
md("## Milestone 6 summary\n\n" + OBS.get("summary_m6", "_(pending)_"))
md("## Iteration 2 summary\n\n" + OBS.get("summary_i2", "_(pending)_"))
md("## Milestone 7 summary\n\n" + OBS.get("summary_m7", "_(pending)_"))
md("## Milestone 8 summary\n\n" + OBS.get("summary_m8", "_(pending)_"))
md("## Milestone 9 summary\n\n" + OBS.get("summary_m9", "_(pending)_"))
md("## Iteration 3 summary\n\n" + OBS.get("summary_i3", "_(pending)_"))

nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3 (ipykernel)", "language": "python"},
    "language_info": {"name": "python"}})
out = ROOT / "notebooks" / "CardioLens_Complete_ML_Pipeline.ipynb"
if "--execute" in sys.argv:
    from nbclient import NotebookClient
    NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(out.parent)}}).execute()
    home = str(Path.home())  # warnings print absolute paths: keep the user's home folder out of the committed notebook
    for c in nb.cells:
        for o in c.get("outputs", []):
            if "text" in o:
                o["text"] = o["text"].replace(home, "~").replace(home.replace("\\", "/"), "~")
elif "--keep-outputs" in sys.argv:  # text-only rebuild: reuse outputs of code cells whose source is unchanged
    old = {c.source: c for c in nbformat.read(out, as_version=4).cells if c.cell_type == "code"}
    missing = [c for c in nb.cells if c.cell_type == "code" and c.source not in old]
    assert not missing, f"{len(missing)} code cells changed: run with --execute"
    for c in nb.cells:
        if c.cell_type == "code":
            c.outputs, c.execution_count = old[c.source].outputs, old[c.source].execution_count
nbformat.write(nb, out)
print("wrote", out, len(cells), "cells")
