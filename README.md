# CardioLens

Research prototype for AI-assisted analysis of 12-lead ECG **images**: image → reconstructed signal → multi-label
detection of five PTB-XL superclasses (NORM, MI, STTC, CD, HYP) with explanations, uncertainty and cautious
follow-up guidance (drafted from guidelines; clinician review pending).

> ⚠️ Not a medical device. Outputs are potential ECG findings, not diagnoses. A negative result never rules out
> heart disease. Do not use it for clinical decisions without clinical validation and regulatory assessment.

## Architecture: one source of truth

```
src/  (all reusable logic)  →  notebooks/CardioLens_Complete_ML_Pipeline.ipynb  (research)
                            →  src/pipeline.py  →  backend/ (FastAPI)  →  frontend/ (React)
```
The notebook only **imports** from `src/`; it never re-implements pipeline logic.

## Status

| Milestone | State |
|---|---|
| 1. Dataset exploration, inventory, label mapping | ✅ done (notebook runs clean in a fresh kernel; mappings pending clinician review) |
| 2. Signal cleaning, quality control, leakage-safe splits | ✅ done (sections 5–6) |
| 3. ECG image processing: correction, layout, leads, waveform segmentation | ✅ done (sections 7–8; classical OpenCV, see limitations) |
| 4. Image-to-signal reconstruction (calibration, mV/s signal, reference comparison) | ✅ done (section 9) |
| 5. Feature extraction; multi-label models: CNN, ResNet, Transformer; tuning, thresholds, evaluation | ✅ done (sections 10–13) |
| 6. Explainability (Integrated Gradients) and uncertainty: calibration, OOD, quality gate, selective prediction | ✅ done (sections 14–15) |
| Iteration 2 (revisits 5–6): v2 measurements, GPU-trained CNN ensemble, refitted fusion and uncertainty | ✅ done; superseded by iteration 3 |
| 7. Clinical interpretation and urgency rules | ✅ done (sections 16–17); **working assumptions, no cardiologist review yet** |
| 8. Pipeline, FastAPI backend, React frontend | ✅ done (section 18; API = notebook, checked) |
| 9. Validation: experiments A–E, external data, failure analysis, docs | ✅ done (sections 19–20, `docs/`); clinician review pending |
| Iteration 3: training with printed-page gaps (fix for the main Milestone 9 finding) | ✅ done; deployed (`model.deployed = "uncertainty_v3"`) |
| 10. Deployment | not started |

## Setup

```bash
pip install -r requirements.txt
python -m pytest tests          # unit tests, no dataset needed
python scripts/build_notebook.py --execute   # regenerate + execute the master notebook
jupyter lab notebooks/CardioLens_Complete_ML_Pipeline.ipynb
```

If the data is not in `./data`, set the environment variable `CARDIOLENS_DATA_DIR` (absolute, or relative to
the project root; see `.env.example` for the name; `.env` files are not auto-loaded).

The first run of the notebook with `REBUILD_INVENTORY = True` (or with no cache present) scans every dataset file. On a
OneDrive-synced folder this takes a long time. Results are cached in `data/metadata/`.

## Data (not committed)

Folder names are mapped to datasets in `configs/default.toml`:

| Config name | Folder under `data/` | Dataset | Licence |
|---|---|---|---|
| `ptbxl` | `ptb-xl-1.0.3/…` | PTB-XL 1.0.3 | CC BY 4.0 |
| `chapman_shaoxing` | `ecg-arrhythmia-1.0.0/…` | Chapman-Shaoxing / Ningbo, 45,152 records | CC BY 4.0 |
| `ecg_image_db` | `chapman/` ⚠️ | ECG-Image-Database (D0 = PTB-XL subset, D1 = Emory, D2 = Ahus) | see paper; PTB-XL part CC BY 4.0 |

⚠️ `data/chapman/` holds the **ECG-Image-Database**, not Chapman-Shaoxing.

### Known data facts that affect modelling
* **D0 records are PTB-XL records** (identical signals). D0 images must follow PTB-XL's patient split, or they leak.
* D1 labels are GE 12SL **machine** statements, not cardiologist labels.
* D2 (Ahus) has real paper ECGs at **50 mm/s** (others 25 mm/s), 5 s at 1000 Hz, and **no labels**.
* Splits: folds 1–8 train, 9 val, 10 **test (never used for training, tuning or normalisation)**. `splits.csv` is
  frozen once written. PTB-XL uses its official patient-level folds; D0 inherits its PTB-XL record's fold.
  Chapman, D1 and D2 have no patient ids, so their splits are record-level with exact duplicates kept together.
* Two Chapman headers (`JS01052`, `JS23074`) are malformed in the source (first lead merged into the record line).
  They are excluded and logged in `excluded_records.csv`; the source files are not modified.
* Chapman-Shaoxing has **no patient ids** and SNOMED-CT labels. The mapping to superclasses is partial and
  **pending clinician review**. See `data/metadata/label_mapping_report.csv`.

## Generated files (`data/metadata/`)
`file_inventory.csv`, `dataset_inventory.csv` (one row per WFDB record), `image_inventory.csv`,
`duplicate_record_report.csv`, `missing_data_report.csv`, `diagnostic_label_distribution.csv`,
`label_mapping_report.csv`, `targets_*.csv`, `dataset_summary.json`, `signal_quality.csv` (every record),
`excluded_records.csv`, `splits.csv`, `digitization_eval.csv` (Milestone 3 evaluation, validation split only). Normalisation statistics: `artifacts/preprocessing/lead_stats.json`.

## ECG image digitisation (Milestone 3)
`src.digitization.reconstruction.digitize_image(path, page=None)`: image/PDF → corrected image at 10 px/mm →
waveform mask → rows, calibration pulses, layout → lead boxes → per-lead traces in paper mm. It returns a `status`:
`ok`, `scale_check` (flagged), or an abstention: `no_grid`, `no_layout` or `needs_page`.

Validation split, waveform agreement with the paired signals (median scale-free Pearson r, status-ok leads):

| Capture | Accepted | Median r |
|---|---|---|
| Renders (PNG/PDF) | 100 % | 0.89–0.95 |
| Colour scans | 100 % | 0.77–0.82 |
| Phone photos of paper | 50–83 % | 0.63–0.78 |
| Photo of a monitor | 33–67 % | 0.59–0.70 |
| Black-and-white scans | D0: 0 %, D1: 100 % | D1: 0.71 |
| D2 Schiller pages (50 mm/s) | 50–100 % | 0.24–0.59 |

Limitations:
* There are no pixel or box annotations, so there is no learned model (U-Net/YOLO investigated, not justified).
* Lead names come from the layout's print order, not OCR. 6x1 pages need `page`.
* These numbers measure waveform agreement only, not diagnostic accuracy.

## Signal reconstruction (Milestone 4)
`digitize_image(path, fs=500)["signal"]` returns `[10 s × fs, 12]` in mV, standard lead order. It is NaN where a
lead was not printed (3x4: 2.5 s per lead) or failed the continuity check (gap > 40 ms or > 10 % missing).
* **Paper speed:** row duration / measured row length, cross-checked with the 0.2 s pulse width.
* **Gain:** pulse height minus the ink line width. With no pulse, 10 mm/mV is assumed and flagged.

Validation, 1,871 valid leads (84 % of traced leads), medians:

| Capture | Pearson r | MAE (mV) | Timing error (ms) |
|---|---|---|---|
| Renders / PDFs | 0.90–0.96 | 0.020–0.029 | 6–8 |
| Colour scans | 0.82–0.84 | 0.034–0.038 | 22–28 |
| Phone / monitor photos | 0.72–0.85 | 0.029–0.057 | 24–44 |
| D2 Schiller (gain assumed) | 0.54–0.72 | 0.038–0.064 | 10–30 |

All valid leads: RMSE 0.081 mV, SNR 4.8 dB, DTW 0.016 mV, amplitude error −0.04 mV. The full table is in `digitization_eval.csv` (`rec_*` columns).

Limitations:
* Per-box timing offsets on scans and photos make intervals (PR, QT) unreliable there.
* D2 gain is assumed.
* This is signal agreement, not diagnostic validity.

## Cardiac abnormality models (Milestone 5)
Five independent sigmoid outputs (NORM, MI, STTC, CD, HYP) on cleaned PTB-XL signals at 100 Hz (0.5–40 Hz band, so
nothing is lost), normalised with training-split statistics. Train folds 1–8, validation fold 9, test fold 10.

```bash
python scripts/train_models.py               # Optuna search + final training for every architecture (CPU: ~3–4 h)
python scripts/train_models.py --arch cnn    # one architecture; finished Optuna trials are reused
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow/mlflow.db   # browse runs (needs the full mlflow package)
```
Outputs: `artifacts/models/<arch>/best.pt` (checkpoint with params and history), `preds_val.npz`, `summary.json`.
Load with `src.models.predict.load_model` / `predict_proba`.

Test fold (2,158 records, evaluated once after every choice was made on validation), validation-optimised thresholds:

| Model | Params | Macro ROC-AUC | Macro PR-AUC | Macro F1 | Micro F1 |
|---|---|---|---|---|---|
| **1D CNN (selected on validation)** | 426k | **0.928** | **0.826** | **0.748** | **0.781** |
| 1D ResNet | 693k | 0.919 | 0.809 | 0.740 | 0.770 |
| Transformer | 211k | 0.911 | 0.796 | 0.725 | 0.755 |

CNN per class: sensitivity NORM 0.93, STTC 0.81, MI 0.77, CD 0.75, HYP 0.62, with specificity 0.82–0.94 and ECE 0.02–0.04.

### ECG measurements and the improvement round
`src.features.ecg_measurements.extract_features(signal, fs)` gives heart rate, RR variability, PR, QRS, QT/QTc,
P-wave duration and amplitude, QRS axis, Sokolow-Lyon and Cornell voltage, and per-lead R/S/ST/T amplitudes. A
measurement that fails its reliability rule is left empty and named in `flags`; nothing is filled in. For example, a
PR is reported only when a consistent P wave is visible, so atrial fibrillation gets none. Checked indirectly against
PTB-XL statements: QRS separates CRBBB/CLBBB from NORM (AUC 0.994/0.998), PR separates 1AVB (0.917), Sokolow-Lyon
separates LVH (0.883). QTc is the weakest (0.731).

```bash
python scripts/train_hybrid.py   # features-only trees, hybrid, ensemble and blends; compared on validation (~2 min)
```

The validation winner blends the CNN (0.7) with gradient-boosted trees on the measurements, age and sex (0.3).
Test fold, second look, reported next to the first:

| Model | Macro ROC-AUC | Macro PR-AUC | Macro F1 | HYP sensitivity |
|---|---|---|---|---|
| 1D CNN (Milestone 5) | 0.928 | 0.826 | 0.748 | 0.615 |
| **CNN + measurements blend** | **0.934** | **0.837** | **0.759** | **0.645** |

The 3-model ensemble and the hybrid trees on the CNN representation did not beat the plain CNN on validation.
Calibration error falls in every class (ECE 0.013–0.040). The weak spot in under-40s is unchanged. All candidates are
tracked in MLflow (experiment `cardiolens-m5-improvement`), next to the Milestone 5 runs (`cardiolens-m5`).

Limitations:
* Clean PTB-XL signals only: no image-reconstructed input or external hospitals yet.
* Small CPU search (6 short Optuna trials per model). Probabilities are not yet recalibrated.
* Weakest in under-40s and on isolated hypertrophy (HYP).
* Classification metrics, not clinical validity. A negative output never rules out disease.

## Iteration 2 training on a GPU (Google Colab)

`scripts/train_v2.py` (CNN recipe experiments: auxiliary PTB-XL subclass outputs, random-crop augmentation) runs on CUDA
when available and resumes after interruptions. To run it on Colab: `python scripts/make_colab_bundle.py` builds
`data/colab_bundle/cardiolens_colab_bundle.zip` (PTB-XL train/validation signals and labels only, no test fold, no
demographics); upload it to a private Google Drive folder and run `notebooks/colab_training.ipynb`. Compare runs on
validation with `python scripts/compare_v2.py`. GPU results differ slightly from CPU runs.

## Explainability and uncertainty (Milestone 6)
* `src.explainability.integrated_gradients`: Integrated Gradients (Captum) on the CNN, with temporal saliency, lead
  importance and beat-phase shares. Faithfulness check: removing the 5 % most-attributed samples drops the outputs
  from 0.66–0.90 to 0.05–0.24, while random removal barely changes them. Plausible lead profiles for CD (V1–V2) and
  HYP (V5–V6). Explanations show what the model used; they never confirm a diagnosis.
* `src.clinical.uncertainty`:
  * isotonic calibration, chosen by cross-validation within validation
  * uncertainty = distance from the decision thresholds + disagreement between CNN, ResNet, Transformer and feature trees
  * Mahalanobis out-of-distribution detection
  * an input-quality gate that rejects with reasons
  * selective prediction
* `src.evaluation.signal_corruptions`: nine controlled input failures for testing the gate.

```bash
python scripts/fit_uncertainty.py   # fit + save the uncertainty layer (train/validation only, ~1 min)
```
```python
from src.models.predict import CardioLensModel
from src.utils.config import load_config
m = CardioLensModel(load_config())   # networks, feature trees, blend weight, uncertainty layer
out = m.assess(raw_mv, fs, lead_names, age=63, sex=1)
# out: accepted / reject_reasons, calibrated probabilities, per-class decisions and thresholds,
#      uncertainty, abstain, ood_distance, measurements, signal_quality
```
`assess` is the single entry point for the backend (about 0.15 s per recording after the first call). The notebook
checks that it reproduces its own test-fold numbers from raw recordings.

Test fold (third use; every threshold set on train/validation first):

| | Result |
|---|---|
| Uncertainty ranks wrong records above right | AUROC 0.76 |
| Answer 90 % of records (abstain on the rest) | error 0.114 → 0.103; abstained records have 2x the error |
| Gate: severe noise, flat chest leads, non-ECG, 10x gain | 100 % rejected |
| Gate: 10x-small gain / swapped arm electrodes | 99 % / 83 % rejected |
| Gate: clean records rejected | 3 % |

Limitations:
* A misread sampling rate (19 % caught) and some electrode swaps pass silently, so the upload flow must confirm both.
* Strong 50 Hz hum is rejected because the 0.5–40 Hz cleaning does not remove it (a notch filter is needed).
* Abstaining means "cannot assess", never "normal".

## Iteration 2 results (test fold, single evaluation)

| | Milestone 6 | Iteration 2 |
|---|---|---|
| Macro ROC-AUC | 0.9327 | **0.9362** |
| Macro PR-AUC | 0.818 | **0.828** |
| Macro F1 | 0.759 | **0.764** |
| HYP ROC-AUC | 0.912 | **0.920** |
| HYP sensitivity (F1 threshold / screening threshold) | 0.637 | 0.649 / 0.821 |

Paired bootstrap: NORM and MI improve with intervals above zero; HYP improves in 97 % of resamples; STTC and CD are
unchanged. All choices were made on validation. The PTB-XL test fold had then been used four times across the project.

## Clinical interpretation and urgency (Milestone 7)

`src/clinical/interpretation.py` turns `CardioLensModel.assess` output into findings, plain-language explanations and
measurements against reference ranges; `src/clinical/urgency_rules.py` gives routine / prompt / emergency guidance.
Emergency symptoms give emergency advice before any AI runs; there is no "all clear". The full content is in
`docs/clinical_content.md` (regenerate: `python scripts/write_clinical_docs.py`). **No cardiologist has reviewed it**:
everything is a working assumption drafted from published guidelines.

## Running the app (Milestone 8)

```bash
uvicorn backend.main:app --port 8000                  # API, docs at http://localhost:8000/docs
cd frontend && npm install && npm run dev             # http://localhost:5173
```
The backend loads the same model bundle the notebook evaluates (`CardioLensModel`), and notebook section 18 checks that
the API returns identical numbers. Endpoints and data handling: `docs/api.md`. No authentication: local use only.

## Validation (Milestone 9)

```bash
python scripts/run_validation.py      # experiments B, D and external data on the deployed model (~1 h, CPU)
python scripts/train_image_model.py   # experiment C image CNN (~2.5 h CPU; resumes after interruption)
```

| Data | Input | Iteration 2 | Iteration 3 (deployed) |
|---|---|---|---|
| PTB-XL test (2,158) | original signals | macro AUC 0.936 | 0.936 |
| PTB-XL test (2,158) | signals cut to the printed 3×4 layout | 0.801 | 0.925 |
| Chapman-Shaoxing (6,000, China) | signals | class vs normal mean 0.966; 91 % assessed | 0.968 (MI 0.99, STTC 0.95, CD 0.94, HYP 1.00); 89 % assessed |
| ECG-Image-Database D0 test pages | reconstructed signals | macro AUC 0.752 pooled | 0.857 (43 % of pages assessed) |
| D0 test pages | direct image CNN (separate model) | 0.84, all pages | – |
| Emory D1 pages (USA) | reconstructed signals | class vs normal mean 0.771 | 0.884 (62 % assessed) |

**Main limitation found, then fixed:** printed pages show 2.5 s of most leads; the iteration-2 model, trained on 10 s
recordings, read the gaps as an infarction pattern (mean MI probability on non-MI records 0.10 → 0.80). Iteration 3
removes this (below). Image input is still less accurate than signals (digitisation error, many photos unreadable), so
image results remain research-only. Full report:
`docs/validation_report.md`; model card: `docs/model_card.md`; intended use: `docs/intended_use.md`; review packet
for a cardiologist: `docs/review_packet/`.

## Iteration 3: training with printed-page gaps

Each training batch replaces half its records with the same signals cut to the 3×4 + rhythm-strip page layout
(`printed_copies`, `printed_p = 0.5`); five CNN seeds were trained on Colab (`notebooks/colab_training.ipynb`), then
fusion, calibration, uncertainty and the OOD detector were refitted on full and printed views:

```bash
python scripts/train_fusion_v2.py --recipe cnn_aux_crop_print --printed --out hybrid_v3
python scripts/fit_uncertainty.py --hybrid hybrid_v3 --out uncertainty_v3
python scripts/run_validation.py          # writes artifacts/validation/uncertainty_v3/
```

The switch rule was fixed before training: deploy only if, on validation, the printed-page gain has a paired 95 % CI
above zero and full recordings lose at most 0.003 macro AUC. Result: printed 0.817 → 0.929 (CI of the gain +0.102 to
+0.123), full 0.9411 → 0.9398, so `uncertainty_v3` is deployed. On the test fold (fifth look) full recordings are
unchanged (0.9362 → 0.9360) and printed versions rise from 0.801 to 0.925; real page images improve as in the table
above. Costs: slightly lower HYP on full recordings (−0.005), more Chapman records flagged out of distribution.
Notebook section "Iteration 3"; details in `docs/validation_report.md` and `docs/model_card.md`.
