# CardioLens research and validation report (Milestone 9)

Status: research prototype, retrospective validation on public data, **no clinician review yet**. All numbers come from
`notebooks/CardioLens_Complete_ML_Pipeline.ipynb` (sections "Iteration 2", 16–20); nothing here is estimated
separately. Classification metrics do not establish clinical validity.

## 1. Research question
How reliably can multiple cardiac abnormalities be identified from real-world ECG images using image-to-signal
reconstruction and uncertainty-aware deep learning?

## 2. Data

| Dataset | Use | Size used | Labels |
|---|---|---|---|
| PTB-XL 1.0.3 (Germany) | development; held-out test fold | train 17,084 / val 2,146 / test 2,158 records, patient-level split | SCP statements → 5 superclasses |
| ECG-Image-Database D0 | Experiments B, B′, C, D | 107 test-fold records × 12 capture types (1,284 pages); image CNN trained on 9,120 training-split pages | inherited from the PTB-XL record |
| ECG-Image-Database D1 (Emory, USA) | external images | 294 records × 3 capture types | mapped source codes; absent label ≠ negative |
| Chapman-Shaoxing (China) | external signals | 6,000 random labelled records | SNOMED codes mapped to superclasses; NORM = sinus rhythm only |

Records were excluded only with a logged reason (`data/metadata/excluded_records.csv`). External labels without a
superclass are not used as negatives: each class is scored against records labelled normal.

## 3. Model
Iteration-2 bundle (`artifacts/models/uncertainty_v2`): five-seed 1D CNN ensemble (auxiliary subclass supervision,
crop augmentation) blended 0.65 / 0.35 with gradient-boosted trees on 97 ECG measurements plus age and sex; isotonic
calibration, F1-optimal thresholds chosen on validation; combined uncertainty score with abstention; Mahalanobis OOD
detector; rule-based quality gate. Images are digitised by `src/digitization` (classical OpenCV). The backend loads
the same bundle (checked: identical API and notebook outputs).

## 4. Results

### 4.1 Signals
| | Macro ROC-AUC | Macro F1 | Assessed |
|---|---|---|---|
| PTB-XL test, Milestone 6 model | 0.9327 | 0.759 | 96 % |
| PTB-XL test, iteration 2 (deployed) | **0.9362** | **0.764** | 97 % |
| Chapman-Shaoxing, class vs normal (MI / STTC / CD / HYP) | 0.986 / 0.948 / 0.933 / 0.997 | – | 91 % |

HYP: AUC 0.920, sensitivity 0.649 at the deployed threshold (0.821 at a validation-chosen screening threshold).
Sensitivity is low for atrial overload (0.36) and RVH (0.33, 12 records).

### 4.2 Images (Experiments A–D)
| | Macro ROC-AUC | Pages assessed |
|---|---|---|
| A: original signals of the same records | 0.94 | – |
| B: reconstructed from renders / colour scans | 0.76–0.79 | 68–77 % |
| B: reconstructed from phone photos | 0.69–0.75 | 23–44 % |
| B: binarised scans, monitor photos | not assessable | 0–8 % |
| B′: original signals cut to the printed 3×4 layout | 0.80 (full: 0.95, same 79 records) | – |
| C: direct image CNN, all pages | 0.84 | 100 % |
| D1 Emory pages, reconstructed (CD / STTC / MI / HYP vs normal) | 0.94 / 0.86–0.87 / 0.71–0.75 / 0.62–0.67 | 73–77 % renders and scans |

Experiment D (60 renders, 7 degradations × 2 severities): lighting, noise and shadow barely matter; strong rotation and
strong blur stop the analysis (refused, not misread); strong wrinkles keep pages assessable but change at least one
decision in 61 % of them.

### 4.3 Uncertainty (Experiment E)
On signals, abstained records have about twice the error of answered ones (PTB-XL 0.33 vs 0.15; Chapman 0.28 vs 0.16)
and the gate rejects 3 % of clean PTB-XL records. On page images the error of answered decisions stays high (0.38–0.39):
the uncertainty layer does not detect the printed-layout artefact below.

## 5. Failure analysis
1. **Printed layout (most important).** A 3×4 page shows 2.5 s of 11 leads. Scoring original signals cut this way
   reproduces most of the image loss (B′), and the mean MI probability on records without MI rises from 0.10 to 0.80.
   Cause: the model only saw complete 10 s recordings. Fix: train with `printed_view` augmentation, refit calibration
   and uncertainty, re-validate on image pages.
2. **Missed findings.** 21 % of abnormal test ECGs get no flagged finding (false negatives by class: MI 138, CD 121,
   HYP 90, STTC 83 records). Hence the no-reassurance statement on every output.
3. **Rare HYP subtypes** (atrial overload, RVH): low sensitivity, small subgroups.
4. **Digitisation limits:** binarised scans, monitor photos, rotation over a few degrees, strong blur.
5. **Silent input errors:** a misread sampling rate is caught in only 13 % of cases; some electrode swaps pass.

A stratified sample of these cases (75 PTB-XL test records, public ids only) is in `docs/review_packet/`.

## 6. Clinical review (pending)
No cardiologist has reviewed labels, outputs, explanations, wording or urgency rules. Assumptions made in their
absence: superclass mappings follow PTB-XL's own SCP aggregation and the Chapman/D1 mappings in
`src/data/label_mapping.py`; wording and ranges follow AHA/ACC/HRS recommendations and the Fourth Universal Definition
of MI; urgency rules escalate whenever unsure. The review packet contains the forms to confirm or correct each.

## 7. Limitations of this validation
* Retrospective, public data; no prospective or device-specific evaluation; no clinical-utility analysis.
* The PTB-XL test fold was used four times across milestones (every choice made on validation first).
* External label mappings are approximate; class-vs-normal AUC is easier than multi-label macro AUC; Chapman has only
  34 MI records in the sample.
* Image pages in D0 are generated from PTB-XL signals (same population as training); D1 is the only independent image source.

## 8. Conclusion
From signals, CardioLens performs well internally and on an external population. From real-world images it is not yet
reliable, chiefly because of the printed-layout mismatch, which is diagnosable and fixable. CardioLens must not be used
for diagnosis; next steps are layout-aware retraining, clinician review and prospective evaluation.
