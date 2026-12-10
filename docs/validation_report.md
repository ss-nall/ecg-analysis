# CardioLens research and validation report (Milestone 9)

Status: research prototype, retrospective validation on public data, **no clinician review yet**. All numbers come from
`notebooks/CardioLens_Complete_ML_Pipeline.ipynb` (sections "Iteration 2", "Iteration 3", 16–20); nothing here is estimated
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
Iteration-3 bundle (`artifacts/models/uncertainty_v3`): five-seed 1D CNN ensemble (auxiliary subclass supervision,
crop augmentation, and printed-page augmentation: half of each batch cut to the 3×4 + rhythm-strip layout) blended
0.95 / 0.05 with gradient-boosted trees on 97 ECG measurements plus age and sex; Platt calibration, F1-optimal
thresholds chosen on validation; combined uncertainty score with abstention; Mahalanobis OOD detector; rule-based
quality gate. Calibration, uncertainty and OOD are fitted on full and printed views. It replaced the iteration-2
bundle because it met a rule fixed before training: on validation, printed-page macro AUC gain with a paired 95 % CI
above zero (0.817 → 0.929) and a full-recording drop of at most 0.003 (0.9411 → 0.9398). Images are digitised by `src/digitization` (classical OpenCV). The backend loads
the same bundle (checked: identical API and notebook outputs).

## 4. Results

### 4.1 Signals
| | Macro ROC-AUC | Macro F1 | Assessed |
|---|---|---|---|
| PTB-XL test, Milestone 6 model | 0.9327 | 0.759 | 96 % |
| PTB-XL test, iteration 2 | 0.9362 | 0.764 | 97 % |
| PTB-XL test, iteration 3 (deployed) | **0.9360** | 0.762 | 96 % |
| PTB-XL test, printed-page versions: iteration 2 → iteration 3 | 0.801 → **0.925** | 0.354 → 0.737 | – |
| Chapman-Shaoxing, class vs normal (MI / STTC / CD / HYP), iteration 3 | 0.992 / 0.945 / 0.937 / 0.997 | – | 89 % |

Iteration 3 vs 2 on full test recordings: macro difference −0.0010 (CI −0.0028 to +0.0006); HYP −0.0046 (CI −0.0092
to +0.0001). HYP: AUC 0.915, sensitivity 0.687 at the deployed threshold. Sensitivity is low for atrial overload and
RVH (iteration 2: 0.36 and 0.33, 12 records; not re-measured).

### 4.2 Images (Experiments A–D)
| | Iteration 2 | Iteration 3 (deployed) | Pages assessed |
|---|---|---|---|
| A: original signals of the same records | 0.94 | 0.94 | – |
| B: reconstructed from renders / colour scans | 0.76–0.79 | 0.83–0.91 | 68–77 % |
| B: reconstructed from phone photos | 0.69–0.75 | 0.83–0.84 | 23–44 % |
| B: binarised scans, monitor photos | not assessable | not assessable | 0–8 % |
| B: all assessed pages pooled | 0.752 | 0.857 | 43 % |
| B′: original signals cut to the printed 3×4 layout (77 records; full 10 s: 0.955 / 0.959) | 0.796 | 0.942 | – |
| C: direct image CNN, all pages (separate model) | 0.84 | 0.84 | 100 % |
| D1 Emory pages, reconstructed, class vs normal mean | 0.771 | 0.884 | 62 % |
| D1 Emory renders and scans (MI / STTC / CD / HYP vs normal) | 0.71–0.75 / 0.86–0.87 / 0.94 / 0.62–0.67 | 0.90–0.94 / 0.95–0.96 / 0.89–0.94 / 0.83–0.87 | 72–76 % |

Pooled B minus A (paired): −0.187 with iteration 2, −0.081 (CI −0.098 to −0.065) with iteration 3. Mean MI
probability on pages without an MI label: 0.84 → 0.28.

Experiment D (60 renders, 7 degradations × 2 severities, iteration 3): lighting, noise and shadow barely matter;
strong rotation and strong blur stop the analysis (refused, not misread); wrinkles and mild blur keep pages assessable
but change at least one decision in 72–93 % and 79 % of them.

### 4.3 Uncertainty (Experiment E)
Abstained records have about twice the error of answered ones on every set (iteration 3: PTB-XL 0.27 vs 0.14;
Chapman 0.30 vs 0.16; D0 pages 0.34 vs 0.24; D1 pages 0.41 vs 0.21). The gate and OOD flag leave 3.7 % of PTB-XL and
11 % of Chapman records unassessed (Chapman: 8.9 % with iteration 2, the iteration-3 OOD detector is stricter).
Answered image decisions are still wrong more often than signal decisions.

## 5. Failure analysis
1. **Printed layout (found in iteration 2, fixed in iteration 3).** A 3×4 page shows 2.5 s of 11 leads. With the
   iteration-2 model, scoring original signals cut this way reproduced most of the image loss (B′) and raised the mean
   MI probability on records without MI from 0.10 to 0.80. Iteration 3 was trained with these gaps; on the printed
   layout it keeps 0.942 (full 0.959) and the MI artefact is gone (0.097). What remains on images (0.942 → 0.866 on
   the same records) is digitisation error.
2. **Missed findings.** 20.5 % of abnormal test ECGs get no flagged finding (false negatives by class: MI 125, CD 103,
   STTC 92, HYP 79 records). Hence the no-reassurance statement on every output.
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
* The PTB-XL test fold was used five times across milestones (every choice, including the iteration-3 switch, was
  made on validation first).
* Iteration 3 trains on simulated pages, not digitised ones, and only on the 3×4 + rhythm-strip layout.
* External label mappings are approximate; class-vs-normal AUC is easier than multi-label macro AUC; Chapman has only
  34 MI records in the sample.
* Image pages in D0 are generated from PTB-XL signals (same population as training); D1 is the only independent image source.

## 8. Conclusion
From signals, CardioLens performs well internally and on an external population. From real-world images it was
limited mainly by the printed-layout mismatch; iteration 3 fixed that (D0 pages 0.75 → 0.86, Emory D1 0.77 → 0.88),
but image input is still less accurate than signals and many photos cannot be read. CardioLens must not be used for
diagnosis; next steps are a more robust digitiser, clinician review and prospective evaluation.
