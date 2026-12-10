# Model card: CardioLens iteration-3 bundle (`uncertainty_v3`)

* **Type:** multi-label classifier of five ECG superclasses (NORM, MI, STTC, CD, HYP) from a 12-lead, 10 s resting ECG
  (signal, or signal reconstructed from an image), with calibrated probabilities, uncertainty, abstention, OOD flag and
  input-quality gate. Version: iteration 3, December 2026. Code: `src/models/predict.py` (`CardioLensModel`).
* **Components:** 5 × 1D CNN (auxiliary subclass heads, crop and noise augmentation, and printed-page augmentation:
  half of each training batch is replaced by the same records cut to the 3×4 + rhythm-strip layout; trained on a GPU),
  gradient-boosted trees on 97 measurements + age + sex (trained on full and printed views), blend 0.95 / 0.05, Platt
  calibration, F1 thresholds [0.39, 0.40, 0.38, 0.36, 0.30], abstain above combined uncertainty 0.817, OOD threshold
  28.2 (fitted on full and printed views).
* **Training data:** PTB-XL training split (17,084 records, Germany, 1989–1996, Schiller devices); thresholds and
  calibration on the validation split (2,146). No test data used for fitting. Printed pages are simulated from the
  signals (`printed_copies`), not digitised images.
* **Intended use:** research only (`docs/intended_use.md`). Not for diagnosis, screening, children or single-lead ECGs.
* **Performance:** PTB-XL test macro ROC-AUC 0.936 (full recordings), 0.925 (printed-page versions), macro F1 0.762;
  Chapman-Shaoxing class vs normal 0.94–1.00; reconstructed page images 0.86 pooled (D0), Emory D1 class vs normal
  0.88 mean (see `docs/validation_report.md`).
* **Subgroups:** sex and age-group results in notebook section 13; HYP subtype sensitivity (iteration 2, not
  re-measured): LVH 0.76, left atrial overload 0.36, RVH 0.33, right atrial overload 0.20 (small groups).
* **Known failure modes:** one in five abnormal ECGs gets no flagged finding; image input adds digitisation error and
  many photos cannot be read; only the 3×4 page layout was trained on; rare HYP subtypes; misread sampling rate.
* **Ethical considerations:** a negative result must never reassure; emergency symptoms bypass the model; outputs are
  "potential findings". Trained on one European population; performance elsewhere is not established beyond the
  Chapman-Shaoxing and Emory D1 checks.
* **Review status:** no clinician review of labels, outputs or explanations yet.
