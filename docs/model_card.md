# Model card: CardioLens iteration-2 bundle (`uncertainty_v2`)

* **Type:** multi-label classifier of five ECG superclasses (NORM, MI, STTC, CD, HYP) from a 12-lead, 10 s resting ECG
  (signal, or signal reconstructed from an image), with calibrated probabilities, uncertainty, abstention, OOD flag and
  input-quality gate. Version: iteration 2, December 2026. Code: `src/models/predict.py` (`CardioLensModel`).
* **Components:** 5 × 1D CNN (auxiliary subclass heads, crop and noise augmentation; trained on a GPU), gradient-boosted
  trees on 97 measurements + age + sex, blend 0.65 / 0.35, isotonic calibration, F1 thresholds
  [0.44, 0.38, 0.39, 0.32, 0.28], abstain above combined uncertainty 0.828, OOD threshold 27.0.
* **Training data:** PTB-XL training split (17,084 records, Germany, 1989–1996, Schiller devices); thresholds and
  calibration on the validation split (2,146). No test data used for fitting.
* **Intended use:** research only (`docs/intended_use.md`). Not for diagnosis, screening, children or single-lead ECGs.
* **Performance:** PTB-XL test macro ROC-AUC 0.936, macro F1 0.764; Chapman-Shaoxing class vs normal 0.93–1.00;
  reconstructed page images 0.75–0.79 (see `docs/validation_report.md`).
* **Subgroups:** sex and age-group results in notebook section 13; HYP subtype sensitivity: LVH 0.76, left atrial
  overload 0.36, RVH 0.33, right atrial overload 0.20 (small groups).
* **Known failure modes:** printed-page lead gaps produce false MI (image input); one in five abnormal ECGs gets no
  flagged finding; rare HYP subtypes; misread sampling rate.
* **Ethical considerations:** a negative result must never reassure; emergency symptoms bypass the model; outputs are
  "potential findings". Trained on one European population; performance elsewhere is not established beyond the
  Chapman-Shaoxing check.
* **Review status:** no clinician review of labels, outputs or explanations yet.
