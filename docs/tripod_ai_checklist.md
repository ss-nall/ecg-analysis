# TRIPOD+AI reporting checklist (self-assessment)

Collins GS et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or
machine learning methods. BMJ 2024;385:e078378. Items condensed; "NB" = notebook section.

| Item | Where it is reported | Status |
|---|---|---|
| Title / abstract: identify as development + validation of a prediction model | README, `docs/validation_report.md` | done |
| Background and objectives, intended use and users | `docs/intended_use.md`, NB 1 | done |
| Data sources, dates, settings (PTB-XL, ECG-Image-Database, Chapman-Shaoxing) | NB 2–3, `docs/validation_report.md` | done |
| Eligibility and exclusion, with reasons logged | NB 4–6 (`data/metadata/excluded_records.csv`) | done |
| Outcome definition (five diagnostic superclasses) and how labels were assigned | NB 4, `src/data/label_mapping.py` | done; label mappings pending clinician review |
| Predictors (signals, measurements, age, sex) and their handling | NB 10–12, Iterations 2–3 | done |
| Sample size and missing data | NB 3, 6, 10 | done (no imputation of measurements; NaN kept) |
| Analysis: model types, tuning, internal validation, calibration | NB 11–15, Iterations 2–3 | done |
| Class imbalance handling | NB 11 (loss weighting; no synthetic waveforms) | done |
| Fairness: performance by sex and age group | NB 13 (error analysis by subgroup) | done for PTB-XL only |
| Model output, thresholds and how they were chosen | NB 13, 15, Iterations 2–3 (validation only) | done |
| Training versus evaluation data separation (patient level) | NB 6, 19 | done |
| Performance with confidence intervals | Iterations 2–3, NB 19 (paired bootstrap) | done |
| External validation | NB 19 (Chapman-Shaoxing, D1 Emory) | done; retrospective only |
| Model updating / repeated test use | Iteration 2 and 3 limitations (test fold looked at five times) | disclosed |
| Explainability | NB 14, Iteration 2 | done |
| Clinical usefulness / decision-curve or impact analysis | — | **not done** |
| Patient and public involvement | — | **not done** |
| Clinician involvement in label review and output review | `docs/review_packet/` prepared | **pending** |
| Code and model availability | GitHub repository (code); weights kept local | partial |
| Funding, conflicts, ethics approvals | — | not applicable to a public-data research prototype; required before any patient data are used |
