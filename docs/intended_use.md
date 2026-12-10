# Intended use and limitations

**What CardioLens is:** a research prototype that reads a picture or PDF of a standard 12-lead paper ECG, rebuilds the
signals, and flags potential patterns in five broad categories (normal, myocardial infarction, ST/T change, conduction
disturbance, hypertrophy) with an uncertainty estimate, plain-language explanations and cautious next-step guidance.

**Intended for:** supervised research evaluation by investigators and clinicians, on adult resting 12-lead ECGs.

**Not intended for:** diagnosis, screening, triage of patients, ruling out heart disease, children, ambulatory or
single-lead ECGs, or any decision about treatment. It is not a medical device and has no regulatory clearance.

**Safety design:**
* emergency symptoms produce emergency advice before and independently of the AI;
* a negative result never reassures: every output says it cannot rule out heart disease;
* inputs that cannot be read reliably are refused with a reason, and uncertain cases are marked "cannot assess reliably";
* measurements that cannot be made reliably are not reported;
* explanations are labelled as "where the model looked", not as proof.

**Known limitations** (details: `docs/validation_report.md`):
* trained on one public dataset (PTB-XL, Germany, 1989–1996 recordings); performance on other populations and devices is lower;
* image reconstruction is less accurate for scans and phone photos; binarised scans and monitor photos are unsupported;
* five broad categories only; arrhythmias such as atrial fibrillation are not assessed;
* clinical wording and urgency rules have **not** been reviewed by a cardiologist.

**Before any clinical use** the following are required and not yet done: clinician review of the label mappings,
outputs, explanations and urgency rules; prospective evaluation on the target population and devices; regulatory
assessment (`docs/regulatory_notes_india.md`); and the deployment controls of Milestone 10.
