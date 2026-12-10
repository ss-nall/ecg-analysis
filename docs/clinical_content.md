# Clinical content and urgency rules

> **Review status:** Drafted from published ECG guidelines; pending review by a qualified clinician. Urgency rules: Working assumptions; NOT clinician-approved. Pending cardiologist review.
>
> Generated from `src/clinical/interpretation.py` (content 2026-12-v1) and `src/clinical/urgency_rules.py` (rules 2026-12-v1-unreviewed); edit the code, not this file. Regenerate: see the end of this page.

No qualified cardiologist has reviewed this content. Everything below is a working assumption drafted from the cited guidelines and general emergency-care advice, written to be conservative (escalate when unsure, never reassure). It must be reviewed and signed off before any use with patients; the review packet is `docs/review_packet/`.

## Fixed safety statements

* **Disclaimer (every output):** CardioLens is a research prototype, not a medical device. Its output describes potential ECG patterns found by a computer model; it is not a diagnosis. Only a qualified clinician, using the full ECG and your medical history, can interpret an ECG.
* **No reassurance (every output):** A result without flagged findings does not mean your heart is healthy. The model misses some abnormalities, and many heart conditions do not show on a resting ECG. If you have symptoms or concerns, contact a doctor.

## Diagnostic categories

| Code | Shown as | Explanation | What it does not mean | Sources |
|---|---|---|---|---|
| NORM | No abnormal pattern flagged | The recording resembles ECGs that cardiologists labelled as normal in the training data. | A result without flagged findings does not mean your heart is healthy. The model misses some abnormalities, and many heart conditions do not show on a resting ECG. If you have symptoms or concerns, contact a doctor. | PTBXL |
| MI | Pattern that can be seen after a heart attack (myocardial infarction) | The model found features, such as Q waves or changes in particular leads, that occur in ECGs of people who have had a heart attack, recently or in the past. | It does not establish that a heart attack happened or when. The same patterns can come from electrode placement, body shape or other conditions; blood tests and a clinician are needed. | UDMI4, PTBXL |
| STTC | ST segment or T wave changes | The part of the beat when the heart muscle recovers (ST segment and T wave) looks different from typical normal ECGs. | These changes are non-specific: reduced blood supply, medicines, salt balance, heart muscle thickening or normal variation can all cause them. They need clinical context. | AHA2009-IV, PTBXL |
| CD | Conduction disturbance (change in the heart's electrical pathway) | The electrical signal appears to travel through the heart more slowly or by a different route than usual, for example a bundle branch block or an AV block. | Many conduction changes are stable and harmless; some need follow-up. The pattern alone does not tell which. | AHA2009-III, PTBXL |
| HYP | Pattern suggesting enlargement or thickening of a heart chamber (hypertrophy) | Wave sizes or shapes suggest that a heart chamber may be enlarged or its wall thickened, for example from long-standing high blood pressure. | ECG voltage criteria are imperfect: they miss many cases and can be raised by a thin chest or young age. An echocardiogram is the usual test to confirm. | AHA2009-V, PTBXL |

## Measurement reference ranges (adults)

| Measurement | Usual range | Outside the range | Source |
|---|---|---|---|
| Heart rate (`hr_bpm`) | 60 to 100 bpm | below: slower than the usual resting range (bradycardia); above: faster than the usual resting range (tachycardia) | AHA2007-I |
| PR interval (`pr_ms`) | 120 to 200 ms | below: shorter than usual; above: longer than usual (possible first-degree AV block) | AHA2009-III |
| QRS duration (`qrs_ms`) | 120 ms | above: wide (possible bundle branch block or other conduction delay) | AHA2009-III |
| QTc (Bazett) (`qtc_bazett_ms`) | male 450, female 460, sex unknown 460 ms | above: prolonged; above 500 ms is markedly prolonged | AHA2009-IV |
| QRS axis (`qrs_axis_deg`) | -30 to 90 degrees | below: left axis deviation; above: right axis deviation | AHA2007-I |
| Sokolow-Lyon voltage (`sokolow_lyon_mv`) | 3.5 mV | above: meets a voltage criterion for left ventricular hypertrophy | AHA2009-V |
| Cornell voltage (`cornell_mv`) | male 2.8, female 2.0, sex unknown 2.8 mV | above: meets a voltage criterion for left ventricular hypertrophy | AHA2009-V |

A measurement that cannot be made reliably (flagged by `src/features/ecg_measurements.py`) is shown as "not measured reliably", never estimated. Paediatric ranges differ and are not supported.

## Urgency levels

| Level | Advice shown |
|---|---|
| emergency | Call your local emergency number now (in India: 112, or 108 for an ambulance). Do not wait for, or rely on, the ECG analysis. |
| prompt | Contact a doctor within the next 24-48 hours and show them this ECG and report. |
| routine | Share this ECG and report with your doctor at your next opportunity. |

There is no "all clear" level. Emergency symptoms are triaged *before* any AI processing (`symptom_triage`, `POST /api/ecg/triage`), and a negative model result never lowers the level symptoms set.

## Symptoms asked

| Key | Shown as | Level on its own |
|---|---|---|
| `chest_pain` | Chest pain, pressure or tightness | emergency |
| `pain_spreading` | Pain spreading to the arm, jaw, neck or back | emergency |
| `severe_breathlessness` | Severe shortness of breath, or breathless at rest | emergency |
| `fainting` | Fainting, or nearly fainting | emergency |
| `cold_sweat` | Cold sweat or nausea together with chest discomfort | emergency |
| `palpitations` | Racing, pounding or irregular heartbeat | prompt |
| `dizziness` | Dizziness or light-headedness | prompt |
| `exertional_breathlessness` | Shortness of breath on exertion | prompt |
| `ankle_swelling` | New swelling of the ankles or legs | prompt |
| `fatigue` | Unusual tiredness | routine |

## Rules (highest level that fires wins)

| Id | Level | When | Rationale | Basis |
|---|---|---|---|---|
| S1 | emergency | Any emergency symptom reported | Chest pain, fainting or severe breathlessness can signal a heart attack or dangerous arrhythmia; the ECG must not delay care, and a normal-looking ECG does not exclude these. | general emergency-care advice |
| E1 | emergency | Myocardial-infarction pattern together with any cardiac symptom | An infarction pattern with symptoms may be an acute coronary syndrome. | UDMI4 (assumption) |
| E2 | emergency | Heart rate < 40 or > 150 bpm together with any cardiac symptom | Very slow or very fast rates with symptoms may be haemodynamically significant. | assumption |
| P1 | prompt | Any prompt-level symptom reported | Palpitations, dizziness or exertional breathlessness deserve medical review whatever the ECG shows. | assumption |
| P2 | prompt | Myocardial-infarction pattern (no symptoms) | May be an old infarct, but needs clinical confirmation soon. | assumption |
| P3 | prompt | ST segment / T wave changes | Non-specific but may reflect ischaemia; needs clinical context. | AHA2009-IV (assumption) |
| P4 | prompt | Heart rate < 40 or > 150 bpm (no symptoms) | Extreme rate needs review. | assumption |
| P5 | prompt | QTc above 500 ms | Markedly prolonged QT raises the risk of dangerous arrhythmia. | AHA2009-IV |
| R1 | routine | Conduction disturbance or hypertrophy pattern | Often stable; worth assessing at a routine visit. | assumption |
| R2 | routine | ECG could not be assessed, or the model is uncertain | The ECG still needs a clinician's read; uncertainty is not reassurance. | assumption |
| R3 | routine | No flagged findings and no prompt or emergency symptom | A result without flagged findings does not mean your heart is healthy. The model misses some abnormalities, and many heart conditions do not show on a resting ECG. If you have symptoms or concerns, contact a doctor. | assumption |

## Sources

* **AHA2007-I**: Kligfield P et al. Recommendations for the standardization and interpretation of the ECG, Part I. Circulation 2007;115:1306-1324.
* **AHA2009-III**: Surawicz B et al. ... Part III: Intraventricular conduction disturbances. Circulation 2009;119:e235-e240.
* **AHA2009-IV**: Rautaharju PM et al. ... Part IV: The ST segment, T and U waves, and the QT interval. Circulation 2009;119:e241-e250.
* **AHA2009-V**: Hancock EW et al. ... Part V: ECG changes associated with cardiac chamber hypertrophy. Circulation 2009;119:e251-e261.
* **UDMI4**: Thygesen K et al. Fourth Universal Definition of Myocardial Infarction (2018). Circulation 2018;138:e618-e651.
* **PTBXL**: Wagner P et al. PTB-XL, a large publicly available electrocardiography dataset. Sci Data 2020;7:154 (diagnostic superclass definitions).

## Known limitations of the rules

* Thresholds such as heart rate < 40 / > 150 bpm and the choice of `prompt` for ST/T changes are assumptions, not validated cut-offs.
* The model's five categories are broad: an acute ST-elevation infarction and an old infarct both fall under MI, and the model cannot tell them apart. This is why MI with any cardiac symptom escalates to emergency.
* Symptoms are self-reported and the list is short; atypical presentations (women, older people, people with diabetes) may not be captured.
* Arrhythmias (e.g. atrial fibrillation) are not among the model's categories; only extreme rates are caught.

Regenerate this file: `python scripts/write_clinical_docs.py`.
