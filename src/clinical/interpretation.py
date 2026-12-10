"""Clinical interpretation (Milestone 7): model output -> structured, plain-language ECG findings.

``interpret(assessment, sex=None)`` takes ``CardioLensModel.assess`` output and returns potential findings, measurement
notes against reference ranges, and the fixed safety statements. It never states a diagnosis, never invents a value
(an unreliable measurement is reported as "not measured reliably"), and never presents a negative result as proof of
health.

REVIEW STATUS: the wording and reference ranges below were drafted from published ECG standards (sources in
``SOURCES``) without clinician input. They are working assumptions until reviewed by a qualified cardiologist
(Milestone 9 review packet).
"""
from __future__ import annotations

import math

from src.data.label_mapping import SUPERCLASSES

REVIEW_STATUS = "Drafted from published ECG guidelines; pending review by a qualified clinician."
CONTENT_VERSION = "2026-12-v1"

SOURCES = {
    "AHA2007-I": "Kligfield P et al. Recommendations for the standardization and interpretation of the ECG, Part I. "
                 "Circulation 2007;115:1306-1324.",
    "AHA2009-III": "Surawicz B et al. ... Part III: Intraventricular conduction disturbances. Circulation 2009;119:e235-e240.",
    "AHA2009-IV": "Rautaharju PM et al. ... Part IV: The ST segment, T and U waves, and the QT interval. "
                  "Circulation 2009;119:e241-e250.",
    "AHA2009-V": "Hancock EW et al. ... Part V: ECG changes associated with cardiac chamber hypertrophy. "
                 "Circulation 2009;119:e251-e261.",
    "UDMI4": "Thygesen K et al. Fourth Universal Definition of Myocardial Infarction (2018). Circulation 2018;138:e618-e651.",
    "PTBXL": "Wagner P et al. PTB-XL, a large publicly available electrocardiography dataset. Sci Data 2020;7:154 "
             "(diagnostic superclass definitions).",
}

DISCLAIMER = ("CardioLens is a research prototype, not a medical device. Its output describes potential ECG patterns "
              "found by a computer model; it is not a diagnosis. Only a qualified clinician, using the full ECG and "
              "your medical history, can interpret an ECG.")
NO_REASSURANCE = ("A result without flagged findings does not mean your heart is healthy. The model misses some "
                  "abnormalities, and many heart conditions do not show on a resting ECG. If you have symptoms or "
                  "concerns, contact a doctor.")

CATEGORY_INFO = {
    "NORM": {"title": "No abnormal pattern flagged",
             "explanation": "The recording resembles ECGs that cardiologists labelled as normal in the training data.",
             "not_meaning": NO_REASSURANCE, "sources": ["PTBXL"]},
    "MI": {"title": "Pattern that can be seen after a heart attack (myocardial infarction)",
           "explanation": "The model found features, such as Q waves or changes in particular leads, that occur in "
                          "ECGs of people who have had a heart attack, recently or in the past.",
           "not_meaning": "It does not establish that a heart attack happened or when. The same patterns can come from "
                          "electrode placement, body shape or other conditions; blood tests and a clinician are needed.",
           "sources": ["UDMI4", "PTBXL"]},
    "STTC": {"title": "ST segment or T wave changes",
             "explanation": "The part of the beat when the heart muscle recovers (ST segment and T wave) looks different "
                            "from typical normal ECGs.",
             "not_meaning": "These changes are non-specific: reduced blood supply, medicines, salt balance, heart muscle "
                            "thickening or normal variation can all cause them. They need clinical context.",
             "sources": ["AHA2009-IV", "PTBXL"]},
    "CD": {"title": "Conduction disturbance (change in the heart's electrical pathway)",
           "explanation": "The electrical signal appears to travel through the heart more slowly or by a different route "
                          "than usual, for example a bundle branch block or an AV block.",
           "not_meaning": "Many conduction changes are stable and harmless; some need follow-up. The pattern alone does "
                          "not tell which.",
           "sources": ["AHA2009-III", "PTBXL"]},
    "HYP": {"title": "Pattern suggesting enlargement or thickening of a heart chamber (hypertrophy)",
            "explanation": "Wave sizes or shapes suggest that a heart chamber may be enlarged or its wall thickened, "
                           "for example from long-standing high blood pressure.",
            "not_meaning": "ECG voltage criteria are imperfect: they miss many cases and can be raised by a thin chest "
                           "or young age. An echocardiogram is the usual test to confirm.",
            "sources": ["AHA2009-V", "PTBXL"]},
}

# (key, label, unit, low, high, below text, above text, source); ``high`` may depend on sex (dict)
MEASUREMENTS = [
    ("hr_bpm", "Heart rate", "bpm", 60, 100, "slower than the usual resting range (bradycardia)",
     "faster than the usual resting range (tachycardia)", "AHA2007-I"),
    ("pr_ms", "PR interval", "ms", 120, 200, "shorter than usual", "longer than usual (possible first-degree AV block)",
     "AHA2009-III"),
    ("qrs_ms", "QRS duration", "ms", None, 120, None, "wide (possible bundle branch block or other conduction delay)",
     "AHA2009-III"),
    ("qtc_bazett_ms", "QTc (Bazett)", "ms", None, {"male": 450, "female": 460, None: 460}, None,
     "prolonged; above 500 ms is markedly prolonged", "AHA2009-IV"),
    ("qrs_axis_deg", "QRS axis", "degrees", -30, 90, "left axis deviation", "right axis deviation", "AHA2007-I"),
    ("sokolow_lyon_mv", "Sokolow-Lyon voltage", "mV", None, 3.5, None, "meets a voltage criterion for left "
     "ventricular hypertrophy", "AHA2009-V"),
    ("cornell_mv", "Cornell voltage", "mV", None, {"male": 2.8, "female": 2.0, None: 2.8}, None,
     "meets a voltage criterion for left ventricular hypertrophy", "AHA2009-V"),
]

REJECT_TEXT = {
    "signal_unusable": "the signal is missing, flat or saturated in too many leads",
    "no_measurable_beats": "no reliable heartbeats could be measured",
    "implausible_amplitude": "the wave sizes are implausibly small (wrong scale or gain)",
    "possible_limb_reversal": "the pattern suggests swapped arm electrodes (or, rarely, dextrocardia)",
    "out_of_distribution": "the recording is unlike the ECGs the model was developed on",
}


def _sex_key(sex) -> str | None:
    """PTB-XL coding: 0 = male, 1 = female."""
    return {0: "male", 1: "female", "male": "male", "female": "female"}.get(sex)


def measurement_notes(meas: dict, sex=None) -> list[dict]:
    """One row per reference measurement: value (None if unreliable), range text and status."""
    flags = set(filter(None, str(meas.get("flags", "")).split(";")))
    rows = []
    for key, label, unit, lo, hi, below, above, src in MEASUREMENTS:
        v = meas.get(key)
        hi_v = hi[_sex_key(sex)] if isinstance(hi, dict) else hi
        rng = (f"{lo}-{hi_v}" if lo is not None else f"< {hi_v}") + f" {unit}"
        if v is None or (isinstance(v, float) and math.isnan(v)):
            rows.append({"key": key, "label": label, "value": None, "unit": unit, "reference": rng,
                         "status": "unreliable", "note": "not measured reliably; no value is reported", "source": src})
            continue
        status, note = "within", "within the usual range"
        if lo is not None and v < lo:
            status, note = "below", below
        elif v > hi_v if key != "qrs_ms" else v >= hi_v:
            status, note = "above", above
        if key == "qtc_bazett_ms" and v > 500:
            status = "markedly_above"
        rows.append({"key": key, "label": label, "value": round(float(v), 2), "unit": unit, "reference": rng,
                     "status": status, "note": note, "source": src})
    if flags:
        rows.append({"key": "flags", "label": "Measurement warnings", "value": None, "unit": "",
                     "reference": "", "status": "info", "note": ", ".join(sorted(flags)).replace("_", " "), "source": ""})
    return rows


def interpret(a: dict, sex=None) -> dict:
    """Structured interpretation of one ``CardioLensModel.assess`` result."""
    base = {"disclaimer": DISCLAIMER, "no_reassurance": NO_REASSURANCE, "review_status": REVIEW_STATUS,
            "content_version": CONTENT_VERSION, "sources": SOURCES,
            "measurements": measurement_notes(a.get("measurements") or {}, sex)}
    if not a["accepted"]:
        reasons = [REJECT_TEXT.get(r, r.replace("_", " ")) for r in a["reject_reasons"]]
        return {**base, "status": "not_assessed", "findings": [],
                "headline": "This ECG could not be assessed reliably by CardioLens.",
                "summary": "No interpretation is given because " + "; ".join(reasons) + ". Please have the ECG read "
                           "by a clinician, or record and upload it again."}
    probs, pos = a["probabilities"], a["positive"]
    findings = [{"code": c, **{k: CATEGORY_INFO[c][k] for k in ("title", "explanation", "not_meaning", "sources")},
                 "probability": probs[c], "threshold": a["thresholds"][c]}
                for c in SUPERCLASSES if c != "NORM" and pos[c]]
    findings.sort(key=lambda f: -f["probability"])
    low_conf = bool(a.get("abstain"))
    if findings:
        headline = "Potential finding" + ("s" if len(findings) > 1 else "") + ": " + "; ".join(f["title"] for f in findings)
        summary = ("The model flagged the pattern(s) above. They are possibilities to discuss with a clinician, not "
                   "diagnoses.")
        if pos.get("NORM"):
            summary += " The model also rated the ECG as similar to normal recordings: the signals are mixed."
    elif pos.get("NORM"):
        headline, summary = CATEGORY_INFO["NORM"]["title"], CATEGORY_INFO["NORM"]["explanation"] + " " + NO_REASSURANCE
    else:
        headline = "No clear pattern"
        summary = ("The model did not rate the ECG as normal, nor flag a specific abnormal pattern. A clinician should "
                   "read it. " + NO_REASSURANCE)
    if low_conf:
        summary = ("The model is uncertain about this ECG (it is among the hardest cases), so treat the result below "
                   "as 'cannot assess reliably'. " + summary)
    return {**base, "status": "low_confidence" if low_conf else "assessed", "findings": findings,
            "headline": headline, "summary": summary, "uncertainty": a.get("uncertainty")}
