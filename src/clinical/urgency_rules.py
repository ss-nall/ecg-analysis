"""Urgency guidance (Milestone 7): a separate safety layer on patient-reported symptoms and the model result.

* ``symptom_triage(symptoms)`` needs no AI: an emergency symptom returns emergency advice at once. Callers (backend,
  frontend) run it *before* the ECG analysis.
* ``assess_urgency(symptoms, assessment)`` combines symptoms, model findings and measurements; the highest level of
  every rule that fires wins. Each rule carries its rationale and basis.

Levels: ``emergency`` (call emergency services now), ``prompt`` (see a doctor within 24-48 hours), ``routine`` (share
with your doctor at the next opportunity). There is no "all clear" level: a negative model result never lowers the
level that symptoms set, and every output carries the no-reassurance statement.

REVIEW STATUS: these rules are working assumptions drafted from general emergency-care advice (chest pain, fainting,
severe breathlessness) and ECG guidelines, WITHOUT clinician review. They must be reviewed and approved by qualified
clinicians before any use with patients.
"""
from __future__ import annotations

import math

from src.clinical.interpretation import NO_REASSURANCE

RULES_VERSION = "2026-12-v1-unreviewed"
REVIEW_STATUS = "Working assumptions; NOT clinician-approved. Pending cardiologist review."
LEVELS = ["routine", "prompt", "emergency"]

SYMPTOMS = {  # key: (label shown to the user, level the symptom alone sets)
    "chest_pain": ("Chest pain, pressure or tightness", "emergency"),
    "pain_spreading": ("Pain spreading to the arm, jaw, neck or back", "emergency"),
    "severe_breathlessness": ("Severe shortness of breath, or breathless at rest", "emergency"),
    "fainting": ("Fainting, or nearly fainting", "emergency"),
    "cold_sweat": ("Cold sweat or nausea together with chest discomfort", "emergency"),
    "palpitations": ("Racing, pounding or irregular heartbeat", "prompt"),
    "dizziness": ("Dizziness or light-headedness", "prompt"),
    "exertional_breathlessness": ("Shortness of breath on exertion", "prompt"),
    "ankle_swelling": ("New swelling of the ankles or legs", "prompt"),
    "fatigue": ("Unusual tiredness", "routine"),
}

ADVICE = {
    "emergency": ("Call your local emergency number now (in India: 112, or 108 for an ambulance). Do not wait for, or "
                  "rely on, the ECG analysis."),
    "prompt": "Contact a doctor within the next 24-48 hours and show them this ECG and report.",
    "routine": "Share this ECG and report with your doctor at your next opportunity.",
}

RULES = [  # id, level, description, rationale, basis
    ("S1", "emergency", "Any emergency symptom reported",
     "Chest pain, fainting or severe breathlessness can signal a heart attack or dangerous arrhythmia; the ECG must not "
     "delay care, and a normal-looking ECG does not exclude these.", "general emergency-care advice"),
    ("E1", "emergency", "Myocardial-infarction pattern together with any cardiac symptom",
     "An infarction pattern with symptoms may be an acute coronary syndrome.", "UDMI4 (assumption)"),
    ("E2", "emergency", "Heart rate < 40 or > 150 bpm together with any cardiac symptom",
     "Very slow or very fast rates with symptoms may be haemodynamically significant.", "assumption"),
    ("P1", "prompt", "Any prompt-level symptom reported",
     "Palpitations, dizziness or exertional breathlessness deserve medical review whatever the ECG shows.", "assumption"),
    ("P2", "prompt", "Myocardial-infarction pattern (no symptoms)",
     "May be an old infarct, but needs clinical confirmation soon.", "assumption"),
    ("P3", "prompt", "ST segment / T wave changes", "Non-specific but may reflect ischaemia; needs clinical context.",
     "AHA2009-IV (assumption)"),
    ("P4", "prompt", "Heart rate < 40 or > 150 bpm (no symptoms)", "Extreme rate needs review.", "assumption"),
    ("P5", "prompt", "QTc above 500 ms", "Markedly prolonged QT raises the risk of dangerous arrhythmia.",
     "AHA2009-IV"),
    ("R1", "routine", "Conduction disturbance or hypertrophy pattern",
     "Often stable; worth assessing at a routine visit.", "assumption"),
    ("R2", "routine", "ECG could not be assessed, or the model is uncertain",
     "The ECG still needs a clinician's read; uncertainty is not reassurance.", "assumption"),
    ("R3", "routine", "No flagged findings and no prompt or emergency symptom", NO_REASSURANCE, "assumption"),
]
RULE_INFO = {r[0]: dict(zip(("id", "level", "description", "rationale", "basis"), r)) for r in RULES}

CARDIAC = {k for k, (_, lvl) in SYMPTOMS.items() if lvl in ("emergency", "prompt")}


def _validate(symptoms) -> set[str]:
    s = set(symptoms or [])
    unknown = s - set(SYMPTOMS)
    if unknown:
        raise ValueError(f"unknown symptom keys: {sorted(unknown)}")
    return s


def _result(fired: list[str]) -> dict:
    level = max((RULE_INFO[r]["level"] for r in fired), key=LEVELS.index)
    return {"level": level, "advice": ADVICE[level], "rules_fired": [RULE_INFO[r] for r in fired],
            "no_reassurance": NO_REASSURANCE, "rules_version": RULES_VERSION, "review_status": REVIEW_STATUS}


def symptom_triage(symptoms) -> dict | None:
    """Emergency advice from symptoms alone (no AI). None if no emergency symptom."""
    s = _validate(symptoms)
    return _result(["S1"]) if any(SYMPTOMS[k][1] == "emergency" for k in s) else None


def assess_urgency(symptoms, assessment: dict | None) -> dict:
    """Urgency from symptoms and (optionally) a ``CardioLensModel.assess`` result."""
    s = _validate(symptoms)
    fired = []
    if any(SYMPTOMS[k][1] == "emergency" for k in s):
        fired.append("S1")
    if any(SYMPTOMS[k][1] == "prompt" for k in s):
        fired.append("P1")
    cardiac = bool(s & CARDIAC)
    if assessment is None or not assessment["accepted"] or assessment.get("abstain"):
        fired.append("R2")
    if assessment is not None and assessment["accepted"]:
        pos, m = assessment["positive"], assessment.get("measurements") or {}
        hr, qtc = m.get("hr_bpm"), m.get("qtc_bazett_ms")
        ok = lambda v: v is not None and not (isinstance(v, float) and math.isnan(v))
        extreme_rate = ok(hr) and (hr < 40 or hr > 150)
        if pos.get("MI"):
            fired.append("E1" if cardiac else "P2")
        if extreme_rate:
            fired.append("E2" if cardiac else "P4")
        if pos.get("STTC"):
            fired.append("P3")
        if ok(qtc) and qtc > 500:
            fired.append("P5")
        if pos.get("CD") or pos.get("HYP"):
            fired.append("R1")
    if not fired:
        fired.append("R3")
    return _result(fired)
