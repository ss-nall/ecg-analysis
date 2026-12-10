"""Milestone 7: clinical interpretation and urgency rules (no data needed)."""
import math

import pytest

from src.clinical.interpretation import NO_REASSURANCE, interpret, measurement_notes
from src.clinical.urgency_rules import RULES, SYMPTOMS, assess_urgency, symptom_triage

TH = {c: 0.5 for c in ["NORM", "MI", "STTC", "CD", "HYP"]}


def result(pos=(), accepted=True, abstain=False, **meas):
    probs = {c: (0.9 if c in pos else 0.1) for c in TH}
    m = {"hr_bpm": 72.0, "pr_ms": 160.0, "qrs_ms": 90.0, "qtc_bazett_ms": 420.0, "qrs_axis_deg": 40.0,
         "sokolow_lyon_mv": 2.0, "cornell_mv": 1.0, "flags": "", **meas}
    return {"accepted": accepted, "reject_reasons": [] if accepted else ["implausible_amplitude"],
            "probabilities": probs if accepted else None, "positive": {c: c in pos for c in TH} if accepted else None,
            "thresholds": TH, "abstain": abstain, "uncertainty": 0.3, "measurements": m}


def test_emergency_symptoms_need_no_ai_and_dominate_a_normal_ecg():
    assert symptom_triage(["chest_pain"])["level"] == "emergency"
    assert symptom_triage(["palpitations"]) is None and symptom_triage([]) is None
    u = assess_urgency(["fainting"], result(pos=["NORM"]))
    assert u["level"] == "emergency" and "112" in u["advice"]
    assert assess_urgency(["chest_pain"], None)["level"] == "emergency"


def test_negative_result_never_reassures():
    i = interpret(result(pos=["NORM"]))
    assert i["findings"] == [] and NO_REASSURANCE in i["summary"]
    u = assess_urgency([], result(pos=["NORM"]))
    assert u["level"] == "routine" and u["no_reassurance"] == NO_REASSURANCE
    for text in (i["headline"], i["summary"], u["advice"]):
        assert not any(w in text.lower() for w in ("healthy heart", "all clear", "nothing to worry", "you are fine"))


def test_findings_drive_levels_and_highest_wins():
    assert assess_urgency([], result(pos=["MI"]))["level"] == "prompt"
    assert assess_urgency(["dizziness"], result(pos=["MI"]))["level"] == "emergency"
    assert assess_urgency([], result(pos=["HYP"]))["level"] == "routine"
    assert assess_urgency([], result(pos=["HYP"], qtc_bazett_ms=520.0))["level"] == "prompt"
    assert assess_urgency([], result(hr_bpm=35.0))["level"] == "prompt"
    assert assess_urgency(["palpitations"], result(hr_bpm=170.0))["level"] == "emergency"
    ids = [r["id"] for r in assess_urgency(["palpitations"], result(pos=["STTC", "CD"]))["rules_fired"]]
    assert set(ids) == {"P1", "P3", "R1"}


def test_unassessable_input_gets_no_interpretation_but_still_guidance():
    i = interpret(result(accepted=False))
    assert i["status"] == "not_assessed" and i["findings"] == [] and "wave sizes" in i["summary"]
    assert assess_urgency([], result(accepted=False))["level"] == "routine"
    assert assess_urgency(["dizziness"], result(accepted=False))["level"] == "prompt"
    assert interpret(result(pos=["MI"], abstain=True))["status"] == "low_confidence"


def test_measurements_flag_unreliable_values_and_ranges():
    rows = {r["key"]: r for r in measurement_notes({"hr_bpm": 45.0, "pr_ms": math.nan, "qrs_ms": 130.0,
                                                    "qtc_bazett_ms": 455.0, "flags": "no_consistent_p_wave"}, sex=0)}
    assert rows["hr_bpm"]["status"] == "below" and rows["pr_ms"]["value"] is None and rows["pr_ms"]["status"] == "unreliable"
    assert rows["qrs_ms"]["status"] == "above" and rows["qtc_bazett_ms"]["status"] == "above"       # male limit 450
    assert measurement_notes({"qtc_bazett_ms": 455.0}, sex=1)[3]["status"] == "within"            # female limit 460
    assert rows["cornell_mv"]["status"] == "unreliable" and "no consistent p wave" in rows["flags"]["note"]


def test_rules_and_inputs_are_documented_and_validated():
    assert all(r[3] and r[4] for r in RULES) and all(lbl for lbl, _ in SYMPTOMS.values())
    with pytest.raises(ValueError):
        assess_urgency(["made_up_symptom"], None)
    f = interpret(result(pos=["MI", "HYP"]))["findings"]
    assert [x["code"] for x in f] == ["MI", "HYP"] and all(x["not_meaning"] and x["sources"] for x in f)
