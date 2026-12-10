"""End-to-end CardioLens analysis of one ECG image or PDF (Stage 16 integration).

image -> image preprocessing -> lead detection -> waveform segmentation -> signal reconstruction (``digitize_image``)
-> signal preprocessing, feature extraction, prediction, uncertainty, quality gate (``CardioLensModel.assess``)
-> explainability (``CardioLensModel.explain``) -> clinical interpretation -> urgency guidance.

Each stage records its status and duration; a failing stage stops the analysis with a reason instead of producing an
unreliable interpretation. Emergency symptoms are triaged first, without any AI. Used by the backend and by notebook
section 18, so both run the same code. Logs carry stage names and timings only, never patient data or file names.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from src.clinical.interpretation import interpret
from src.clinical.urgency_rules import assess_urgency, symptom_triage
from src.digitization.reconstruction import digitize_image

log = logging.getLogger("cardiolens.pipeline")
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
STAGES = ["symptom_triage", "digitization", "assessment", "explanation", "interpretation", "urgency"]
DIGITIZATION_TEXT = {
    "no_grid": "no ECG grid was found: the image may not be an ECG, or it is too blurred, dark or cropped",
    "no_layout": "the lead layout could not be recognised (supported: 3x4 with rhythm strip, 6x2, 12x1, 6x1 pages)",
    "needs_page": "this is a single-column 6-lead page: say whether it shows the limb or the chest leads",
    "scale_check": "the printed timing does not match the detected layout, so timing and amplitude are untrustworthy",
}
IMAGE_NOTE = ("Results from ECG images are less reliable than from digital recordings: a printed page shows only "
              "2.5 seconds of most leads, and the model can then over-call heart-attack patterns and miss thickening "
              "patterns (validation report, Experiment B′). Treat image results as research output only.")
MIN_LEADS = 8  # fewer reconstructed leads than this: too little of the ECG to assess


def analyze_image(source: str | Path, model, symptoms=(), age: float | None = None, sex: int | None = None,
                  page: str | None = None, explain: bool = True, on_stage=None, run_id: str = "-") -> dict:
    """Full analysis. ``model``: a ``CardioLensModel``. ``on_stage(name)`` is called as each stage starts (progress).
    Returns status ("complete", "not_assessed" or "error"), per-stage records, and each stage's output."""
    res = {"status": "complete", "stages": [], "reason": None, "triage": None, "digitization": None,
           "assessment": None, "explanation": None, "interpretation": None, "urgency": None,
           "notice": IMAGE_NOTE}

    def run(name, fn):
        if on_stage:
            on_stage(name)
        t = time.perf_counter()
        try:
            out = fn()
            res["stages"].append({"stage": name, "status": "ok", "seconds": round(time.perf_counter() - t, 3)})
            log.info("stage done", extra={"run_id": run_id, "stage": name, "seconds": round(time.perf_counter() - t, 3)})
            return out
        except Exception as e:
            res["stages"].append({"stage": name, "status": "error", "error": type(e).__name__})
            log.exception("stage failed", extra={"run_id": run_id, "stage": name})
            raise

    try:
        res["triage"] = run("symptom_triage", lambda: symptom_triage(symptoms))  # before any AI
        d = run("digitization", lambda: digitize_image(source, fs=500.0, page=page, keep_images=True))
        sig = d.get("signal")
        n_leads = 0 if sig is None else int((~np.isnan(sig).all(0)).sum())
        res["digitization"] = {"status": d["status"], "layout": (d.get("layout") or {}).get("layout"),
                               "calibration": d.get("calibration"), "leads_reconstructed": n_leads,
                               "lead_report": d.get("lead_report"), "image_quality": d.get("quality"),
                               "image": d.get("image"), "lead_boxes": [{k: b[k] for k in ("lead", "x0", "x1", "y0", "y1")}
                                                                       for b in d.get("leads", [])],
                               "signal": sig}
        if d["status"] != "ok" or n_leads < MIN_LEADS:
            res["status"] = "not_assessed"
            res["reason"] = DIGITIZATION_TEXT.get(d["status"], f"only {n_leads} of 12 leads could be reconstructed")
        else:
            a = run("assessment", lambda: model.assess(sig, 500.0, LEADS, age, sex))
            res["assessment"] = a
            if a["accepted"] and explain:
                flagged = [c for c, v in a["positive"].items() if v and c != "NORM"]
                res["explanation"] = run("explanation", lambda: model.explain(sig, 500.0, LEADS, flagged)) if flagged else None
            res["interpretation"] = run("interpretation", lambda: interpret(a, sex))
            if not a["accepted"]:
                res["status"] = "not_assessed"
                res["reason"] = res["interpretation"]["summary"]
        res["urgency"] = run("urgency", lambda: assess_urgency(symptoms, res["assessment"]))
    except Exception as e:
        res["status"], res["reason"] = "error", f"analysis failed at stage '{res['stages'][-1]['stage']}' ({type(e).__name__})"
        if res["urgency"] is None and res["stages"][0]["status"] == "ok":  # guidance even when the analysis fails
            res["urgency"] = assess_urgency(symptoms, None)
    return res
