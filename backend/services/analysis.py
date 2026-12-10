"""Runs one analysis in the background and keeps its status file current (for progress polling)."""
from __future__ import annotations

import logging
import threading

from src.pipeline import analyze_image

from backend.services import figures
from backend.services.storage import Storage

log = logging.getLogger("cardiolens.analysis")
_LOCK = threading.Lock()  # one analysis at a time: the models use all CPU threads


def _public(res: dict) -> dict:
    """Result without arrays or images (those are written as PNG files)."""
    d = res["digitization"] or {}
    a = res["assessment"]
    e = res["explanation"]
    return {"triage": res["triage"], "urgency": res["urgency"], "interpretation": res["interpretation"], "notice": res.get("notice"),
            "digitization": {k: d.get(k) for k in ("status", "layout", "calibration", "leads_reconstructed",
                                                   "image_quality")} if d else None,
            "assessment": a,
            "explanation": {"network": e["network"], "lead_importance": {c: v["lead_importance"] for c, v in e["classes"].items()}}
            if e else None}


def run_analysis(store: Storage, model, aid: str, req: dict) -> None:
    status = {"analysis_id": aid, "status": "running", "current_stage": None, "stages": [], "reason": None}

    def on_stage(name):
        status["current_stage"] = name
        store.write_json(aid, "status.json", status)

    with _LOCK:
        store.write_json(aid, "status.json", status)
        try:
            sex = {"male": 0, "female": 1}.get(req.get("sex"))
            res = analyze_image(store.input_path(aid), model, req.get("symptoms", []), req.get("age"), sex,
                                req.get("page"), req.get("explain", True), on_stage, run_id=aid[:8])
            d, folder = res["digitization"], store.dir(aid)
            if d and d.get("image") is not None:
                figures.lead_overlay(d["image"], d["lead_boxes"], folder / "leads.png")
            if d and d.get("signal") is not None:
                figures.waveforms(d["signal"], 500.0, folder / "waveforms.png", "Reconstructed 12-lead ECG (mV)")
            if res["explanation"]:
                e = res["explanation"]
                for c, v in e["classes"].items():
                    figures.saliency(e["signal"], e["fs"], v["saliency"], v["lead_importance"], c, folder / f"saliency_{c.lower()}.png")
            status.update(status=res["status"], current_stage=None, stages=res["stages"], reason=res["reason"])
            store.write_json(aid, "result.json", _public(res))
        except Exception:
            log.exception("analysis failed", extra={"run_id": aid[:8]})
            status.update(status="error", current_stage=None, reason="internal error while processing the analysis")
        store.write_json(aid, "status.json", status)
    log.info("analysis finished", extra={"run_id": aid[:8], "status": status["status"]})

