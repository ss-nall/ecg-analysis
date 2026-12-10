"""ECG endpoints: upload, triage, analyze, results, files, report, health."""
from __future__ import annotations

import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response

from backend.schemas.ecg import AnalysisStatus, AnalyzeRequest, Health, TriageRequest, UploadResponse
from backend.services import figures
from backend.services.analysis import run_analysis
from backend.services.report import build_report
from backend.services.storage import sniff
from src.clinical.urgency_rules import SYMPTOMS, symptom_triage
from src.preprocessing.quality_assessment import image_quality_metrics
from src.preprocessing.image_cleaning import load_image

router = APIRouter(prefix="/api/ecg", tags=["ecg"])
log = logging.getLogger("cardiolens.api")

# Upload feedback thresholds: outside everything seen in the development images (brightness >= 204, Laplacian
# variance >= 500, shorter side >= 1,700 px). Only clear outliers are flagged; the real check is grid/layout detection.
MIN_SIDE_PX, DARK, BLURRY = 800, 150, 300


def _get(request: Request, aid: str):
    try:
        return request.app.state.store.dir(aid)
    except KeyError:
        raise HTTPException(404, "analysis not found")


@router.post("/upload", response_model=UploadResponse)
async def upload(request: Request, file: UploadFile):
    cfg = request.app.state.cfg["backend"]
    limit = int(cfg["max_upload_mb"] * 2**20)
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"file larger than {cfg['max_upload_mb']} MB")
    ftype = sniff(data)
    if ftype not in cfg["allowed_types"]:
        raise HTTPException(415, "only PNG, JPEG and PDF files are accepted")
    store = request.app.state.store
    aid, path = store.create(data, ftype)
    try:
        w, h = figures.preview(path, path.parent / "original.png")
        q = image_quality_metrics(load_image(path))
    except Exception:
        log.warning("upload unreadable", extra={"run_id": aid[:8]})
        raise HTTPException(422, "the file could not be read as an image")
    warn = ([f"low resolution ({min(w, h)} px on the shorter side); use at least {MIN_SIDE_PX} px"] if min(w, h) < MIN_SIDE_PX else []) + \
           (["the image is very dark; use even lighting"] if q["brightness"] < DARK else []) + \
           (["the image looks blurred; hold the camera steady and focus on the ECG"] if q["sharpness"] < BLURRY else [])
    store.write_json(aid, "status.json", {"analysis_id": aid, "status": "uploaded", "stages": []})
    log.info("upload accepted", extra={"run_id": aid[:8], "file_type": ftype, "bytes": len(data)})
    return UploadResponse(analysis_id=aid, file_type=ftype, size_bytes=len(data), width_px=w, height_px=h, quality_warnings=warn)


@router.post("/triage")
def triage(req: TriageRequest):
    """Symptom check without AI; call before (and independently of) the ECG analysis."""
    try:
        return symptom_triage(req.symptoms) or {"level": None}
    except ValueError as e:
        raise HTTPException(422, str(e))


@router.post("/analyze", response_model=AnalysisStatus, status_code=202)
def analyze(request: Request, req: AnalyzeRequest, tasks: BackgroundTasks):
    _get(request, req.analysis_id)
    unknown = set(req.symptoms) - set(SYMPTOMS)
    if unknown:
        raise HTTPException(422, f"unknown symptoms: {sorted(unknown)}")
    if request.app.state.model is None:
        raise HTTPException(503, "model not available")
    store = request.app.state.store
    st = store.read_json(req.analysis_id, "status.json") or {}
    if st.get("status") in ("queued", "running"):
        raise HTTPException(409, "analysis already in progress")
    status = {"analysis_id": req.analysis_id, "status": "queued", "stages": []}
    store.write_json(req.analysis_id, "status.json", status)
    tasks.add_task(run_analysis, store, request.app.state.model, req.analysis_id, req.model_dump())
    return status


@router.get("/results/{analysis_id}", response_model=AnalysisStatus)
def results(request: Request, analysis_id: str):
    _get(request, analysis_id)
    store = request.app.state.store
    st = store.read_json(analysis_id, "status.json")
    done = st["status"] in ("complete", "not_assessed", "error")
    return {**st, "result": store.read_json(analysis_id, "result.json") if done else None, "files": store.files(analysis_id)}


@router.get("/files/{analysis_id}/{name}")
def file(request: Request, analysis_id: str, name: str):
    _get(request, analysis_id)
    try:
        return FileResponse(request.app.state.store.file(analysis_id, name), media_type="image/png")
    except KeyError:
        raise HTTPException(404, "file not found")


@router.get("/report/{analysis_id}")
def report(request: Request, analysis_id: str):
    folder = _get(request, analysis_id)
    store = request.app.state.store
    st, res = store.read_json(analysis_id, "status.json"), store.read_json(analysis_id, "result.json")
    if res is None:
        raise HTTPException(409, "analysis not finished")
    pdf = build_report(res, st, folder)
    return Response(pdf, media_type="application/pdf",
                    headers={"Content-Disposition": f'attachment; filename="cardiolens_report_{analysis_id[:8]}.pdf"'})


@router.get("/health", response_model=Health)
def health(request: Request):
    m = request.app.state.model
    return Health(status="ok" if m is not None else "degraded", model_loaded=m is not None,
                  model_bundle=request.app.state.cfg["model"]["deployed"], detail=request.app.state.model_error)
