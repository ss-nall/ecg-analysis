"""Milestone 8: backend API (security, validation, end-to-end analysis, report, logging hygiene)."""
import io
import logging
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from src.utils.config import load_config

CFG = load_config()
SAMPLE = CFG["datasets"]["ecg_image_db"]["root"] / "D0" / "D0_000127" / "D0_000127_02.png"
MODEL_READY = (CFG["paths"]["artifacts_dir"] / "models" / CFG["model"]["deployed"] / "uncertainty.joblib").exists()


@pytest.fixture
def bare(tmp_path, monkeypatch):
    monkeypatch.setenv("CARDIOLENS_STORAGE_DIR", str(tmp_path))
    with TestClient(create_app(load_model=False)) as c:
        yield c


def png_bytes(h=900, w=1200):
    import cv2
    ok, b = cv2.imencode(".png", np.full((h, w, 3), 255, np.uint8))
    return b.tobytes()


def test_upload_validation_and_ids(bare):
    r = bare.post("/api/ecg/upload", files={"file": ("x.png", b"not an image at all", "image/png")})
    assert r.status_code == 415                                   # content signature, not extension
    r = bare.post("/api/ecg/upload", files={"file": ("ecg.txt", png_bytes(), "text/plain")})
    assert r.status_code == 200 and r.json()["file_type"] == "png"  # name/type header ignored
    aid = r.json()["analysis_id"]
    assert bare.get(f"/api/ecg/results/{aid}").json()["status"] == "uploaded"
    assert "original.png" in bare.get(f"/api/ecg/results/{aid}").json()["files"]
    for bad in ("../../etc", "0" * 32, "ABC"):
        assert bare.get(f"/api/ecg/results/{bad}").status_code == 404
    assert bare.get(f"/api/ecg/files/{aid}/..%2Finput.png").status_code == 404
    assert bare.get(f"/api/ecg/files/{aid}/input.png").status_code == 404   # the original upload is never served
    small = bare.post("/api/ecg/upload", files={"file": ("a.png", png_bytes(300, 400), "image/png")}).json()
    assert any("low resolution" in w for w in small["quality_warnings"])


def test_size_limit_and_no_model(bare):
    bare.app.state.cfg["backend"]["max_upload_mb"] = 0.001
    assert bare.post("/api/ecg/upload", files={"file": ("a.png", png_bytes(), "image/png")}).status_code == 413
    bare.app.state.cfg["backend"]["max_upload_mb"] = 15
    aid = bare.post("/api/ecg/upload", files={"file": ("a.png", png_bytes(), "image/png")}).json()["analysis_id"]
    assert bare.get("/api/ecg/health").json()["status"] == "degraded"
    assert bare.post("/api/ecg/analyze", json={"analysis_id": aid}).status_code == 503
    assert bare.post("/api/ecg/analyze", json={"analysis_id": aid, "symptoms": ["nope"]}).status_code == 422
    assert bare.post("/api/ecg/analyze", json={"analysis_id": aid, "age": 300}).status_code == 422


def test_triage_without_ai(bare):
    assert bare.post("/api/ecg/triage", json={"symptoms": ["fainting"]}).json()["level"] == "emergency"
    assert bare.post("/api/ecg/triage", json={"symptoms": ["fatigue"]}).json()["level"] is None
    assert bare.post("/api/ecg/triage", json={"symptoms": ["unknown"]}).status_code == 422


@pytest.mark.skipif(not (MODEL_READY and SAMPLE.exists()), reason="model bundle or sample image not available")
def test_end_to_end_analysis_report_and_clean_logs(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("CARDIOLENS_STORAGE_DIR", str(tmp_path))
    with TestClient(create_app()) as c:
        logging.getLogger("cardiolens").addHandler(caplog.handler)
        assert c.get("/api/ecg/health").json()["model_loaded"]
        info = c.get("/api/models/info").json()
        assert info["categories"] == ["NORM", "MI", "STTC", "CD", "HYP"] and info["model_bundle"] == CFG["model"]["deployed"]
        aid = c.post("/api/ecg/upload", files={"file": ("patient_name_scan.png", SAMPLE.read_bytes(), "image/png")}).json()["analysis_id"]
        assert c.post("/api/ecg/analyze", json={"analysis_id": aid, "symptoms": ["palpitations"], "age": 61, "sex": "female"}).status_code == 202
        for _ in range(240):
            st = c.get(f"/api/ecg/results/{aid}").json()
            if st["status"] in ("complete", "not_assessed", "error"):
                break
            time.sleep(0.5)
        assert st["status"] == "complete", st
        res = st["result"]
        assert res["interpretation"]["findings"] is not None and res["urgency"]["level"] in ("prompt", "emergency")
        assert "2.5 seconds" in res["notice"]  # image-input limitation reaches the client
        assert {"leads.png", "waveforms.png"} <= set(st["files"])
        assert [s["stage"] for s in st["stages"]][:3] == ["symptom_triage", "digitization", "assessment"]
        pdf = c.get(f"/api/ecg/report/{aid}")
        assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF")
        from backend.main import JsonFormatter
        lines = [JsonFormatter().format(r) for r in caplog.records if r.name.startswith("cardiolens")]
        assert lines
        for secret in ("patient_name_scan", "palpitations", "female", '"age"', '"sex"', '"symptoms"', tmp_path.name):
            assert not any(secret in ln for ln in lines), secret
