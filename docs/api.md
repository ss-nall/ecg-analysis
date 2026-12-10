# CardioLens API (Milestone 8)

FastAPI backend in `backend/`; all analysis code lives in `src/` and is shared with the notebook.

```bash
uvicorn backend.main:app --port 8000          # from the project root; OpenAPI docs at http://localhost:8000/docs
cd frontend && npm install && npm run dev     # React app at http://localhost:5173 (proxies /api to port 8000)
```

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/ecg/upload` | multipart `file` (PNG, JPEG or PDF, ≤ `backend.max_upload_mb`). Type is checked by file signature, not name. Returns `analysis_id`, size, dimensions and quick image warnings. |
| POST | `/api/ecg/triage` | `{"symptoms": [...]}` → emergency advice from symptoms alone (no AI), or `{"level": null}`. Call it before the analysis. |
| POST | `/api/ecg/analyze` | `{"analysis_id", "symptoms", "age", "sex", "page", "explain"}` → 202; runs the pipeline in the background. |
| GET | `/api/ecg/results/{analysis_id}` | status (`uploaded`, `queued`, `running`, `complete`, `not_assessed`, `error`), current stage, per-stage timings and, when finished, the result (triage, digitisation summary, assessment, explanation, interpretation, urgency) and figure names. |
| GET | `/api/ecg/files/{analysis_id}/{name}` | generated PNG figures (`original.png`, `leads.png`, `waveforms.png`, `saliency_<class>.png`). The uploaded file itself is never served back. |
| GET | `/api/ecg/report/{analysis_id}` | PDF report. |
| GET | `/api/ecg/health` | service status and whether the model bundle loaded. |
| GET | `/api/models/info` | deployed bundle, categories, thresholds, calibration, symptom list, content/rule versions, review status, intended use. |

**Model:** `CardioLensModel(cfg)` loads `artifacts/models/<model.deployed>/uncertainty.joblib` and the checkpoints it
names: the same bundle the notebook evaluated (notebook section 18 checks that the API returns identical predictions).

**Data handling:**
* uploads and results are stored under `backend.storage_dir` (default `data/uploads/`, git-ignored; override with
  `CARDIOLENS_STORAGE_DIR`), one folder per random 128-bit id; ids and file names are validated before any path is
  built; folders older than `backend.retention_days` are deleted at startup;
* the client's file name is never stored or logged; logs are JSON lines with an 8-character id prefix, stage names,
  timings and status only (no file names, images, age, sex, symptoms or findings);
* CORS is limited to `backend.cors_origins`.

**Not implemented (research prototype):** authentication, PostgreSQL, object storage, rate limiting, HTTPS
termination, audit log. These belong to Milestone 10 (deployment) and must exist before any use beyond a local machine.
