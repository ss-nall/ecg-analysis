"""CardioLens FastAPI backend. Run: uvicorn backend.main:app (from the project root).

Loads the same saved model bundle the notebook evaluated (``model.deployed`` in configs/default.toml) through
``src.models.predict.CardioLensModel``; all analysis code is in ``src/``. Logs are JSON lines with analysis-id
prefixes, stages and timings: no file names, images, ages, sexes, symptoms or results.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routes import ecg, models
from backend.services.storage import Storage
from src.utils.config import PROJECT_ROOT, load_config

_STD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, r):
        d = {"time": self.formatTime(r), "level": r.levelname, "logger": r.name, "msg": r.getMessage(),
             **{k: v for k, v in vars(r).items() if k not in _STD}}
        if r.exc_info:
            d["exception"] = r.exc_info[0].__name__  # type only: messages may contain paths or values
        return json.dumps(d, default=str)


def setup_logging():
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    root = logging.getLogger("cardiolens")
    root.handlers[:] = [h]
    root.setLevel(logging.INFO)
    root.propagate = False


def create_app(load_model: bool = True) -> FastAPI:
    cfg = load_config()
    setup_logging()

    @asynccontextmanager
    async def lifespan(app):
        app.state.model, app.state.model_error = None, None
        if load_model:
            try:
                from src.models.predict import CardioLensModel
                app.state.model = CardioLensModel(cfg)
            except Exception as e:
                app.state.model_error = f"model failed to load: {type(e).__name__}"
                logging.getLogger("cardiolens").exception("model load failed")
        n = app.state.store.purge_expired()
        logging.getLogger("cardiolens").info("startup", extra={"bundle": cfg["model"]["deployed"], "purged": n})
        yield

    app = FastAPI(title="CardioLens API", version="0.8.0", lifespan=lifespan,
                  description="Research prototype. Not a medical device.")
    app.state.cfg = cfg
    storage = os.environ.get("CARDIOLENS_STORAGE_DIR") or PROJECT_ROOT / cfg["backend"]["storage_dir"]
    app.state.store = Storage(Path(storage), cfg["backend"]["retention_days"])
    app.add_middleware(CORSMiddleware, allow_origins=cfg["backend"]["cors_origins"], allow_methods=["GET", "POST"],
                       allow_headers=["*"])
    app.include_router(ecg.router)
    app.include_router(models.router)
    return app


app = create_app()
