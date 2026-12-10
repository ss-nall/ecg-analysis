"""Server-side storage of uploads and results: one folder per analysis, named by a random id.

Files are identified by their content signature (never by the client's name or extension), the client's file name is
never stored or logged, ids are validated before any path is built, and folders older than the retention period are
deleted.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

SIGNATURES = {b"\x89PNG\r\n\x1a\n": "png", b"\xff\xd8\xff": "jpeg", b"%PDF-": "pdf"}
EXT = {"png": ".png", "jpeg": ".jpg", "pdf": ".pdf"}
ID_RE = re.compile(r"^[0-9a-f]{32}$")
FILE_RE = re.compile(r"^[a-z0-9_]+\.(png|json|pdf)$")


def sniff(data: bytes) -> str | None:
    return next((t for sig, t in SIGNATURES.items() if data.startswith(sig)), None)


def to_jsonable(x):
    """numpy / NaN-safe JSON conversion (NaN and inf become null)."""
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return to_jsonable(x.tolist())
    if isinstance(x, (np.floating, float)):
        return None if math.isnan(x) or math.isinf(x) else float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


class Storage:
    def __init__(self, root: Path, retention_days: float):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.retention_s = retention_days * 86400

    def dir(self, analysis_id: str) -> Path:
        if not ID_RE.match(analysis_id):
            raise KeyError(analysis_id)
        d = self.root / analysis_id
        if not d.is_dir():
            raise KeyError(analysis_id)
        return d

    def create(self, data: bytes, file_type: str) -> tuple[str, Path]:
        aid = uuid.uuid4().hex
        d = self.root / aid
        d.mkdir()
        p = d / f"input{EXT[file_type]}"
        p.write_bytes(data)
        return aid, p

    def input_path(self, analysis_id: str) -> Path:
        return next(self.dir(analysis_id).glob("input.*"))

    def write_json(self, analysis_id: str, name: str, obj) -> None:
        d = self.dir(analysis_id)
        tmp = d / f".{name}.tmp"
        tmp.write_text(json.dumps(to_jsonable(obj)), encoding="utf-8")
        os.replace(tmp, d / name)  # atomic: a reader never sees a half-written file

    def read_json(self, analysis_id: str, name: str):
        p = self.dir(analysis_id) / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def file(self, analysis_id: str, name: str) -> Path:
        if not FILE_RE.match(name) or name.startswith("input"):  # only generated files are served, never the upload
            raise KeyError(name)
        p = self.dir(analysis_id) / name
        if not p.is_file():
            raise KeyError(name)
        return p

    def files(self, analysis_id: str) -> list[str]:
        return sorted(p.name for p in self.dir(analysis_id).iterdir()
                      if FILE_RE.match(p.name) and p.suffix == ".png" and not p.name.startswith("input"))

    def purge_expired(self) -> int:
        now, n = time.time(), 0
        for d in self.root.iterdir():
            if d.is_dir() and ID_RE.match(d.name) and now - d.stat().st_mtime > self.retention_s:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        return n
