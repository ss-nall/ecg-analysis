"""Per-lead amplitude scaling fitted on TRAINING records only.

A single global mean/std per lead (not per record) keeps relative voltage between
records, which hypertrophy criteria depend on.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def fit_lead_stats(signals, n_valid=None) -> dict:
    """Mean and std per lead over cleaned training signals ``[n, samples, 12]`` (padding excluded)."""
    total, sq, count = 0.0, 0.0, 0
    for i, x in enumerate(signals):
        x = x[: n_valid[i]] if n_valid is not None else x
        total = total + x.sum(0, dtype=np.float64)
        sq = sq + (x.astype(np.float64) ** 2).sum(0)
        count += len(x)
    mean = total / count
    return {"mean": mean.tolist(), "std": np.sqrt(sq / count - mean ** 2).tolist(), "n_samples": count}


def normalize(x: np.ndarray, stats: dict) -> np.ndarray:
    return ((x - np.asarray(stats["mean"])) / np.asarray(stats["std"])).astype(np.float32)


def save_stats(stats: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2))


def load_stats(path: Path) -> dict:
    return json.loads(Path(path).read_text())
