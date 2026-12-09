"""Dataset discovery: scan dataset folders, read every WFDB header, list every image.

Outputs are cached in ``paths.metadata_dir`` because scanning ~200k files on a
synced (OneDrive) folder takes many minutes.
"""
from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.wfdb_loader import read_header_info

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".pdf"}
_IMG_NAME = re.compile(r"^(?P<record_id>D\d_\d+)_(?P<variant>[A-Za-z]*\d+)$")
_WORKERS = 16
# shortcut: header parsing is CPU-bound (GIL), so threads barely help (~13 min for ~90k headers);
# switch to ProcessPoolExecutor if rebuilds become frequent. Results are cached anyway.


def scan_files(root: Path, dataset: str) -> pd.DataFrame:
    """Every file under ``root`` with extension and size."""
    rows = []
    for dirpath, _, files in os.walk(root):
        for name in files:
            p = Path(dirpath) / name
            rows.append({
                "dataset": dataset,
                "rel_path": p.relative_to(root).as_posix(),
                "record_dir": Path(dirpath).relative_to(root).as_posix(),
                "stem": p.stem,
                "ext": p.suffix.lower() or "(none)",
                "size_bytes": p.stat().st_size,
            })
    return pd.DataFrame(rows)


def _safe_header(path: Path) -> dict:
    try:
        return read_header_info(path)
    except Exception as e:  # never silently drop: keep the row with the error
        log.warning("Unreadable header %s: %s", path, e)
        return {"record_id": path.stem, "record_path": str(path.with_suffix("")), "read_error": str(e)}


def build_signal_inventory(root: Path, dataset: str, files: pd.DataFrame) -> pd.DataFrame:
    """Read every ``.hea`` header listed in ``files`` (output of :func:`scan_files`)."""
    heads = [root / r for r in files.loc[files.ext == ".hea", "rel_path"]]
    with ThreadPoolExecutor(_WORKERS) as ex:
        rows = list(ex.map(_safe_header, heads))
    inv = pd.DataFrame(rows)
    inv.insert(0, "dataset", dataset)
    inv["rel_path"] = [Path(r).relative_to(root).as_posix() for r in inv.record_path]
    if "read_error" not in inv:
        inv["read_error"] = np.nan
    return inv.drop(columns="record_path")


def _image_size(path: Path) -> tuple[float, float]:
    if path.suffix.lower() == ".pdf":
        return np.nan, np.nan
    try:
        with Image.open(path) as im:  # reads the header only
            return im.size
    except Exception as e:
        log.warning("Unreadable image %s: %s", path, e)
        return np.nan, np.nan


def build_image_inventory(root: Path, dataset: str, files: pd.DataFrame) -> pd.DataFrame:
    """List image/PDF files and link each to its record via the file name."""
    img = files[files.ext.isin(IMAGE_EXTS)].copy()
    parts = img.stem.str.extract(_IMG_NAME)
    img["record_id"], img["variant"] = parts.record_id, parts.variant
    img["subset"] = img.record_id.str[:2]
    with ThreadPoolExecutor(_WORKERS) as ex:
        sizes = list(ex.map(_image_size, (root / r for r in img.rel_path)))
    img["width_px"], img["height_px"] = zip(*sizes) if sizes else ([], [])
    img["dataset"] = dataset
    return img.reset_index(drop=True)


def find_duplicate_signals(inv: pd.DataFrame) -> pd.DataFrame:
    """Groups of records whose per-lead header checksums are identical.

    All-zero checksums are reported separately: they usually mean an empty
    (flat) signal, not a true duplicate.
    """
    inv = inv.dropna(subset=["fingerprint"])
    dup = inv[inv.duplicated("fingerprint", keep=False)].copy()
    dup["zero_checksum"] = dup.fingerprint.str.split("|").str[2].str.split(",").map(
        lambda c: all(x == "0" for x in c))
    dup["group_size"] = dup.groupby("fingerprint").record_id.transform("size")
    dup["datasets_in_group"] = dup.groupby("fingerprint").dataset.transform(
        lambda s: ",".join(sorted(set(s))))
    return dup.sort_values(["fingerprint", "dataset"])[
        ["fingerprint", "group_size", "datasets_in_group", "zero_checksum", "dataset", "record_id", "rel_path"]]


def missing_data_report(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-dataset, per-column count and share of missing values."""
    rows = []
    for name, df in frames.items():
        for col in df.columns:
            n = int(df[col].isna().sum())
            rows.append({"table": name, "column": col, "n_rows": len(df),
                         "n_missing": n, "pct_missing": round(100 * n / max(len(df), 1), 2)})
    return pd.DataFrame(rows)


def build_inventories(cfg: dict, rebuild: bool = False) -> dict[str, pd.DataFrame]:
    """Build (or load cached) file, signal and image inventories for all datasets.

    Writes ``file_inventory.csv``, ``dataset_inventory.csv`` (one row per WFDB record),
    ``image_inventory.csv`` and ``duplicate_record_report.csv`` to the metadata dir.
    """
    out = cfg["paths"]["metadata_dir"]
    out.mkdir(parents=True, exist_ok=True)
    names = {"files": "file_inventory.csv", "signals": "dataset_inventory.csv",
             "images": "image_inventory.csv", "duplicates": "duplicate_record_report.csv"}
    if not rebuild and all((out / n).exists() for n in names.values()):
        return {k: pd.read_csv(out / n, low_memory=False) for k, n in names.items()}

    files, signals, images = [], [], []
    for ds, spec in cfg["datasets"].items():
        root = Path(spec["root"])
        if not root.exists():
            log.error("Dataset %s not found at %s", ds, root)
            continue
        log.info("Scanning %s", ds)
        f = scan_files(root, ds)
        files.append(f)
        signals.append(build_signal_inventory(root, ds, f))
        if f.ext.isin(IMAGE_EXTS).any():
            images.append(build_image_inventory(root, ds, f))

    res = {"files": pd.concat(files, ignore_index=True),
           "signals": pd.concat(signals, ignore_index=True),
           "images": pd.concat(images, ignore_index=True) if images else pd.DataFrame()}
    res["duplicates"] = find_duplicate_signals(res["signals"])
    for k, n in names.items():
        res[k].to_csv(out / n, index=False)
    return res


def write_dataset_summary(cfg: dict, inv: dict[str, pd.DataFrame], extra: dict | None = None) -> dict:
    """Write ``dataset_summary.json`` with per-dataset counts computed from the inventories."""
    sig, files = inv["signals"], inv["files"]
    summary = {}
    for ds, g in sig.groupby("dataset"):
        summary[ds] = {
            "root": str(cfg["datasets"][ds]["root"]),
            "n_files": int((files.dataset == ds).sum()),
            "file_types": files[files.dataset == ds].ext.value_counts().to_dict(),
            "n_wfdb_headers": len(g),
            "n_header_read_errors": int(g.read_error.notna().sum()),
            "n_missing_signal_file": int((~g.signal_file_exists.astype(bool)).sum()),
            "fs_hz": g.fs.value_counts().to_dict(),
            "n_leads": g.n_leads.value_counts().to_dict(),
            "duration_s": g.duration_s.value_counts().to_dict(),
        }
    if extra:
        summary.update(extra)
    path = cfg["paths"]["metadata_dir"] / "dataset_summary.json"
    path.write_text(json.dumps(summary, indent=2, default=str))
    return summary
