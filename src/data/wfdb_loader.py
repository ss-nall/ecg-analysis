"""WFDB record access shared by notebook, backend and tests.

Works for both ``.dat`` (PTB-XL, ECG-Image-Database) and ``.mat`` (Chapman-Shaoxing)
records: the signal file name is read from the header, never assumed.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import wfdb


def _record_base(path: str | Path) -> str:
    """Accept 'x/rec', 'x/rec.hea' or 'x/rec.dat' and return 'x/rec' for WFDB."""
    p = Path(path)
    return str(p.with_suffix("")) if p.suffix in {".hea", ".dat", ".mat"} else str(p)


def parse_header_comments(comments: list[str]) -> dict[str, str]:
    """Turn header comments like '#Age: 85' / '# Labels: NORM' into a dict."""
    out = {}
    for c in comments:
        key, sep, val = c.lstrip("#").partition(":")
        if sep:
            out[key.strip().lower()] = val.strip()
    return out


def read_header_info(path: str | Path) -> dict:
    """Read one WFDB header and return flat, inventory-ready metadata."""
    base = _record_base(path)
    h = wfdb.read_header(base)
    sigs = h.signals
    sig_files = sorted({s.file_name for s in sigs})
    info = {
        "record_id": h.record_name,
        "record_path": base,
        "fs": h.fs,
        "n_leads": h.n_signals,
        "n_samples": h.n_frames,
        "duration_s": h.n_frames / h.fs if h.fs else np.nan,
        "lead_names": ",".join(s.name for s in sigs),
        "units": ",".join(sorted({str(s.units) for s in sigs})),
        "adc_gain": ",".join(sorted({str(s.adc_gain) for s in sigs})),
        "signal_files": ",".join(sig_files),
        "signal_format": ",".join(sorted({str(s.format) for s in sigs})),
        "signal_file_exists": all((Path(base).parent / f).exists() for f in sig_files),
        # 16-bit per-lead checksums: a cheap fingerprint to detect identical signals across datasets.
        # Checksums are optional in WFDB; without them there is no fingerprint (never a false duplicate).
        "fingerprint": (f"{h.fs}|{h.n_frames}|" + ",".join(str(s.checksum) for s in sigs)
                        if all(s.checksum is not None for s in sigs) else None),
    }
    info.update({f"hdr_{k}": v for k, v in parse_header_comments(h.comments).items()})
    return info


def load_record(path: str | Path) -> tuple[np.ndarray, dict]:
    """Load a record as physical units.

    Returns ``(signal, meta)`` where ``signal`` is float32 ``[n_samples, n_leads]``
    in the header's units (mV for all three datasets) and ``meta`` holds fs,
    lead names, units and parsed header comments.
    """
    base = _record_base(path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        # Chapman headers use "24-Mar-2021" dates; wfdb ignores them and warns on every read.
        warnings.filterwarnings("ignore", message="The base (time|date) is not a valid")
        rec = wfdb.read_record(base, layout="uniform").to_legacy_record()
    meta = {
        "record_id": rec.record_name,
        "fs": rec.fs,
        "lead_names": list(rec.sig_name),
        "units": list(rec.units),
        "comments": parse_header_comments(rec.comments or []),
    }
    return rec.p_signal.astype(np.float32), meta
