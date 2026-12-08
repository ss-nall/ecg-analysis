"""Central configuration loader. One config file drives notebook, backend and tests."""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.toml"


def load_config(path: str | Path | None = None) -> dict:
    """Load the TOML config and resolve every path to an absolute Path.

    The ``CARDIOLENS_DATA_DIR`` environment variable overrides ``paths.data_dir``
    so no machine-specific location is ever hardcoded. A relative value is
    resolved against the project root, not the current working directory.
    """
    with open(path or DEFAULT_CONFIG, "rb") as f:
        cfg = tomllib.load(f)

    paths = cfg["paths"]
    data_dir = (PROJECT_ROOT / os.environ.get("CARDIOLENS_DATA_DIR", paths["data_dir"])).resolve()
    paths["data_dir"] = data_dir
    for key in ("metadata_dir", "artifacts_dir"):
        paths[key] = PROJECT_ROOT / paths[key]
    for ds in cfg["datasets"].values():
        ds["root"] = data_dir / ds["root"]
    return cfg
