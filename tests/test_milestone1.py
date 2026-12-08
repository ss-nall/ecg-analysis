"""Milestone 1 unit tests. Use synthetic records only; no dataset needed."""
import warnings

import numpy as np
import pandas as pd
import pytest
import wfdb

from src.data.dataset_discovery import build_signal_inventory, find_duplicate_signals, scan_files
from src.data.label_mapping import (SUPERCLASSES, add_targets, chapman_superclasses, image_db_superclasses,
                                    ptbxl_superclasses, to_multihot)
from src.data.wfdb_loader import load_record, parse_header_comments, read_header_info
from src.preprocessing.quality_assessment import signal_quality_metrics

FS = 500
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


@pytest.fixture
def record(tmp_path):
    rng = np.random.default_rng(0)
    t = np.arange(FS * 10) / FS
    x = np.stack([np.sin(2 * np.pi * 1.2 * t + i) for i in range(12)], 1) + 0.01 * rng.standard_normal((len(t), 12))
    x[:, 3] = 0.0  # one flat lead
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wfdb.wrsamp("rec1", fs=FS, units=["mV"] * 12, sig_name=LEADS, p_signal=x, fmt=["16"] * 12,
                    adc_gain=[1000.0] * 12, baseline=[0] * 12, write_dir=str(tmp_path),
                    comments=["Age: 60", "Sex: Female", "Labels: NORM, BRADY"])
    return tmp_path / "rec1", x


def test_header_and_record_roundtrip(record):
    path, x = record
    info = read_header_info(path)
    assert (info["fs"], info["n_leads"], info["n_samples"], info["duration_s"]) == (FS, 12, FS * 10, 10.0)
    assert info["signal_file_exists"] and info["hdr_labels"] == "NORM, BRADY" and info["hdr_age"] == "60"
    sig, meta = load_record(str(path) + ".hea")
    assert sig.shape == x.shape and meta["lead_names"] == LEADS
    np.testing.assert_allclose(sig, x, atol=1e-3)  # 16-bit at 1000 adu/mV


def test_missing_signal_file_is_flagged(record):
    path, _ = record
    (path.parent / "rec1.dat").unlink()
    assert read_header_info(path)["signal_file_exists"] is False


def test_inventory_and_duplicates(record):
    path, _ = record
    root = path.parent
    (root / "rec2.hea").write_text((root / "rec1.hea").read_text().replace("rec1", "rec2"))
    (root / "rec2.dat").write_bytes((root / "rec1.dat").read_bytes())
    files = scan_files(root, "toy")
    inv = build_signal_inventory(root, "toy", files)
    assert len(inv) == 2 and inv.read_error.isna().all()
    dup = find_duplicate_signals(inv)
    assert set(dup.record_id) == {"rec1", "rec2"} and (dup.group_size == 2).all()


def test_header_without_checksums_has_no_fingerprint(record):
    path, _ = record
    hea = path.with_suffix(".hea")
    # drop the init_value and checksum fields: "<file> 16 1000.0(0)/mV 16 0 <init> <checksum> 0 <name>"
    lines = hea.read_text().splitlines()
    lines[1:13] = [" ".join(l.split()[:5] + [l.split()[-1]]) for l in lines[1:13]]
    hea.write_text("\n".join(lines) + "\n")
    assert read_header_info(path)["fingerprint"] is None


def test_parse_header_comments():
    assert parse_header_comments(["#Dx: 1,2", "# Labels: ", "no colon"]) == {"dx": "1,2", "labels": ""}


def test_ptbxl_superclasses():
    scp = pd.DataFrame({"diagnostic": [1, 1, np.nan], "diagnostic_class": ["MI", "CD", np.nan]},
                       index=["IMI", "CRBBB", "SR"])
    assert ptbxl_superclasses({"IMI": 100, "CRBBB": 0, "SR": 0}, scp) == ["CD", "MI"]
    assert ptbxl_superclasses({"SR": 0}, scp) == []


def test_chapman_mapping_rules():
    assert chapman_superclasses([426783006]) == ["NORM"]                 # SR alone -> derived NORM
    assert chapman_superclasses([426783006, 59118001]) == ["CD"]          # SR + RBBB -> not NORM
    assert chapman_superclasses([164889003]) == []                        # AF: rhythm, unmapped
    assert chapman_superclasses([164865005, 164873001]) == ["HYP", "MI"]


def test_image_db_labels_and_targets():
    assert image_db_superclasses(["Old MI", "BRADY", "STTC"]) == ["MI", "STTC"]
    assert image_db_superclasses(["Acute MI", "PVC"]) == ["MI"]
    df = add_targets(pd.DataFrame({"superclasses": [["MI", "STTC"], []]}))
    assert df[SUPERCLASSES].values.tolist() == [[0, 1, 1, 0, 0], [0, 0, 0, 0, 0]]
    assert df.label_status.tolist() == ["labelled", "no_superclass"]
    assert to_multihot([["XYZ"]]).sum() == 0


def test_signal_quality_metrics(record):
    _, x = record
    q = signal_quality_metrics(x, FS)
    assert q["n_flat_leads"] == 1 and q["nan_frac"] == 0
    t = np.arange(FS * 10) / FS
    hum = np.tile(np.sin(2 * np.pi * 50 * t)[:, None], (1, 12))
    assert signal_quality_metrics(hum, FS)["powerline_ratio"] > 0.9
