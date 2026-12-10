"""Milestone 6: Integrated Gradients, calibration, uncertainty, OOD detection, quality gate, selective prediction."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from src.clinical.uncertainty import (MahalanobisOOD, abstention_threshold, apply_calibrators, choose_calibration,
                                      decision_uncertainty, disagreement, fit_calibrators, quality_gate, risk_coverage)
from src.evaluation.signal_corruptions import KINDS, corrupt
from src.explainability.integrated_gradients import (attribute, deletion_curve, lead_importance, phase_shares,
                                                     temporal_saliency)


class _OneLead(nn.Module):
    """Logit = sum of lead 2 over samples 40-60: only that window and lead matter."""
    def forward(self, x):
        return torch.stack([x[:, 2, 40:60].sum(-1), x[:, 0].sum(-1) * 0], 1)


def test_integrated_gradients_finds_the_used_lead_and_window():
    x = torch.randn(3, 12, 100)
    a, delta = attribute(_OneLead(), x, target=0, steps=16)
    assert a.shape == (3, 12, 100) and np.abs(delta).max() < 1e-4
    assert np.allclose(a.sum((1, 2)), x[:, 2, 40:60].sum(-1).numpy(), atol=1e-4)  # completeness
    li = lead_importance(a)
    assert (li.argmax(1) == 2).all() and np.allclose(li.sum(1), 1)
    s = temporal_saliency(a, fs=100, smooth_s=0.01)
    assert (s[:, :30] == 0).all() and s.max() == 1
    ph = phase_shares(a, [np.array([50])] * 3, fs=100)
    assert np.allclose(ph.sum(1), 1) and (ph[:, 1] > 0.5).all()  # 40-60 is mostly the QRS window (44-56)


def test_deletion_removes_attributed_signal_first():
    x = torch.ones(4, 12, 100)
    a, _ = attribute(_OneLead(), x, target=0, steps=8)
    d = deletion_curve(_OneLead(), x, a, target=0, fractions=(0, 20 / 1200))
    assert d["attributed"][1] < d["random"][1] and d["attributed"][0] == d["random"][0]


def test_calibration_fixes_a_miscalibrated_model():
    rng = np.random.default_rng(0)
    true_p = rng.uniform(0, 1, (4000, 2))
    y = (rng.uniform(size=true_p.shape) < true_p).astype(int)
    p = true_p ** 3  # systematically under-confident
    method, tab = choose_calibration(y, p)
    assert method != "none" and tab.loc[method, "ece"] < tab.loc["none", "ece"] / 2
    pc = apply_calibrators(fit_calibrators(y, p, method), p)
    assert pc.shape == p.shape and np.abs(pc.mean(0) - y.mean(0)).max() < 0.02


def test_uncertainty_scores_and_selective_prediction():
    p = np.array([[0.5, 0.1], [0.95, 0.02], [0.3, 0.9]])
    u = decision_uncertainty(p, [0.5, 0.5])
    assert u[0] == 1 and u[1] < u[2] < u[0]
    assert np.allclose(disagreement([p, p]), 0) and disagreement([p, 1 - p])[0] > 0
    rc = risk_coverage(np.array([0, 0, 1.0]), np.array([0.1, 0.2, 0.9]))
    assert rc.risk.tolist() == [0, 0, 1 / 3] and rc.coverage.iloc[-1] == 1
    assert abstention_threshold(np.arange(101.0), 0.9) == 90


def test_ood_and_quality_gate():
    rng = np.random.default_rng(0)
    ood = MahalanobisOOD().fit(rng.normal(size=(500, 8)))
    th = ood.set_threshold(rng.normal(size=(200, 8)), 0.99)
    assert (ood.score(rng.normal(size=(50, 8)) + 6) > th).all()
    q = pd.DataFrame({"nan_frac": [0] * 5, "n_flat_leads": [0, 6, 0, 0, 0], "max_abs_mv": [2] * 5,
                      "baseline_wander_mv": [0] * 5, "powerline_ratio": [0] * 5})
    leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
    f = pd.DataFrame({"flags": ["", "", "too_few_beats", "", ""],
                      **{f"r_{l}_mv": [1.0, 1.0, 1.0, 0.1, 1.0] for l in leads}, **{f"s_{l}_mv": [-0.2] * 5 for l in leads}})
    f.loc[4, "r_I_mv"], f.loc[4, "s_I_mv"], f.loc[4, "r_aVR_mv"], f.loc[4, "s_aVR_mv"] = 0.1, -0.8, 0.9, -0.1
    rules = {"exclude_min_flat_leads": 6, "flag_max_abs_mv": 10, "flag_baseline_wander_mv": 0.3, "flag_powerline_ratio": 0.1}
    g = quality_gate(q, f, np.ones(5), 2.0, rules)
    assert g.accepted.tolist() == [True, False, False, False, False]
    assert g.reject_reasons.tolist() == ["", "signal_unusable", "no_measurable_beats", "implausible_amplitude",
                                         "possible_limb_reversal"]
    assert quality_gate(q, f, np.full(5, 3.0), 2.0, rules).reject_reasons[0] == "out_of_distribution"


def test_corruptions_change_the_signal_as_described():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1000, 12))
    for k in KINDS:
        y = corrupt(x, 500, k, rng)
        assert y.shape == x.shape and not np.allclose(y, x), k
    y = corrupt(x, 500, "limb_reversal", rng)
    assert np.allclose(y[:, 0], -x[:, 0]) and np.allclose(y[:, 1], x[:, 2]) and np.allclose(y[:, 6:], x[:, 6:])
    assert (corrupt(x, 500, "flat_chest_leads", rng)[:, 6:] == 0).all()


import pytest


@pytest.mark.parametrize("hybrid,bundle", [("hybrid", "uncertainty"), ("hybrid_v2", "uncertainty_v2"),
                                           ("hybrid_v3", "uncertainty_v3")])
def test_saved_model_reproduces_saved_test_predictions(hybrid, bundle):
    """CardioLensModel.assess on raw recordings = the notebook's final-model test predictions (needs local data);
    Milestone 6 model and iteration 2 model."""
    from src.utils.config import load_config
    cfg = load_config()
    art = cfg["paths"]["artifacts_dir"]
    f = art / "models" / hybrid / "preds_test.npz"
    if not (f.exists() and (art / "models" / bundle / "uncertainty.joblib").exists()
            and cfg["datasets"]["ptbxl"]["root"].exists()):
        pytest.skip("trained artefacts or PTB-XL not available")
    from src.data.dataset_loader import load_ptbxl_metadata
    from src.data.wfdb_loader import load_record
    from src.models.predict import CardioLensModel
    m = CardioLensModel(cfg, bundle)
    ptb = load_ptbxl_metadata(cfg["datasets"]["ptbxl"]["root"])
    z = np.load(f)
    pc = apply_calibrators(m.u["calibrators"], z["p"][:3])
    for j, eid in enumerate(z["ecg_id"][:3]):
        x, meta = load_record(cfg["datasets"]["ptbxl"]["root"] / ptb.loc[int(eid), "filename_hr"])
        o = m.assess(x, meta["fs"], meta["lead_names"], ptb.age[int(eid)], ptb.sex[int(eid)])
        if o["accepted"]:
            assert np.allclose(list(o["probabilities"].values()), pc[j], atol=1e-3)
