"""Milestone 5 tests: model shapes, loss, training loop, thresholds and metrics (no dataset needed)."""
import numpy as np
import pytest
import torch

from src.evaluation.metrics import (calibration_bins, error_analysis, evaluate_multilabel_model,
                                    expected_calibration_error, optimise_thresholds)
from src.models.train import FocalLoss, build_model, make_loss, train_model


@pytest.mark.parametrize("arch", ["cnn", "resnet", "transformer"])
def test_models_output_five_logits(arch):
    m = build_model(arch, {})
    assert m(torch.randn(3, 12, 1000)).shape == (3, 5)


def test_losses():
    y = np.array([[1, 0, 0, 0, 0], [0, 1, 1, 0, 0], [0, 0, 0, 0, 0], [1, 0, 0, 1, 1]], np.float32)
    w = make_loss("bce_weighted", y)
    assert torch.allclose(w.pos_weight, torch.tensor([1.0, 3.0, 3.0, 3.0, 3.0]))
    logits = torch.tensor([[5.0, -5, -5, -5, -5]])
    target = torch.tensor([[1.0, 0, 0, 0, 0]])
    assert FocalLoss()(logits, target) < torch.nn.BCEWithLogitsLoss()(logits, target)  # easy examples down-weighted


def test_training_learns_a_separable_signal(tmp_path):
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, (256, 5)).astype(np.float32)
    x = torch.randn(256, 12, 1000) * 0.1
    for k in range(5):  # class k = a 1-unit offset on lead k
        x[:, k, :] += torch.from_numpy(y[:, k])[:, None]
    data = {"x_train": x[:192], "y_train": y[:192], "x_val": x[192:], "y_val": y[192:], "batch_size": 32}
    res = train_model("cnn", {"lr": 3e-3}, data, max_epochs=4, patience=4, seed=0,
                      checkpoint=tmp_path / "m.pt", log_mlflow=False)
    assert res["best_score"] > 0.95 and (tmp_path / "m.pt").exists() and len(res["history"]) >= 1

    # iteration 2 recipe: auxiliary subclass outputs + random 2.5 s crops + noise; predictions stay 5 superclasses
    data["y_train_aux"], data["fs"] = np.c_[y[:192, :2], 1 - y[:192, :1]], 100
    res = train_model("cnn", {"lr": 3e-3, "aux_weight": 0.5, "crop_s": 2.5, "noise": 0.05}, data, max_epochs=4,
                      patience=4, seed=0, checkpoint=tmp_path / "m2.pt", log_mlflow=False)
    from src.models.predict import load_model
    from src.models.train import predict_logits
    m, ck = load_model(tmp_path / "m2.pt")
    assert ck["params"]["n_aux"] == 3 and predict_logits(m, x[192:]).shape == (64, 5) and res["best_score"] > 0.9


def test_metrics_and_thresholds():
    y = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [0, 0], [1, 1]])
    p = np.array([[0.9, 0.1], [0.6, 0.2], [0.3, 0.8], [0.1, 0.4], [0.2, 0.1], [0.7, 0.7]])
    t, o = evaluate_multilabel_model(y, p, 0.5, ["A", "B"])
    assert (t.loc["A", ["tp", "fp", "fn", "tn"]].tolist() == [3, 0, 0, 3]) and t.loc["A", "roc_auc"] == 1.0
    assert t.loc["B", "sensitivity"] == pytest.approx(2 / 3) and t.loc["B", "specificity"] == 1.0
    assert o["macro_f1"] == pytest.approx((1 + 0.8) / 2)
    th = optimise_thresholds(y, p)
    assert _f1_at(y[:, 1], p[:, 1], th[1]) == 1.0  # B separable at 0.4
    assert expected_calibration_error(np.array([0, 1]), np.array([0.0, 1.0])) == 0
    assert calibration_bins(y[:, 0], p[:, 0]).n.sum() == 6


def _f1_at(y, p, t):
    pred = p >= t
    tp = (pred & (y == 1)).sum()
    return 2 * tp / (pred.sum() + y.sum())


def test_error_analysis_groups():
    import pandas as pd
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, (100, 5)); p = rng.random((100, 5))
    meta = pd.DataFrame({"sex": ["m"] * 60 + ["f"] * 35 + ["x"] * 5})
    r = error_analysis(meta, y, p, 0.5, "sex")
    assert set(r.sex) == {"m", "f"} and len(r) == 10  # group "x" (n=5) dropped
    assert r.sensitivity.notna().all() and error_analysis(meta, y, p, 0.5, "sex", min_pos=1000).sensitivity.isna().all()


def test_interrupted_training_resumes_to_the_same_result(tmp_path):
    rng = np.random.default_rng(0)
    x = torch.from_numpy(rng.normal(size=(48, 12, 1000)).astype(np.float32))
    y = (rng.random((48, 5)) > 0.5).astype(np.float32)
    d = {"x_train": x, "y_train": y, "x_val": x[:24], "y_val": y[:24], "batch_size": 16}
    full = train_model("cnn", {}, d, max_epochs=3, patience=10, seed=1, checkpoint=tmp_path / "a" / "best.pt", log_mlflow=False)

    class Stop:  # stands in for the process being killed after epoch 2
        def report(self, score, epoch):
            if epoch == 1:
                raise KeyboardInterrupt

        def should_prune(self):
            return False
    ck = tmp_path / "b" / "best.pt"
    with pytest.raises(KeyboardInterrupt):
        train_model("cnn", {}, d, max_epochs=3, patience=10, seed=1, checkpoint=ck, log_mlflow=False, trial=Stop())
    assert (tmp_path / "b" / "last.pt").exists()
    resumed = train_model("cnn", {}, d, max_epochs=3, patience=10, seed=1, checkpoint=ck, log_mlflow=False)
    assert [h["val_macro_auc"] for h in resumed["history"]] == pytest.approx([h["val_macro_auc"] for h in full["history"]])
    assert not (tmp_path / "b" / "last.pt").exists()


def test_training_with_printed_page_copies():
    from src.digitization.lead_detection import printed_copies
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(32, 1000, 12)).astype(np.float32)
    pc = printed_copies(raw, 100, (0.5, 40.0))
    assert pc.shape == raw.shape and not np.isnan(pc).any()
    # outside its 2.5 s column a lead carries no ECG signal any more (filled, then filtered)
    assert np.abs(pc[:, 750:, 0]).mean() < 0.2 * np.abs(pc[:, :250, 0]).mean()
    x, xp = torch.from_numpy(raw.transpose(0, 2, 1).copy()), torch.from_numpy(pc.transpose(0, 2, 1).copy())
    y = (rng.random((32, 5)) > 0.5).astype(np.float32)
    d = {"x_train": x, "y_train": y, "x_val": x[:16], "y_val": y[:16], "batch_size": 8,
         "x_train_printed": xp, "x_val_printed": xp[:16]}
    res = train_model("cnn", {"printed_p": 0.5}, d, max_epochs=2, patience=5, seed=1, log_mlflow=False)
    assert "val_macro_auc_printed" in res["history"][0]
