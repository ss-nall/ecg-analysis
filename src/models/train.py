"""Training, early stopping, checkpoints, MLflow tracking and Optuna tuning for the multi-label ECG models.

Five independent sigmoid outputs (NORM, MI, STTC, CD, HYP). Model selection, early stopping, learning-rate
scheduling and hyperparameter tuning use the validation split only; the test split is never touched here.
Class imbalance: optional ``pos_weight`` (negatives / positives per class, from the training split) or focal loss,
chosen by the tuner. No resampling or synthetic waveforms (SMOTE on raw ECG would create non-physiological signals).
"""
from __future__ import annotations

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src.models.cnn import ECGCNN
from src.models.resnet import ECGResNet
from src.models.transformer import ECGTransformer

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

DEFAULTS = {
    "cnn": {"width": 64, "dropout": 0.2},
    "resnet": {"width": 64, "dropout": 0.2},
    "transformer": {"dim": 64, "depth": 3, "dropout": 0.1},
}
TRAIN_DEFAULTS = {"lr": 1e-3, "weight_decay": 1e-4, "loss": "bce"}


def build_model(arch: str, params: dict) -> nn.Module:
    """Model from its architecture name and the arch-specific keys of ``params`` (extra keys ignored)."""
    p = {**DEFAULTS[arch], **{k: v for k, v in params.items() if k in DEFAULTS[arch]}}
    if arch == "cnn":
        return ECGCNN(**p)
    if arch == "resnet":
        return ECGResNet(p)
    return ECGTransformer(**p)


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


class FocalLoss(nn.Module):
    """Binary focal loss per output (Lin et al. 2017): down-weights easy examples."""

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, y):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        return ((1 - torch.exp(-bce)) ** self.gamma * bce).mean()


def make_loss(kind: str, y_train: np.ndarray) -> nn.Module:
    if kind == "focal":
        return FocalLoss()
    if kind == "bce_weighted":
        pos = y_train.mean(0)
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos, dtype=torch.float32))
    return nn.BCEWithLogitsLoss()


def to_input(signals: np.ndarray, stats: dict) -> torch.Tensor:
    """``[n, samples, 12]`` mV -> normalised ``[n, 12, samples]`` tensor (training-split lead statistics)."""
    x = (np.asarray(signals, np.float32) - np.asarray(stats["mean"], np.float32)) / np.asarray(stats["std"], np.float32)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 2, 1)))


@torch.no_grad()
def predict_logits(model: nn.Module, x: torch.Tensor, batch: int = 256) -> np.ndarray:
    model.eval()
    return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)]).numpy()


def macro_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p, average="macro"))


def train_model(arch: str, params: dict, data: dict, max_epochs: int, patience: int, seed: int,
                checkpoint: Path | None = None, log_mlflow: bool = True, trial=None) -> dict:
    """Train one model; early stopping on validation macro ROC-AUC, LR halved when it plateaus for 2 epochs.

    ``data``: ``x_train``/``x_val`` normalised tensors, ``y_train``/``y_val`` arrays. Returns ``history`` (per-epoch
    losses and AUC), the best epoch and score, and the best model (also saved to ``checkpoint`` with everything
    needed to rebuild it). With an Optuna ``trial``, reports each epoch so unpromising trials are pruned.
    """
    import mlflow
    set_seed(seed)
    hp = {**TRAIN_DEFAULTS, **params}
    model = build_model(arch, hp)
    loss_fn = make_loss(hp["loss"], data["y_train"])
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    xt, yt = data["x_train"], torch.from_numpy(data["y_train"].astype(np.float32))
    bs, n = data.get("batch_size", 64), len(xt)
    history, best = [], {"score": -np.inf, "epoch": -1, "state": None}
    run = mlflow.start_run(run_name=f"{arch}{'-trial' if trial else ''}", nested=mlflow.active_run() is not None) \
        if log_mlflow else None
    try:
        if run:
            mlflow.log_params({"arch": arch, **hp, "n_train": n, "seed": seed,
                               "n_params": sum(p.numel() for p in model.parameters())})
        for epoch in range(max_epochs):
            t0 = time.time(); model.train()
            perm = torch.randperm(n)
            total = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = loss_fn(model(xt[idx]), yt[idx])
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            logits = predict_logits(model, data["x_val"])
            val_loss = float(loss_fn(torch.from_numpy(logits), torch.from_numpy(data["y_val"].astype(np.float32))))
            score = macro_auc(data["y_val"], logits)
            rec = {"epoch": epoch + 1, "train_loss": total / n, "val_loss": val_loss, "val_macro_auc": score,
                   "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}
            history.append(rec)
            if run:
                mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch + 1)
            sched.step(score)
            if score > best["score"]:
                best = {"score": score, "epoch": epoch + 1,
                        "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
            if trial is not None:
                import optuna
                trial.report(score, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            if epoch + 1 - best["epoch"] >= patience:
                break
        model.load_state_dict(best["state"])
        if checkpoint:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"arch": arch, "params": hp, "state_dict": best["state"], "best_epoch": best["epoch"],
                        "val_macro_auc": best["score"], "history": history}, checkpoint)
        if run:
            mlflow.log_metrics({"best_val_macro_auc": best["score"], "best_epoch": best["epoch"]})
            if checkpoint:
                mlflow.log_param("checkpoint", str(checkpoint))
    finally:
        if run:
            mlflow.end_run()
    return {"model": model, "history": history, "best_epoch": best["epoch"], "best_score": best["score"]}


SEARCH_SPACE = {  # shared, then arch-specific
    "lr": ("log", 2e-4, 3e-3), "weight_decay": ("log", 1e-5, 1e-2), "dropout": ("float", 0.0, 0.4),
    "loss": ("cat", ["bce", "bce_weighted", "focal"]),
    "cnn": {"width": ("cat", [32, 64, 96])}, "resnet": {"width": ("cat", [32, 48, 64])},
    "transformer": {"dim": ("cat", [48, 64, 96]), "depth": ("int", 2, 4)},
}


def _suggest(trial, name, spec):
    kind, *a = spec
    return {"log": lambda: trial.suggest_float(name, *a, log=True), "float": lambda: trial.suggest_float(name, *a),
            "int": lambda: trial.suggest_int(name, *a), "cat": lambda: trial.suggest_categorical(name, a[0])}[kind]()


def tune(arch: str, data: dict, n_trials: int, epochs: int, train_fraction: float, seed: int, storage: str):
    """Optuna TPE search (median pruning) on a random ``train_fraction`` of the training split, scored on the full
    validation split. Resumable: the study is stored in ``storage`` under ``tune-<arch>``."""
    import optuna
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(len(data["x_train"]), int(train_fraction * len(data["x_train"])), replace=False))
    d = {**data, "x_train": data["x_train"][sub], "y_train": data["y_train"][sub]}

    def objective(trial):
        params = {k: _suggest(trial, k, v) for k, v in SEARCH_SPACE.items() if isinstance(v, tuple)}
        params.update({k: _suggest(trial, k, v) for k, v in SEARCH_SPACE[arch].items()})
        return train_model(arch, params, d, epochs, patience=epochs, seed=seed, trial=trial)["best_score"]

    study = optuna.create_study(study_name=f"tune-{arch}", storage=storage, direction="maximize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=1))
    remaining = n_trials - len([t for t in study.trials if t.state.is_finished()])
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)
    return study
