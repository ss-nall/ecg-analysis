"""Training, early stopping, checkpoints, MLflow tracking and Optuna tuning for the multi-label ECG models.

Five independent sigmoid outputs (NORM, MI, STTC, CD, HYP). Model selection, early stopping, learning-rate
scheduling and hyperparameter tuning use the validation split only; the test split is never touched here.
Class imbalance: optional ``pos_weight`` (negatives / positives per class, from the training split) or focal loss,
chosen by the tuner. No resampling or synthetic waveforms (SMOTE on raw ECG would create non-physiological signals).
"""
from __future__ import annotations

import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from tqdm import tqdm

from src.models.cnn import ECGCNN
from src.models.image_cnn import ECGImageCNN
from src.models.resnet import ECGResNet
from src.models.transformer import ECGTransformer

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

DEFAULTS = {
    "cnn": {"width": 64, "dropout": 0.2},
    "resnet": {"width": 64, "dropout": 0.2},
    "transformer": {"dim": 64, "depth": 3, "dropout": 0.1},
    "image_cnn": {"width": 32, "dropout": 0.3},  # Experiment C: 2D CNN on the ECG page image
}
TRAIN_DEFAULTS = {"lr": 1e-3, "weight_decay": 1e-4, "loss": "bce", "aux_weight": 0.0, "crop_s": 0.0, "noise": 0.0,
                  "printed_p": 0.0}  # share of each batch swapped for its printed-page version (x_train_printed)
N_MAIN = 5  # the five superclass outputs; auxiliary outputs (if any) follow them


def build_model(arch: str, params: dict) -> nn.Module:
    """Model from its architecture name and the arch-specific keys of ``params`` (extra keys ignored).
    ``params["n_aux"]`` extra outputs (auxiliary diagnostic subclasses) follow the five superclass outputs."""
    p = {**DEFAULTS[arch], **{k: v for k, v in params.items() if k in DEFAULTS[arch]}}
    n_out = N_MAIN + int(params.get("n_aux", 0))
    if arch == "cnn":
        return ECGCNN(n_classes=n_out, **p)
    if arch == "resnet":
        return ECGResNet(p, n_classes=n_out)
    if arch == "image_cnn":
        return ECGImageCNN(n_classes=n_out, **p)
    return ECGTransformer(n_classes=n_out, **p)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)  # also seeds CUDA
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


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
    """Superclass logits ``[n, 5]`` (auxiliary outputs, if the model has them, are dropped)."""
    model.eval()
    dev = next(model.parameters()).device  # inputs stay on the CPU; each batch goes to the model's device
    return torch.cat([model(x[i:i + batch].to(dev))[:, :N_MAIN].cpu() for i in range(0, len(x), batch)]).numpy()


def _augment(xb: torch.Tensor, crop: int, noise: float) -> torch.Tensor:
    """Random crop of ``crop`` samples (0 = full length) and Gaussian noise (normalised units). No amplitude
    scaling: voltage is diagnostic (hypertrophy criteria)."""
    if crop and crop < xb.shape[-1]:
        start = torch.randint(0, xb.shape[-1] - crop + 1, (len(xb),))
        xb = torch.stack([x[:, s:s + crop] for x, s in zip(xb, start.tolist())])
    if noise:
        xb = xb + noise * torch.randn_like(xb)
    return xb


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
    aux = hp["aux_weight"] > 0
    if aux:
        hp["n_aux"] = data["y_train_aux"].shape[1]
    model = build_model(arch, hp).to(DEVICE)
    loss_fn = make_loss(hp["loss"], data["y_train"]).to(DEVICE)
    crop = int(hp["crop_s"] * data.get("fs", 100))
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)
    xt, yt = data["x_train"], torch.from_numpy(data["y_train"].astype(np.float32))
    yaux = torch.from_numpy(data["y_train_aux"].astype(np.float32)) if aux else None
    bs, n = data.get("batch_size", 64), len(xt)
    history, best, start = [], {"score": -np.inf, "epoch": -1, "state": None}, 0
    last = checkpoint.with_name("last.pt") if checkpoint else None
    if last:
        last.parent.mkdir(parents=True, exist_ok=True)
    if last and last.exists():  # resume an interrupted run (state saved after every epoch)
        r = torch.load(last, weights_only=False)
        model.load_state_dict(r["model"]); opt.load_state_dict(r["opt"]); sched.load_state_dict(r["sched"])
        torch.set_rng_state(r["rng"]); history, best, start = r["history"], r["best"], r["epoch"]
    run = mlflow.start_run(run_name=f"{arch}{'-trial' if trial else ''}", nested=mlflow.active_run() is not None) \
        if log_mlflow else None
    try:
        if run:
            mlflow.log_params({"arch": arch, **hp, "n_train": n, "seed": seed, "device": DEVICE.type,
                               "n_params": sum(p.numel() for p in model.parameters())})
        for epoch in range(start, max_epochs):
            if epoch + 1 - best["epoch"] > patience and best["epoch"] > 0:
                break  # a resumed run that had already stopped early
            t0 = time.time(); model.train()
            perm = torch.randperm(n)
            total = 0.0
            bar = tqdm(range(0, n, bs), desc=f"epoch {epoch + 1}/{max_epochs}", unit="batch", mininterval=10,
                       disable=not data.get("progress"), file=sys.stdout)  # opt-in: long single runs only
            for i in bar:
                idx = perm[i:i + bs]
                opt.zero_grad()
                xb = xt[idx]
                if hp["printed_p"]:
                    swap = torch.rand(len(idx)) < hp["printed_p"]
                    xb = torch.where(swap[:, None, None], data["x_train_printed"][idx], xb)
                out = model(_augment(xb.to(DEVICE), crop, hp["noise"]))
                loss = loss_fn(out[:, :N_MAIN], yt[idx].to(DEVICE))
                if aux:  # auxiliary subclass targets: finer supervision (e.g. LVH vs atrial overload inside HYP)
                    loss = loss + hp["aux_weight"] * nn.functional.binary_cross_entropy_with_logits(
                        out[:, N_MAIN:], yaux[idx].to(DEVICE))
                loss.backward()
                opt.step()
                total += loss.item() * len(idx)
            logits = predict_logits(model, data["x_val"], batch=data.get("eval_batch", 256))
            val_loss = float(loss_fn(torch.from_numpy(logits).to(DEVICE),
                                     torch.from_numpy(data["y_val"].astype(np.float32)).to(DEVICE)))
            score = macro_auc(data["y_val"], logits)
            if "x_val_printed" in data:  # select on full recordings and printed pages equally
                score_printed = macro_auc(data["y_val"], predict_logits(model, data["x_val_printed"], batch=data.get("eval_batch", 256)))
                score = (score + score_printed) / 2
            rec = {"epoch": epoch + 1, "train_loss": total / n, "val_loss": val_loss, "val_macro_auc": score,
                   **({"val_macro_auc_printed": score_printed} if "x_val_printed" in data else {}),
                   "lr": opt.param_groups[0]["lr"], "seconds": time.time() - t0}
            history.append(rec)
            if data.get("progress"):
                print(f"epoch {epoch + 1}: val macro AUC {score:.4f} (best {max(score, best['score']):.4f}), "
                      f"{rec['seconds'] / 60:.1f} min", flush=True)
            if run:
                mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch + 1)
            sched.step(score)
            if score > best["score"]:
                best = {"score": score, "epoch": epoch + 1,
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}  # CPU: loads anywhere
            if last:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                            "rng": torch.get_rng_state(), "history": history, "best": best, "epoch": epoch + 1}, last)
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
            last.unlink(missing_ok=True)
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
