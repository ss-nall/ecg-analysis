"""Integrated Gradients (Captum) for the deep ECG models: which leads and which moments drive each output.

``attribute`` gives one attribution per input sample ``[n, 12, samples]`` for one class logit. The baseline is the
all-zero *normalised* input, i.e. each lead at its training-set mean: a flat line with no waveform, so attributions
say what the waveform adds over "no ECG". Attributions sum to ``logit(x) - logit(baseline)`` (completeness; the
remaining gap is reported as ``delta``).

Views: ``temporal_saliency`` (|attribution| over all leads, smoothed), ``lead_importance`` (share of |attribution| per
lead) and ``phase_shares`` (share falling in the P/PR, QRS and ST-T windows around each R peak).
``deletion_curve`` is the faithfulness check: flattening the most-attributed samples should lower the output faster
than flattening random samples.

Limits: an attribution shows what the *model* used, not what is clinically abnormal, and never proves a diagnosis.
It explains the CNN only; the measured-feature part of the final blend is explained by its measurements.
"""
from __future__ import annotations

import numpy as np
import torch

PHASES_S = {"P/PR": (-0.25, -0.06), "QRS": (-0.06, 0.06), "ST-T": (0.06, 0.45)}  # around each R peak


def attribute(model: torch.nn.Module, x: torch.Tensor, target: int, steps: int = 32, batch: int = 16):
    """``(attributions [n, 12, samples] numpy, delta [n])`` for class ``target``."""
    from captum.attr import IntegratedGradients
    model.eval()
    ig = IntegratedGradients(model)
    out, deltas = [], []
    for i in range(0, len(x), batch):
        a, d = ig.attribute(x[i:i + batch], baselines=torch.zeros_like(x[i:i + batch]), target=target, n_steps=steps,
                            internal_batch_size=batch * steps, return_convergence_delta=True)
        out.append(a.detach().numpy()); deltas.append(d.detach().numpy())
    return np.concatenate(out), np.concatenate(deltas)


def temporal_saliency(attr: np.ndarray, fs: float, smooth_s: float = 0.04) -> np.ndarray:
    """|attribution| summed over leads, moving-average smoothed: ``[n, samples]``, each row scaled to max 1."""
    s = np.abs(attr).sum(-2)
    k = max(1, int(smooth_s * fs))
    s = np.apply_along_axis(lambda r: np.convolve(r, np.ones(k) / k, "same"), -1, s)
    return s / np.maximum(s.max(-1, keepdims=True), 1e-12)


def lead_importance(attr: np.ndarray) -> np.ndarray:
    """Share of total |attribution| per lead: ``[n, 12]``, rows sum to 1."""
    s = np.abs(attr).sum(-1)
    return s / np.maximum(s.sum(-1, keepdims=True), 1e-12)


def phase_shares(attr: np.ndarray, r_peaks: list[np.ndarray], fs: float) -> np.ndarray:
    """Share of |attribution| in each ``PHASES_S`` window (around every R peak) for each record: ``[n, 3]``.
    Samples outside every window are ignored. NaN for a record without R peaks."""
    out = np.full((len(attr), len(PHASES_S)), np.nan)
    for i, (a, r) in enumerate(zip(np.abs(attr).sum(-2), r_peaks)):
        if len(r) == 0:
            continue
        tot = []
        for lo, hi in PHASES_S.values():
            m = np.zeros(len(a), bool)
            for p in r:
                m[max(0, p + int(lo * fs)):max(0, p + int(hi * fs))] = True
            tot.append(a[m].sum())
        out[i] = np.array(tot) / max(sum(tot), 1e-12)
    return out


@torch.no_grad()
def deletion_curve(model: torch.nn.Module, x: torch.Tensor, attr: np.ndarray, target: int,
                   fractions=(0, 0.02, 0.05, 0.1, 0.2), seed: int = 0) -> dict:
    """Mean probability of ``target`` after setting the top-``fraction`` samples (per record, across all leads and
    time, ranked by attribution towards the class) to the baseline, versus the same number of random samples."""
    model.eval()
    rng = np.random.default_rng(seed)
    flat = attr.reshape(len(attr), -1)
    order = np.argsort(-flat, axis=1)
    rand = np.argsort(rng.random(flat.shape), axis=1)
    res = {"fraction": list(fractions), "attributed": [], "random": []}
    for f in fractions:
        k = int(f * flat.shape[1])
        for name, idx in (("attributed", order), ("random", rand)):
            xx = x.clone().reshape(len(x), -1)
            if k:
                xx[torch.arange(len(x))[:, None], torch.from_numpy(idx[:, :k])] = 0.0
            res[name].append(float(torch.sigmoid(model(xx.reshape(x.shape))[:, target]).mean()))
    return res
