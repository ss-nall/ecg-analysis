"""Inference with a saved checkpoint: cleaned signals in mV -> five independent probabilities."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.models.train import N_MAIN, build_model, predict_logits, to_input


def load_model(checkpoint: Path) -> tuple[torch.nn.Module, dict]:
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = build_model(ck["arch"], ck["params"])
    model.load_state_dict(ck["state_dict"])
    return model.eval(), ck


class MeanEnsemble(torch.nn.Module):
    """Several trained networks as one model: probabilities averaged over members, returned as logits (so prediction,
    Integrated Gradients and every other caller treat it like a single network)."""

    def __init__(self, members: list[torch.nn.Module]):
        super().__init__()
        self.members = torch.nn.ModuleList(members)

    def forward(self, x):
        p = torch.stack([torch.sigmoid(m(x)[:, :N_MAIN]) for m in self.members]).mean(0)
        return torch.logit(p.clamp(1e-7, 1 - 1e-7))


def load_members(checkpoints: list[Path]) -> torch.nn.Module:
    """One checkpoint -> that network; several -> their ``MeanEnsemble``."""
    models = [load_model(c)[0] for c in checkpoints]
    return models[0] if len(models) == 1 else MeanEnsemble(models).eval()


def predict_proba(model: torch.nn.Module, signals: np.ndarray, stats: dict) -> np.ndarray:
    """``signals``: ``[n, samples, 12]`` mV, already through ``clean_ecg`` at ``model.input_fs``. Returns ``[n, 5]``."""
    from scipy.special import expit  # no overflow warning for extreme logits
    return expit(predict_logits(model, to_input(signals, stats)))


class CardioLensModel:
    """The final model with its uncertainty layer, loaded from the saved artefacts: what the notebook evaluated and
    what the backend serves.

    ``assess(raw, fs, lead_names, age, sex)`` takes one raw recording (``[samples, leads]`` mV, any sampling rate)
    and returns calibrated probabilities, per-class decisions, the input-quality gate result with reasons, the
    uncertainty score, the abstain decision, the OOD distance and the section 10 measurements. A rejected input
    still gets its reasons and measurements, but ``probabilities`` is None: no prediction is given for it.
    """

    def __init__(self, cfg: dict, bundle: str | None = None):
        """``bundle``: folder under ``artifacts/models`` holding ``uncertainty.joblib`` (default: ``model.deployed`` in
        the config). It names every checkpoint, the feature trees and the OOD network the evaluated model used."""
        import json

        from src.models.hybrid import load_joblib
        from src.preprocessing.normalization import load_stats
        art = cfg["paths"]["artifacts_dir"]
        self.cfg = cfg
        self.stats = load_stats(art / "preprocessing" / "lead_stats.json")
        self.u = load_joblib(art / "models" / (bundle or cfg["model"]["deployed"]) / "uncertainty.joblib")
        self.archs = [a for a in self.u["members"] if a != "features"]
        ck = self.u.get("checkpoints", {a: [f"{a}/best.pt"] for a in self.archs})  # Milestone 6 bundles: one per arch
        self.models = {a: load_members([art / "models" / c for c in ck[a]]) for a in self.archs}
        self.ood_net = load_model(art / "models" / self.u.get("ood_model", "cnn/best.pt"))[0]
        self.hyb_dir = art / "models" / self.u.get("hybrid_dir", "hybrid")
        self.weights = json.loads((self.hyb_dir / "summary.json").read_text())["blend_weight_deep"]

    def assess(self, raw: np.ndarray, fs: float, lead_names: list[str], age: float | None = None,
               sex: int | None = None) -> dict:
        import pandas as pd
        from src.clinical.uncertainty import apply_calibrators, quality_gate, uncertainty_scores
        from src.data.label_mapping import SUPERCLASSES
        from src.features.ecg_measurements import extract_features
        from src.models.hybrid import candidate_proba, embeddings, tabular
        from src.preprocessing.quality_assessment import signal_quality_metrics
        from src.preprocessing.signal_cleaning import clean_ecg, standardise_leads
        pre, u = self.cfg["preprocessing"], self.u
        std, _ = standardise_leads(np.asarray(raw, np.float32), lead_names)
        leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        quality = signal_quality_metrics(std, fs)
        s500, _ = clean_ecg(std, fs, leads, 500, pre["duration_s"], tuple(pre["bandpass_hz"]))
        s100, _ = clean_ecg(std, fs, leads, self.cfg["model"]["input_fs"], pre["duration_s"], tuple(pre["bandpass_hz"]))
        feats = extract_features(s500, 500)
        fdf = pd.DataFrame([{**feats, "ecg_id": 0}])
        X = tabular(fdf, pd.DataFrame({"age": [np.nan if age is None else age],
                                       "sex": [np.nan if sex is None else sex]}, index=[0]))
        dist = u["ood"].score(embeddings(self.ood_net, to_input(s100[None], self.stats)))
        gate = quality_gate(pd.DataFrame([quality]), fdf, dist, u["ood_threshold"], self.cfg["quality"],
                            u["min_qrs_amplitude_mv"]).iloc[0]
        p_arch = {a: predict_proba(m, s100[None], self.stats) for a, m in self.models.items()}
        p = candidate_proba(u["model"], p_arch, X, None, self.hyb_dir, self.weights)
        pc = apply_calibrators(u["calibrators"], p)
        members = [p_arch[a] for a in self.archs] + [candidate_proba("features", p_arch, X, None, self.hyb_dir, {})]
        unc = float(uncertainty_scores(pc, u["thresholds"], members, u["uncertainty_ref"])[u["uncertainty_score"]][0])
        accepted = bool(gate.accepted)
        return {"accepted": accepted, "reject_reasons": [r for r in gate.reject_reasons.split(";") if r],
                "probabilities": dict(zip(SUPERCLASSES, pc[0].round(4).tolist())) if accepted else None,
                "positive": dict(zip(SUPERCLASSES, (pc[0] >= u["thresholds"]).tolist())) if accepted else None,
                "thresholds": dict(zip(SUPERCLASSES, np.round(u["thresholds"], 4).tolist())),
                "uncertainty": unc, "abstain": accepted and unc > u["abstain_above"],
                "ood_distance": float(dist[0]), "measurements": feats, "signal_quality": quality}

    def explain(self, raw: np.ndarray, fs: float, lead_names: list[str], classes: list[str], steps: int = 32) -> dict:
        """Integrated Gradients of the deep component (first network in the bundle; the feature trees are not
        attributed) for each class in ``classes``: per-sample saliency over time and per-lead importance, plus the
        cleaned model-input signal they refer to. What the model relied on, not proof of a finding."""
        from src.data.label_mapping import SUPERCLASSES
        from src.explainability.integrated_gradients import attribute, lead_importance, temporal_saliency
        from src.preprocessing.signal_cleaning import clean_ecg, standardise_leads
        pre, fs_in = self.cfg["preprocessing"], self.cfg["model"]["input_fs"]
        std, _ = standardise_leads(np.asarray(raw, np.float32), lead_names)
        leads = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
        s100, _ = clean_ecg(std, fs, leads, fs_in, pre["duration_s"], tuple(pre["bandpass_hz"]))
        x, net = to_input(s100[None], self.stats), self.models[self.archs[0]]
        out = {"signal": s100, "fs": fs_in, "network": self.archs[0], "classes": {}}
        for c in classes:
            a, _ = attribute(net, x, SUPERCLASSES.index(c), steps=steps)
            out["classes"][c] = {"saliency": temporal_saliency(a, fs_in)[0], "lead_importance": dict(zip(leads, np.round(lead_importance(a)[0].astype(float), 4).tolist()))}
        return out
