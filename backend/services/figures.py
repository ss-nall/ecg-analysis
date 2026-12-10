"""PNG figures for the results page and report: input preview, detected leads, reconstructed waveforms, saliency."""
from __future__ import annotations

from pathlib import Path

import cv2
from matplotlib.figure import Figure  # no pyplot: no global backend switch, safe in worker threads
import numpy as np

from src.pipeline import LEADS
from src.preprocessing.image_cleaning import load_image
from src.utils.plotting import plot_ecg


def _fit(img: np.ndarray, max_side: int = 1600) -> np.ndarray:
    s = max_side / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def preview(src: Path, out: Path) -> tuple[int, int]:
    img = load_image(src)
    cv2.imwrite(str(out), _fit(img))
    return img.shape[1], img.shape[0]


def lead_overlay(img: np.ndarray, boxes: list[dict], out: Path) -> None:
    im = img.copy()
    for b in boxes:
        cv2.rectangle(im, (b["x0"], b["y0"]), (b["x1"], b["y1"]), (40, 120, 220), 3)
        cv2.putText(im, b["lead"], (b["x0"] + 8, b["y0"] + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (40, 120, 220), 3)
    cv2.imwrite(str(out), _fit(im))


def waveforms(sig: np.ndarray, fs: float, out: Path, title: str) -> None:
    fig = Figure(figsize=(12, 11)); ax = fig.subplots(12, 1, sharex=True)
    plot_ecg(sig, fs, LEADS, axes=ax)
    for a, i in zip(ax, range(12)):
        if np.isnan(sig[:, i]).all():
            a.text(0.5, 0.5, "not reconstructed", transform=a.transAxes, ha="center", va="center", color="grey", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=90)


def saliency(sig: np.ndarray, fs: float, sal: np.ndarray, lead_imp: dict, label: str, out: Path) -> None:
    """The three leads the model relied on most, with the attribution over time shaded behind the trace."""
    top = sorted(lead_imp, key=lead_imp.get, reverse=True)[:3]
    t = np.arange(len(sig)) / fs
    fig = Figure(figsize=(12, 4.6)); ax = fig.subplots(3, 1, sharex=True)
    for a, lead in zip(ax, top):
        i = LEADS.index(lead)
        lo, hi = np.nanmin(sig[:, i]), np.nanmax(sig[:, i])
        a.imshow(sal[None], aspect="auto", cmap="Oranges", extent=(0, t[-1], lo, hi), alpha=0.7, vmin=0, vmax=1)
        a.plot(t, sig[:, i], color="#191919", lw=0.8)
        a.set_ylabel(f"{lead}\n{lead_imp[lead]:.0%}", rotation=0, ha="right", va="center", fontsize=8)
    ax[-1].set_xlabel("Time (s)")
    fig.suptitle(f"Where the model looked for '{label}' (darker = more influence). Not proof of a finding.", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=90)
