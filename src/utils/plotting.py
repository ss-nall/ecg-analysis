"""Reusable EDA plots."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

# Fixed categorical order (validated palette); colour follows the entity in every chart.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DATASET_COLORS = {"ptbxl": PALETTE[0], "chapman_shaoxing": PALETTE[1], "ecg_image_db": PALETTE[2]}
CLASS_COLORS = dict(zip(["NORM", "MI", "STTC", "CD", "HYP"], PALETTE))
SEQ_CMAP = "Blues"


def apply_style():
    """Recessive grid/axes, thin marks, readable fonts."""
    plt.rcParams.update({
        "figure.dpi": 100, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#999999", "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.6,
        "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.prop_cycle": plt.cycler(color=PALETTE), "text.color": "#191919", "axes.labelcolor": "#191919",
        "legend.frameon": False, "legend.fontsize": 8,
    })


def plot_ecg(x: np.ndarray, fs: float, leads: list[str], title: str = "", seconds: float | None = None,
             axes=None):
    """12-lead (or n-lead) stacked plot with time in seconds and amplitude in mV."""
    n = x.shape[0] if seconds is None else min(len(x), int(seconds * fs))
    t = np.arange(n) / fs
    if axes is None:
        _, axes = plt.subplots(len(leads), 1, figsize=(12, 1.1 * len(leads)), sharex=True)
    for ax, i in zip(np.atleast_1d(axes), range(len(leads))):
        ax.plot(t, x[:n, i], lw=0.7, color="#1f4e79")
        ax.set_ylabel(leads[i], rotation=0, ha="right", va="center", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[-1].set_xlabel("Time (s)")
    if title:
        np.atleast_1d(axes)[0].set_title(f"{title}  (amplitude in mV)", fontsize=10)
    return axes
