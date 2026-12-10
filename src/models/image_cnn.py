"""Direct ECG-image classifier (Experiment C): a 2D CNN on the whole page, no signal reconstruction.

``image_input(img_bgr)`` -> uint8 ``[1, H, W]`` page (grey, inverted so ink is bright, letterboxed to ``SIZE``);
the model converts to float itself, so a large image set can stay uint8 in memory.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn

SIZE = (288, 384)  # H, W: ~1.5 px per mm on a 250 mm page; detail is limited by CPU training cost


def image_input(img: np.ndarray, size=SIZE) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = size
    s = min(h / g.shape[0], w / g.shape[1])
    r = cv2.resize(g, (max(1, int(g.shape[1] * s)), max(1, int(g.shape[0] * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros(size, np.uint8)
    out[:r.shape[0], :r.shape[1]] = 255 - r
    return out[None]


class ECGImageCNN(nn.Module):
    """Input ``[batch, 1, H, W]`` uint8 or float in [0, 1]; output ``[batch, n_classes]`` logits."""

    def __init__(self, n_classes: int = 5, width: int = 32, dropout: float = 0.3):
        super().__init__()
        chans = [1, width // 2, width, 2 * width, 4 * width, 4 * width]
        layers = []
        for i, o in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(8 * width, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        h = self.features(x)
        return self.head(torch.cat([h.mean((-2, -1)), h.amax((-2, -1))], 1))
