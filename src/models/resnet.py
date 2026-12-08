"""1D ResNet: wide-kernel stem, four residual stages (stride 2 each), global pooling, linear head."""
from __future__ import annotations

import torch
from torch import nn


class _Block(nn.Module):
    def __init__(self, i: int, o: int, stride: int, k: int = 7, dropout: float = 0.0):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(i, o, k, stride, k // 2, bias=False), nn.BatchNorm1d(o), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Conv1d(o, o, k, 1, k // 2, bias=False), nn.BatchNorm1d(o))
        self.skip = nn.Identity() if i == o and stride == 1 else nn.Sequential(
            nn.Conv1d(i, o, 1, stride, bias=False), nn.BatchNorm1d(o))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


class ECGResNet(nn.Module):
    """Input ``[batch, 12, samples]``, output ``[batch, n_classes]`` logits. ``config`` keys: width, dropout."""

    def __init__(self, config: dict | None = None, n_leads: int = 12, n_classes: int = 5):
        super().__init__()
        c = {"width": 64, "dropout": 0.2, **(config or {})}
        w, d = c["width"], c["dropout"]
        self.stem = nn.Sequential(nn.Conv1d(n_leads, w, 15, 2, 7, bias=False), nn.BatchNorm1d(w), nn.ReLU())
        chans = [w, w, 2 * w, 2 * w, 4 * w]
        self.stages = nn.Sequential(*[_Block(i, o, 2, dropout=d) for i, o in zip(chans[:-1], chans[1:])])
        self.head = nn.Sequential(nn.Dropout(d), nn.Linear(2 * chans[-1], n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(x))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))
