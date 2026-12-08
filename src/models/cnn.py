"""Baseline 1D CNN: four conv blocks, global average + max pooling, one linear layer (5 logits)."""
from __future__ import annotations

import torch
from torch import nn


class ECGCNN(nn.Module):
    """Input ``[batch, 12, samples]`` (normalised mV), output ``[batch, n_classes]`` logits."""

    def __init__(self, n_leads: int = 12, n_classes: int = 5, width: int = 64, dropout: float = 0.2):
        super().__init__()
        chans = [n_leads, width // 2, width, 2 * width, 2 * width]
        layers = []
        for i, o in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv1d(i, o, 7, padding=3, bias=False), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(4 * width, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))
