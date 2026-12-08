"""ECG Transformer: convolutional patch embedding (0.1 s patches), learned positions, pre-norm encoder, mean pool."""
from __future__ import annotations

import torch
from torch import nn


class ECGTransformer(nn.Module):
    """Input ``[batch, 12, samples]``, output ``[batch, n_classes]`` logits.

    A strided convolution turns each ``patch`` samples into one token (1000 samples at 100 Hz -> 100 tokens of 0.1 s,
    about one QRS width), so attention cost stays small on CPU.
    """

    def __init__(self, n_leads: int = 12, n_classes: int = 5, samples: int = 1000, patch: int = 10, dim: int = 64,
                 depth: int = 3, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Sequential(nn.Conv1d(n_leads, dim, 2 * patch, patch, patch // 2), nn.GELU(),
                                   nn.Conv1d(dim, dim, 3, 1, 1))
        self.pos = nn.Parameter(torch.zeros(1, samples // patch + 1, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, activation="gelu", batch_first=True,
                                           norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, n_classes))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x).transpose(1, 2)            # [batch, tokens, dim]
        h = self.encoder(h + self.pos[:, : h.shape[1]])
        return self.head(h.mean(1))
