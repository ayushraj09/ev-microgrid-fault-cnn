"""1-D CNN for micro-grid fault classification.

Architecture mirrors the structure described in the paper (Section III,
Fig. 2): an input layer, stacked convolution + pooling layers for automatic
feature extraction, then three fully connected hidden layers and a softmax
output layer ("winner-takes-all", eq. 4).

Receptive field
---------------
With kernel_size k = 9 and three conv blocks each followed by a pool of 4,
the receptive field on the input grid is

    RF = 1 + (k-1) * (1 + p + p^2)          with p = 4
       = 1 +   8    * (1 + 4 + 16) = 169 samples

At the effective rate of 2.5 kHz that is ~68 ms, i.e. in the same range as
the 0.1 s receptive field quoted in the paper (Section V).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import ModelConfig


class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int, pool: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=k, padding=k // 2),
            nn.BatchNorm1d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(pool),
        )

    def forward(self, x):
        return self.block(x)


class FaultCNN(nn.Module):
    """Convolution + pooling feature extractor followed by an MLP classifier."""

    def __init__(self, cfg: ModelConfig, window_len: int):
        super().__init__()
        chans = (cfg.in_channels,) + tuple(cfg.conv_channels)
        self.features = nn.Sequential(*[
            ConvBlock(chans[i], chans[i + 1], cfg.kernel_size, cfg.pool_size)
            for i in range(len(cfg.conv_channels))
        ])

        # global average pooling keeps the head independent of window length
        self.gap = nn.AdaptiveAvgPool1d(1)

        dims = (cfg.conv_channels[-1],) + tuple(cfg.fc_dims)
        layers = []
        for i in range(len(cfg.fc_dims)):
            layers += [
                nn.Linear(dims[i], dims[i + 1]),
                nn.ReLU(inplace=True),
                nn.Dropout(cfg.dropout),
            ]
        self.classifier = nn.Sequential(*layers)
        self.head = nn.Linear(cfg.fc_dims[-1], cfg.n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [batch, channels, window_len] -> logits [batch, n_classes]"""
        z = self.features(x)
        z = self.gap(z).squeeze(-1)
        z = self.classifier(z)
        return self.head(z)

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Penultimate features -- useful for t-SNE / clustering plots
        analogous to the paper's Fig. 3 parameter clustering."""
        z = self.features(x)
        z = self.gap(z).squeeze(-1)
        return self.classifier(z)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
