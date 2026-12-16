"""Waveform regressors sharing the same fixed-length input."""
import torch
from torch import nn


class ShrinkageBlock(nn.Module):
    """Residual shrinkage with channel-wise learned soft thresholds (1D adaptation)."""
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Sequential(nn.GroupNorm(4, channels), nn.ReLU(),
                                  nn.Conv1d(channels, channels, 3, padding=1),
                                  nn.GroupNorm(4, channels), nn.ReLU(),
                                  nn.Conv1d(channels, channels, 3, padding=1))
        self.threshold = nn.Sequential(nn.Linear(channels, channels), nn.ReLU(),
                                       nn.Linear(channels, channels), nn.Sigmoid())

    def forward(self, x):
        z = self.conv(x)
        avg = z.abs().mean(dim=-1)
        tau = (avg*self.threshold(avg)).unsqueeze(-1)
        return x + z.sign()*torch.relu(z.abs()-tau)


class DRSNRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(1, 16, 7, stride=2, padding=3),
                                 ShrinkageBlock(16), ShrinkageBlock(16),
                                 nn.Conv1d(16, 32, 3, stride=2, padding=1),
                                 ShrinkageBlock(32), ShrinkageBlock(32),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(32, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, x): return self.head(self.body(x)).squeeze(-1)


