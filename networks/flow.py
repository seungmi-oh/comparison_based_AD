"""2-D normalizing flow with Glow-style affine coupling blocks.

Based on the CS-Flow project (https://github.com/marco-rudolph/cs-flow).
"""
import math

import numpy as np
import torch
from torch import nn

HALF_LOG_2PI = 0.9189385332046727


class Subnet(nn.Module):
    """Predicts the scale and shift of one half from the other. gamma starts at 0 (identity flow)."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.conv1 = nn.Conv2d(in_channels, 2 * in_channels, 3, padding=1)
        self.conv2 = nn.Conv2d(2 * in_channels, out_channels, 3, padding=1)
        self.act = nn.LeakyReLU(0.0)

    def forward(self, x):
        return self.conv2(self.act(self.conv1(x))) * self.gamma


class CouplingBlock(nn.Module):
    """A fixed random channel permutation followed by a two-way affine coupling."""

    def __init__(self, channels, clamp, seed):
        super().__init__()
        self.clamp = clamp
        self.permutation = torch.from_numpy(np.random.RandomState(seed).permutation(channels))
        self.len1 = channels // 2
        self.len2 = channels - self.len1
        self.subnet1 = Subnet(self.len1, 2 * self.len2)
        self.subnet2 = Subnet(self.len2, 2 * self.len1)

    def _log_scale(self, s):
        return self.clamp * 0.636 * torch.atan(s / self.clamp)

    def forward(self, x):
        """Returns the transformed features and the log-determinant map (B, H, W)."""
        x1, x2 = x[:, self.permutation].split([self.len1, self.len2], dim=1)

        s2, t2 = self.subnet2(x2).split([self.len1, self.len1], dim=1)
        y1 = torch.exp(self._log_scale(s2)) * x1 + t2
        s1, t1 = self.subnet1(y1).split([self.len2, self.len2], dim=1)
        y2 = torch.exp(self._log_scale(s1)) * x2 + t1

        y = torch.clamp(torch.cat((y1, y2), 1), -1e6, 1e6)
        log_det = torch.sum(self._log_scale(s1), dim=1) + torch.sum(self._log_scale(s2), dim=1)
        return y, log_det


class NormalizingFlow(nn.Module):
    def __init__(self, channels, n_blocks, clamp):
        super().__init__()
        self.blocks = nn.ModuleList(CouplingBlock(channels, clamp, seed=k) for k in range(n_blocks))

    def forward(self, x):
        """Log-likelihood per dimension at every position: (B, C, H, W) -> (B, H, W)."""
        channels, log_det = x.shape[1], 0.0
        for block in self.blocks:
            x, block_log_det = block(x)
            log_det = log_det + block_log_det
        return (-channels * HALF_LOG_2PI - 0.5 * torch.sum(x ** 2, 1) + log_det) / channels
