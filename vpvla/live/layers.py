"""Layers shared by the ResNet encoder, the frozen-token adapter and both diffusion heads."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONE_BLOCKS: dict[str, tuple[int, int, int, int]] = {
    "tiny": (1, 1, 1, 1),
    "resnet18": (2, 2, 2, 2),
    "resnet34": (3, 4, 6, 3),
}


def group_norm(channels: int) -> nn.GroupNorm:
    groups = 32
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class SpatialSoftmax(nn.Module):
    """2D SpatialSoftmax extracting expected normalized (x, y) keypoints per feature channel."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.log_temp = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        b, c, h, w = feat.shape
        temp = self.log_temp.exp().clamp(0.1, 10.0)
        logits = feat.reshape(b, c, h * w).to(torch.float32) / temp
        probs = F.softmax(logits, dim=-1)
        ys = torch.linspace(-1.0, 1.0, h, device=feat.device, dtype=torch.float32)
        xs = torch.linspace(-1.0, 1.0, w, device=feat.device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        ex = (probs * grid_x.reshape(1, 1, h * w)).sum(dim=-1)
        ey = (probs * grid_y.reshape(1, 1, h * w)).sum(dim=-1)
        return torch.cat([ex, ey], dim=-1).to(feat.dtype)


class FourierEmbedding(nn.Module):
    """Learned random Fourier feature embedding of scalar diffusion noise level."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"fourier_dim must be even, got {dim}")
        self.freqs = nn.Parameter(torch.randn(dim // 2) * 2.0 * math.pi)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angles = t.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class ResidualMLPBlock(nn.Module):
    """Pre-LayerNorm residual MLP block with SiLU activations (IDQL / Live Imitation)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.norm2 = nn.LayerNorm(width)
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(F.silu(self.norm1(x)))
        h = self.fc2(F.silu(self.norm2(h)))
        return x + h
