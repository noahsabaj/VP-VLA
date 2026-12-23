"""Lightweight visuomotor diffusion policy for Human-Free Live Imitation (PyTorch).

Follows Muppidi et al. (2026) Appendix A.2:
- Pre-activation ResNet encoder with GroupNorm (batch-size-1 invariant across train/infer),
  accepting 3-ch RGB or 6-ch [RGB, visual-prompt overlay] at 128x128.
- IDQL-style 3-block residual MLP denoiser (width 512, LayerNorm, SiLU) with learned
  Fourier noise-level features.
- Variance-preserving DDPM/DDIM schedule (L=10) with masked intervention-segment MSE loss
  and batched K-candidate sampling that yields a zero-cost chunk uncertainty signal.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .diffusion import color_jitter, masked_noise_mse, sample_ddim, select_chunk
from .layers import BACKBONE_BLOCKS, FourierEmbedding, ResidualMLPBlock, SpatialSoftmax, group_norm
from .vision import SpatialPatchAdapter, get_frozen_backbone_spec, is_frozen_backbone

# Default SimplerEnv WidowX physical bounds (MotionExecutor max_step_pos=0.02m, max_step_rot=0.15rad).
DEFAULT_ACTION_LOW = (-0.04, -0.04, -0.04, -0.25, -0.25, -0.25, 0.0)
DEFAULT_ACTION_HIGH = (0.04, 0.04, 0.04, 0.25, 0.25, 0.25, 1.0)
DEFAULT_STATE_LOW = (-0.15, -0.35, -0.05, -math.pi, -math.pi, -math.pi, -1.0, 0.0)
DEFAULT_STATE_HIGH = (0.55, 0.35, 0.45, math.pi, math.pi, math.pi, 1.0, 1.0)


@dataclass(frozen=True)
class LiveDiffusionConfig:
    """Architecture and diffusion hyperparameters for `LiveDiffusionPolicy`."""

    image_size: int = 128
    in_channels: int = 3  # 3 for RGB, 6 for [RGB, visual-prompt overlay]
    state_dim: int = 8
    action_dim: int = 7
    chunk_horizon: int = 5
    execute_steps: int = 3
    backbone: str = "resnet34"
    base_channels: int = 64
    embed_dim: int = 512
    denoiser_width: int = 512
    denoiser_blocks: int = 3
    fourier_dim: int = 64
    num_tasks: int = 1
    task_embed_dim: int = 32
    noise_levels: int = 10
    beta_min: float = 0.1
    beta_max: float = 10.0
    color_jitter: bool = True
    vision_model_id: str | None = None
    spatial_keypoint_channels: int = 96
    feat_noise_std: float = 0.02
    patch_dropout: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LiveDiffusionConfig:
        return cls(**data)


class ActionNormalizer(nn.Module):
    """Fixed-bound [-1, 1] normalizer for WidowX 7-D actions and 8-D states."""

    def __init__(
        self,
        action_low: tuple[float, ...] | np.ndarray = DEFAULT_ACTION_LOW,
        action_high: tuple[float, ...] | np.ndarray = DEFAULT_ACTION_HIGH,
        state_low: tuple[float, ...] | np.ndarray = DEFAULT_STATE_LOW,
        state_high: tuple[float, ...] | np.ndarray = DEFAULT_STATE_HIGH,
    ) -> None:
        super().__init__()
        self.register_buffer("action_low", torch.as_tensor(action_low, dtype=torch.float32))
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32))
        self.register_buffer("state_low", torch.as_tensor(state_low, dtype=torch.float32))
        self.register_buffer("state_high", torch.as_tensor(state_high, dtype=torch.float32))

    def normalize_action(self, action: torch.Tensor) -> torch.Tensor:
        span = (self.action_high - self.action_low).clamp_min(1e-6)
        return (2.0 * (action - self.action_low) / span - 1.0).clamp(-1.5, 1.5)

    def unnormalize_action(self, norm_action: torch.Tensor) -> torch.Tensor:
        span = self.action_high - self.action_low
        out = 0.5 * (norm_action.clamp(-1.2, 1.2) + 1.0) * span + self.action_low
        # Threshold binary gripper open channel cleanly to {0.0, 1.0}
        gripper = (out[..., 6:7] >= 0.5).to(out.dtype)
        return torch.cat([out[..., :6], gripper], dim=-1)

    def normalize_state(self, state: torch.Tensor) -> torch.Tensor:
        span = (self.state_high - self.state_low).clamp_min(1e-6)
        return (2.0 * (state - self.state_low) / span - 1.0).clamp(-2.0, 2.0)


class _PreActBlock(nn.Module):
    """Pre-activation ResNet residual block with GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.gn1 = group_norm(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn2 = group_norm(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.skip: nn.Module = (
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False)
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.gn1(x), inplace=True)
        shortcut = self.skip(h if not isinstance(self.skip, nn.Identity) else x)
        h = self.conv1(h)
        h = self.conv2(F.relu(self.gn2(h), inplace=True))
        return h + shortcut


class GroupNormResNet(nn.Module):
    """Pre-activation ResNet encoder with GroupNorm, SpatialSoftmax, and GPU-side color jitter."""

    def __init__(
        self,
        in_channels: int = 3,
        backbone: str = "resnet34",
        base_channels: int = 64,
        embed_dim: int = 512,
        color_jitter: bool = True,
    ) -> None:
        super().__init__()
        if backbone not in BACKBONE_BLOCKS:
            raise ValueError(f"Unknown backbone {backbone!r}; valid: {sorted(BACKBONE_BLOCKS)}")
        stage_sizes = BACKBONE_BLOCKS[backbone]
        c = base_channels
        self.color_jitter = bool(color_jitter)
        self.stem = nn.Conv2d(in_channels, c, kernel_size=7, stride=2, padding=3, bias=False)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.stage1 = self._make_stage(c, c, stage_sizes[0], stride=1)
        self.stage2 = self._make_stage(c, c * 2, stage_sizes[1], stride=2)
        self.stage3 = self._make_stage(c * 2, c * 4, stage_sizes[2], stride=2)
        # Keep stage4 at stride=1 so 128x128 -> 8x8 and 192x192 -> 12x12 spatial grids for SpatialSoftmax
        self.stage4 = self._make_stage(c * 4, c * 8, stage_sizes[3], stride=1)
        self.out_norm = group_norm(c * 8)
        self.spatial_softmax = SpatialSoftmax(c * 8)
        self.proj = nn.Linear(c * 8 * 3, embed_dim)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_PreActBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_PreActBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.to(torch.float32) / 255.0
        if self.training and self.color_jitter:
            x = color_jitter(x)
        x = (x - 0.5) * 2.0
        h = self.pool(self.stem(x))
        h = self.stage4(self.stage3(self.stage2(self.stage1(h))))
        h = F.relu(self.out_norm(h), inplace=True)
        keypoints = self.spatial_softmax(h)
        pooled = h.mean(dim=(2, 3))
        return self.proj(torch.cat([keypoints, pooled], dim=-1))


class VPSchedule(nn.Module):
    """Variance-preserving discrete diffusion schedule (L=10 levels, IDQL / Song et al.)."""

    def __init__(self, num_levels: int = 10, beta_min: float = 0.1, beta_max: float = 10.0) -> None:
        super().__init__()
        self.num_levels = int(num_levels)
        t = torch.linspace(1.0 / self.num_levels, 1.0, self.num_levels, dtype=torch.float32)
        log_alpha_bar = -(beta_min * t + 0.5 * (beta_max - beta_min) * (t**2))
        alpha_bar = torch.exp(log_alpha_bar).clamp(1e-4, 0.9999)
        alpha_bar_prev = torch.cat([torch.ones(1, dtype=torch.float32), alpha_bar[:-1]])
        self.register_buffer("t_grid", t)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("alpha_bar_prev", alpha_bar_prev)
        self.register_buffer("sqrt_alpha_bar", torch.sqrt(alpha_bar))
        self.register_buffer("sqrt_one_minus_alpha_bar", torch.sqrt(1.0 - alpha_bar))


def build_encoder(cfg: LiveDiffusionConfig, *, color_jitter: bool) -> nn.Module:
    """Token adapter for a frozen backbone, otherwise a trainable ResNet."""
    if is_frozen_backbone(cfg.backbone):
        spec = get_frozen_backbone_spec(cfg.backbone)
        return SpatialPatchAdapter(
            feature_dim=spec.feature_dim,
            grid_h=spec.grid_h,
            grid_w=spec.grid_w,
            embed_dim=cfg.embed_dim,
            keypoint_channels=cfg.spatial_keypoint_channels,
            feat_noise_std=cfg.feat_noise_std,
            patch_dropout=cfg.patch_dropout,
        )
    return GroupNormResNet(
        in_channels=cfg.in_channels,
        backbone=cfg.backbone,
        base_channels=cfg.base_channels,
        embed_dim=cfg.embed_dim,
        color_jitter=color_jitter,
    )


class LiveDiffusionPolicy(nn.Module):
    """Complete visuomotor diffusion chunk policy with masked training loss and batched DDIM sampling."""

    def __init__(self, cfg: LiveDiffusionConfig | None = None, normalizer: ActionNormalizer | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LiveDiffusionConfig()
        self.normalizer = normalizer or ActionNormalizer()
        self.schedule = VPSchedule(self.cfg.noise_levels, self.cfg.beta_min, self.cfg.beta_max)
        self.uses_frozen_features = is_frozen_backbone(self.cfg.backbone)
        self.encoder = build_encoder(self.cfg, color_jitter=self.cfg.color_jitter)
        self.fourier = FourierEmbedding(self.cfg.fourier_dim)
        self.task_embed = nn.Embedding(self.cfg.num_tasks, self.cfg.task_embed_dim) if self.cfg.num_tasks > 1 else None
        flat_action_dim = self.cfg.chunk_horizon * self.cfg.action_dim
        in_dim = (
            self.cfg.embed_dim
            + self.cfg.state_dim
            + (self.cfg.task_embed_dim if self.task_embed is not None else 0)
            + self.cfg.fourier_dim
            + flat_action_dim
        )
        self.in_proj = nn.Linear(in_dim, self.cfg.denoiser_width)
        self.blocks = nn.ModuleList([ResidualMLPBlock(self.cfg.denoiser_width) for _ in range(self.cfg.denoiser_blocks)])
        self.out_norm = nn.LayerNorm(self.cfg.denoiser_width)
        self.out_proj = nn.Linear(self.cfg.denoiser_width, flat_action_dim)

    def _predict_noise(
        self,
        vis_feat: torch.Tensor,
        norm_state: torch.Tensor,
        noised_chunk: torch.Tensor,
        t_scalar: torch.Tensor,
        task_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = noised_chunk.shape[0]
        parts = [vis_feat, norm_state]
        if self.task_embed is not None:
            tid = torch.zeros(b, dtype=torch.long, device=noised_chunk.device) if task_ids is None else task_ids
            parts.append(self.task_embed(tid.clamp(0, self.cfg.num_tasks - 1)))
        parts.append(self.fourier(t_scalar))
        parts.append(noised_chunk.reshape(b, -1))
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        out = self.out_proj(F.silu(self.out_norm(h)))
        return out.reshape(b, self.cfg.chunk_horizon, self.cfg.action_dim)

    def compute_loss(
        self,
        obs_rgb: torch.Tensor,
        obs_state: torch.Tensor,
        actions: torch.Tensor,
        chunk_mask: torch.Tensor,
        task_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Masked DDPM denoising MSE loss (Live Imitation Eq. 1 / Appendix A.2)."""
        vis_feat = self.encoder(obs_rgb)
        norm_state = self.normalizer.normalize_state(obs_state)
        return masked_noise_mse(
            lambda noised, t: self._predict_noise(vis_feat, norm_state, noised, t, task_ids),
            self.schedule,
            self.normalizer.normalize_action(actions),
            chunk_mask,
        )

    @torch.inference_mode()
    def sample_chunks(
        self,
        obs_rgb: torch.Tensor,
        obs_state: torch.Tensor,
        *,
        task_id: int = 0,
        num_candidates: int = 8,
        eta: float = 1.0,
        max_step_pos: float = 0.035,
        generator: torch.Generator | None = None,
    ) -> tuple[np.ndarray, float, np.ndarray]:
        """Encode one observation once and sample K DDIM action chunks.

        Returns `(selected_chunk (H, 7), chunk_std_m, all_candidates (K, H, 7))`.
        """
        device = next(self.parameters()).device
        if self.uses_frozen_features:
            if obs_rgb.ndim == 2:
                obs_rgb = obs_rgb.unsqueeze(0)
        elif obs_rgb.ndim == 3:
            obs_rgb = obs_rgb.unsqueeze(0)
        if obs_state.ndim == 1:
            obs_state = obs_state.unsqueeze(0)
        obs_rgb = obs_rgb.to(device=device)
        obs_state = obs_state.to(device=device, dtype=torch.float32)

        vis_feat = self.encoder(obs_rgb).expand(num_candidates, -1)
        norm_state = self.normalizer.normalize_state(obs_state).expand(num_candidates, -1)
        task_ids = (
            torch.full((num_candidates,), int(task_id), dtype=torch.long, device=device)
            if self.task_embed is not None
            else None
        )

        x = sample_ddim(
            lambda noised, t: self._predict_noise(vis_feat, norm_state, noised, t, task_ids),
            self.schedule,
            (num_candidates, self.cfg.chunk_horizon, self.cfg.action_dim),
            device=device,
            eta=eta,
            generator=generator,
        )
        candidates = self.normalizer.unnormalize_action(x).detach().cpu().numpy().astype(np.float64)
        chunk, chunk_std = select_chunk(candidates, max_step_pos)
        return chunk, chunk_std, candidates
