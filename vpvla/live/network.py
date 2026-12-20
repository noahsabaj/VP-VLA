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

# Default SimplerEnv WidowX physical bounds (MotionExecutor max_step_pos=0.02m, max_step_rot=0.15rad).
DEFAULT_ACTION_LOW = (-0.04, -0.04, -0.04, -0.25, -0.25, -0.25, 0.0)
DEFAULT_ACTION_HIGH = (0.04, 0.04, 0.04, 0.25, 0.25, 0.25, 1.0)
DEFAULT_STATE_LOW = (-0.15, -0.35, -0.05, -math.pi, -math.pi, -math.pi, -1.0, 0.0)
DEFAULT_STATE_HIGH = (0.55, 0.35, 0.45, math.pi, math.pi, math.pi, 1.0, 1.0)

BACKBONE_BLOCKS: dict[str, tuple[int, int, int, int]] = {
    "tiny": (1, 1, 1, 1),
    "resnet18": (2, 2, 2, 2),
    "resnet34": (3, 4, 6, 3),
}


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


def _gn(channels: int) -> nn.GroupNorm:
    groups = 32
    while channels % groups != 0 and groups > 1:
        groups //= 2
    return nn.GroupNorm(groups, channels)


class _PreActBlock(nn.Module):
    """Pre-activation ResNet residual block with GroupNorm."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.gn1 = _gn(in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn2 = _gn(out_ch)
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


class _SpatialSoftmax(nn.Module):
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
        self.out_norm = _gn(c * 8)
        self.spatial_softmax = _SpatialSoftmax(c * 8)
        self.proj = nn.Linear(c * 8 * 3, embed_dim)

    @staticmethod
    def _make_stage(in_ch: int, out_ch: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [_PreActBlock(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(_PreActBlock(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    @staticmethod
    def _apply_color_jitter(x: torch.Tensor) -> torch.Tensor:
        """Fast vectorized brightness/contrast jitter on GPU (per-3-channel camera view)."""
        b, c, _, _ = x.shape
        views = max(1, c // 3)
        chunks = []
        for v in range(views):
            xv = x[:, 3 * v : 3 * (v + 1)]
            gain = 1.0 + (torch.rand((b, 1, 1, 1), device=x.device, dtype=x.dtype) * 0.24 - 0.12)
            bias = torch.rand((b, 1, 1, 1), device=x.device, dtype=x.dtype) * 0.12 - 0.06
            # Preserve saturated visual-prompt overlays on second view with lighter jitter
            scale = 0.5 if v > 0 else 1.0
            chunks.append((xv * (1.0 + scale * (gain - 1.0)) + scale * bias).clamp(0.0, 1.0))
        if c % 3:
            chunks.append(x[:, 3 * views :])
        return torch.cat(chunks, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype == torch.uint8:
            x = x.to(torch.float32) / 255.0
        if self.training and self.color_jitter:
            x = self._apply_color_jitter(x)
        x = (x - 0.5) * 2.0
        h = self.pool(self.stem(x))
        h = self.stage4(self.stage3(self.stage2(self.stage1(h))))
        h = F.relu(self.out_norm(h), inplace=True)
        keypoints = self.spatial_softmax(h)
        pooled = h.mean(dim=(2, 3))
        return self.proj(torch.cat([keypoints, pooled], dim=-1))


class _FourierEmbedding(nn.Module):
    """Learned random Fourier feature embedding of scalar diffusion noise level."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"fourier_dim must be even, got {dim}")
        self.freqs = nn.Parameter(torch.randn(dim // 2) * 2.0 * math.pi)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        angles = t.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class _ResidualMLPBlock(nn.Module):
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


class LiveDiffusionPolicy(nn.Module):
    """Complete visuomotor diffusion chunk policy with masked training loss and batched DDIM sampling."""

    def __init__(self, cfg: LiveDiffusionConfig | None = None, normalizer: ActionNormalizer | None = None) -> None:
        super().__init__()
        self.cfg = cfg or LiveDiffusionConfig()
        self.normalizer = normalizer or ActionNormalizer()
        self.schedule = VPSchedule(self.cfg.noise_levels, self.cfg.beta_min, self.cfg.beta_max)
        from .vision import SpatialPatchAdapter, get_frozen_backbone_spec, is_frozen_backbone

        self.uses_frozen_features = is_frozen_backbone(self.cfg.backbone)
        self.encoder: nn.Module
        if self.uses_frozen_features:
            spec = get_frozen_backbone_spec(self.cfg.backbone)
            self.encoder = SpatialPatchAdapter(
                feature_dim=spec.feature_dim,
                grid_h=spec.grid_h,
                grid_w=spec.grid_w,
                embed_dim=self.cfg.embed_dim,
                keypoint_channels=self.cfg.spatial_keypoint_channels,
                feat_noise_std=self.cfg.feat_noise_std,
                patch_dropout=self.cfg.patch_dropout,
            )
        else:
            self.encoder = GroupNormResNet(
                in_channels=self.cfg.in_channels,
                backbone=self.cfg.backbone,
                base_channels=self.cfg.base_channels,
                embed_dim=self.cfg.embed_dim,
                color_jitter=self.cfg.color_jitter,
            )
        self.fourier = _FourierEmbedding(self.cfg.fourier_dim)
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
        self.blocks = nn.ModuleList(
            [_ResidualMLPBlock(self.cfg.denoiser_width) for _ in range(self.cfg.denoiser_blocks)]
        )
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
        b = obs_rgb.shape[0]
        device = obs_rgb.device
        vis_feat = self.encoder(obs_rgb)
        norm_state = self.normalizer.normalize_state(obs_state)
        norm_act = self.normalizer.normalize_action(actions)

        level_idx = torch.randint(0, self.cfg.noise_levels, (b,), device=device)
        sqrt_ab = self.schedule.sqrt_alpha_bar[level_idx].view(b, 1, 1)
        sqrt_1m = self.schedule.sqrt_one_minus_alpha_bar[level_idx].view(b, 1, 1)
        noise = torch.randn_like(norm_act)
        noised = sqrt_ab * norm_act + sqrt_1m * noise

        pred_noise = self._predict_noise(vis_feat, norm_state, noised, self.schedule.t_grid[level_idx], task_ids)
        sq_err = (noise - pred_noise) ** 2
        mask = chunk_mask.to(sq_err.dtype).unsqueeze(-1)
        denom = (mask.sum() * self.cfg.action_dim).clamp_min(1.0)
        return (sq_err * mask).sum() / denom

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

        x = torch.randn(
            (num_candidates, self.cfg.chunk_horizon, self.cfg.action_dim),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        for i in range(self.cfg.noise_levels - 1, -1, -1):
            t_val = self.schedule.t_grid[i].expand(num_candidates)
            eps = self._predict_noise(vis_feat, norm_state, x, t_val, task_ids)
            ab = self.schedule.alpha_bar[i]
            ab_prev = self.schedule.alpha_bar_prev[i]
            x0_pred = ((x - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)).clamp(-1.5, 1.5)
            if i == 0:
                x = x0_pred
            else:
                sigma = eta * torch.sqrt(((1.0 - ab_prev) / (1.0 - ab)) * (1.0 - ab / ab_prev)).clamp_min(0.0)
                dir_xt = torch.sqrt((1.0 - ab_prev - sigma**2).clamp_min(0.0)) * eps
                x = torch.sqrt(ab_prev) * x0_pred + dir_xt
                if eta != 0:
                    x = x + sigma * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)

        candidates = self.normalizer.unnormalize_action(x).detach().cpu().numpy().astype(np.float64)
        # Translational epistemic spread (meters) across the K candidates
        chunk_std = float(np.std(candidates[:, :, :3], axis=0).mean()) if num_candidates > 1 else 0.0

        # Pick the first candidate passing a step-magnitude safety check (closest to ensemble median)
        step_norms = np.linalg.norm(candidates[:, :, :3], axis=-1).max(axis=-1)
        safe_idx = np.where(step_norms <= max_step_pos)[0]
        pool = safe_idx if len(safe_idx) > 0 else np.arange(num_candidates)
        med = np.median(candidates[pool, :, :3], axis=0)
        dists = np.linalg.norm(candidates[pool, :, :3] - med[None, :, :], axis=-1).mean(axis=-1)
        best = int(pool[int(np.argmin(dists))])
        return candidates[best], chunk_std, candidates
