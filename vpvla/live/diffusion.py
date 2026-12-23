"""Diffusion loss, sampler and candidate choice shared by the Markov and Ark policies.

Both study arms must train and sample alike. Seeded results also depend on the order of the
random draws in this file.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .network import VPSchedule

# Maps a noised action chunk (N, H, A) and its noise level (N,) to the predicted noise.
NoisePredictor = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def color_jitter(x: torch.Tensor) -> torch.Tensor:
    """Brightness and contrast jitter of `(B, ..., C, H, W)`, constant within each batch item and 3-channel view."""
    c = x.shape[-3]
    views = max(1, c // 3)
    per_item = (x.shape[0], *(1,) * (x.ndim - 1))
    chunks = []
    for v in range(views):
        xv = x[..., 3 * v : 3 * (v + 1), :, :]
        gain = 1.0 + (torch.rand(per_item, device=x.device, dtype=x.dtype) * 0.24 - 0.12)
        bias = torch.rand(per_item, device=x.device, dtype=x.dtype) * 0.12 - 0.06
        # Preserve saturated visual-prompt overlays on second view with lighter jitter
        scale = 0.5 if v > 0 else 1.0
        chunks.append((xv * (1.0 + scale * (gain - 1.0)) + scale * bias).clamp(0.0, 1.0))
    if c % 3:
        chunks.append(x[..., 3 * views :, :, :])
    return torch.cat(chunks, dim=-3)


def masked_noise_mse(
    predict_noise: NoisePredictor,
    schedule: VPSchedule,
    norm_actions: torch.Tensor,  # (N, H, A)
    chunk_mask: torch.Tensor,  # (N, H)
) -> torch.Tensor:
    """Denoising MSE at one random noise level per sample, averaged over the supervised steps."""
    n, _, action_dim = norm_actions.shape
    level_idx = torch.randint(0, schedule.num_levels, (n,), device=norm_actions.device)
    noise = torch.randn_like(norm_actions)
    noised = (
        schedule.sqrt_alpha_bar[level_idx].view(n, 1, 1) * norm_actions
        + schedule.sqrt_one_minus_alpha_bar[level_idx].view(n, 1, 1) * noise
    )
    sq_err = (noise - predict_noise(noised, schedule.t_grid[level_idx])) ** 2
    mask = chunk_mask.to(sq_err.dtype).unsqueeze(-1)
    return (sq_err * mask).sum() / (mask.sum() * action_dim).clamp_min(1.0)


def sample_ddim(
    predict_noise: NoisePredictor,
    schedule: VPSchedule,
    shape: tuple[int, int, int],  # (K, H, A)
    *,
    device: torch.device,
    eta: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """Denoise K normalized action chunks. `eta=0` draws no noise after the initial sample."""
    x = torch.randn(shape, device=device, dtype=torch.float32, generator=generator)
    for i in range(schedule.num_levels - 1, -1, -1):
        eps = predict_noise(x, schedule.t_grid[i].expand(shape[0]))
        ab = schedule.alpha_bar[i]
        ab_prev = schedule.alpha_bar_prev[i]
        x0_pred = ((x - torch.sqrt(1.0 - ab) * eps) / torch.sqrt(ab)).clamp(-1.5, 1.5)
        if i == 0:
            return x0_pred
        sigma = eta * torch.sqrt(((1.0 - ab_prev) / (1.0 - ab)) * (1.0 - ab / ab_prev)).clamp_min(0.0)
        dir_xt = torch.sqrt((1.0 - ab_prev - sigma**2).clamp_min(0.0)) * eps
        x = torch.sqrt(ab_prev) * x0_pred + dir_xt
        if eta != 0:
            x = x + sigma * torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    return x


def select_chunk(candidates: np.ndarray, max_step_pos: float) -> tuple[np.ndarray, float]:
    """Choose one of K chunks `(K, H, A)` and return it with the translation spread (m) across all K."""
    xyz = candidates[:, :, :3]
    chunk_std = float(np.std(xyz, axis=0).mean()) if len(candidates) > 1 else 0.0

    # Among candidates passing the step-magnitude check (all, if none pass), take the one closest to the median
    step_norms = np.linalg.norm(xyz, axis=-1).max(axis=-1)
    safe_idx = np.where(step_norms <= max_step_pos)[0]
    pool = safe_idx if len(safe_idx) > 0 else np.arange(len(candidates))
    med = np.median(xyz[pool], axis=0)
    dists = np.linalg.norm(xyz[pool] - med[None, :, :], axis=-1).mean(axis=-1)
    return candidates[int(pool[int(np.argmin(dists))])], chunk_std
