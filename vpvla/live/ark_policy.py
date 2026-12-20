"""Ark-Routed Temporal Diffusion Policy for long-horizon Human-Free Live Imitation.

Couples our GroupNorm+SpatialSoftmax visual encoder (`GroupNormResNet`) and IDQL action-chunk
diffusion head (`FourierNoiseMLP`, `VPSchedule`) with an `ArkStack` episodic memory backbone
so the policy retains keyframe landmarks in a compact packed KV cache while compressing routine
transit steps into a fixed-size log-space recurrent state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from .ark import ArkConfig, ArkStack, ArkStackCache, RoutingOverride
from .network import (
    ActionNormalizer,
    GroupNormResNet,
    LiveDiffusionConfig,
    VPSchedule,
    _FourierEmbedding,
    _ResidualMLPBlock,
)
from .vision import SpatialPatchAdapter, get_frozen_backbone_spec, is_frozen_backbone


@dataclass(frozen=True)
class ArkTemporalDiffusionConfig:
    """Configuration for `ArkTemporalDiffusionPolicy`."""

    vision: LiveDiffusionConfig = field(default_factory=LiveDiffusionConfig)
    ark: ArkConfig = field(default_factory=ArkConfig)
    seq_len: int = 32
    include_prev_action: bool = False  # Disabled by default to prevent BC causal-confusion copycatting
    ark_include_state: bool = (
        False  # Exclude proprioception from Ark tokens to prevent s_t - s_{t-1} velocity copycatting
    )
    state_noise_std: float = 0.02  # Training-only normalized state jitter (when ark_include_state=True)
    mem_lag_max: int = 32  # Random training-time lag on mem_feat[t - lag] to break recent-frame velocity copycatting
    mem_lag_prob: float = 0.75  # Probability of applying Uniform(1, mem_lag_max) lag during training
    mem_dropout: float = 0.1
    use_current_vis_skip: bool = True
    grad_checkpoint_vision: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "vision": self.vision.to_dict(),
            "ark": self.ark.to_dict(),
            "seq_len": self.seq_len,
            "include_prev_action": self.include_prev_action,
            "ark_include_state": self.ark_include_state,
            "state_noise_std": self.state_noise_std,
            "mem_lag_max": self.mem_lag_max,
            "mem_lag_prob": self.mem_lag_prob,
            "mem_dropout": self.mem_dropout,
            "use_current_vis_skip": self.use_current_vis_skip,
            "grad_checkpoint_vision": self.grad_checkpoint_vision,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArkTemporalDiffusionConfig:
        return cls(
            vision=LiveDiffusionConfig.from_dict(data["vision"]),
            ark=ArkConfig.from_dict(data["ark"]),
            seq_len=int(data.get("seq_len", 32)),
            include_prev_action=bool(data.get("include_prev_action", False)),
            # Preserve legacy checkpoints saved before `ark_include_state` existed (which included state)
            ark_include_state=bool(data.get("ark_include_state", True)),
            state_noise_std=float(data.get("state_noise_std", 0.02)),
            mem_lag_max=int(data.get("mem_lag_max", 0)),
            mem_lag_prob=float(data.get("mem_lag_prob", 0.75)),
            mem_dropout=float(data.get("mem_dropout", 0.1)),
            use_current_vis_skip=bool(data.get("use_current_vis_skip", True)),
            grad_checkpoint_vision=bool(data.get("grad_checkpoint_vision", False)),
        )


class ArkTemporalDiffusionPolicy(nn.Module):
    """Episodic-memory visuomotor diffusion policy backed by `ArkStack`."""

    def __init__(
        self,
        cfg: ArkTemporalDiffusionConfig | None = None,
        normalizer: ActionNormalizer | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or ArkTemporalDiffusionConfig()
        vcfg = self.cfg.vision
        acfg = self.cfg.ark

        self.normalizer = normalizer or ActionNormalizer()
        self.schedule = VPSchedule(vcfg.noise_levels, vcfg.beta_min, vcfg.beta_max)
        self.uses_frozen_features = is_frozen_backbone(vcfg.backbone)
        self.encoder: nn.Module
        if self.uses_frozen_features:
            spec = get_frozen_backbone_spec(vcfg.backbone)
            self.encoder = SpatialPatchAdapter(
                feature_dim=spec.feature_dim,
                grid_h=spec.grid_h,
                grid_w=spec.grid_w,
                embed_dim=vcfg.embed_dim,
                keypoint_channels=vcfg.spatial_keypoint_channels,
                feat_noise_std=vcfg.feat_noise_std,
                patch_dropout=vcfg.patch_dropout,
            )
        else:
            # Disable per-frame jitter inside ResNet so we can apply temporally consistent per-episode jitter
            self.encoder = GroupNormResNet(
                in_channels=vcfg.in_channels,
                backbone=vcfg.backbone,
                base_channels=vcfg.base_channels,
                embed_dim=vcfg.embed_dim,
                color_jitter=False,
            )
        self.task_embed = nn.Embedding(vcfg.num_tasks, vcfg.task_embed_dim) if vcfg.num_tasks > 1 else None

        step_in_dim = (
            vcfg.embed_dim
            + (vcfg.state_dim if self.cfg.ark_include_state else 0)
            + (vcfg.action_dim if self.cfg.include_prev_action else 0)
            + (vcfg.task_embed_dim if self.task_embed is not None else 0)
        )
        self.step_proj = nn.Sequential(
            nn.LayerNorm(step_in_dim),
            nn.Linear(step_in_dim, acfg.d_model),
            nn.SiLU(),
            nn.Linear(acfg.d_model, acfg.d_model),
        )
        self.ark = ArkStack(acfg)

        self.fourier = _FourierEmbedding(vcfg.fourier_dim)
        flat_action_dim = vcfg.chunk_horizon * vcfg.action_dim
        denoiser_in_dim = (
            acfg.d_model
            + (vcfg.embed_dim if self.cfg.use_current_vis_skip else 0)
            + vcfg.state_dim
            + (vcfg.task_embed_dim if self.task_embed is not None else 0)
            + vcfg.fourier_dim
            + flat_action_dim
        )
        self.in_proj = nn.Linear(denoiser_in_dim, vcfg.denoiser_width)
        self.blocks = nn.ModuleList([_ResidualMLPBlock(vcfg.denoiser_width) for _ in range(vcfg.denoiser_blocks)])
        self.out_norm = nn.LayerNorm(vcfg.denoiser_width)
        self.out_proj = nn.Linear(vcfg.denoiser_width, flat_action_dim)

    @staticmethod
    def _apply_sequence_color_jitter(x: torch.Tensor) -> torch.Tensor:
        """Apply temporally consistent brightness/contrast jitter per episode across (B, T, C, H, W)."""
        b, _, c, _, _ = x.shape
        views = max(1, c // 3)
        chunks = []
        for v in range(views):
            xv = x[:, :, 3 * v : 3 * (v + 1)]
            gain = 1.0 + (torch.rand((b, 1, 1, 1, 1), device=x.device, dtype=x.dtype) * 0.24 - 0.12)
            bias = torch.rand((b, 1, 1, 1, 1), device=x.device, dtype=x.dtype) * 0.12 - 0.06
            scale = 0.5 if v > 0 else 1.0
            chunks.append((xv * (1.0 + scale * (gain - 1.0)) + scale * bias).clamp(0.0, 1.0))
        if c % 3:
            chunks.append(x[:, :, 3 * views :])
        return torch.cat(chunks, dim=2)

    def _encode_frames(self, obs_input: torch.Tensor) -> torch.Tensor:
        """Encode `(B, T, C, H, W)` frames or `(B, T, N_tok, D)` cached frozen ViT tokens."""
        if self.uses_frozen_features:
            return self.encoder(obs_input)
        b, t_len, c, h, w = obs_input.shape
        x = obs_input.to(torch.float32) / 255.0 if obs_input.dtype == torch.uint8 else obs_input.to(torch.float32)
        if self.training and self.cfg.vision.color_jitter:
            x = self._apply_sequence_color_jitter(x)
        flat = x.reshape(b * t_len, c, h, w)
        if self.training and self.cfg.grad_checkpoint_vision:
            feat = grad_checkpoint(self.encoder, flat, use_reentrant=False)
        else:
            feat = self.encoder(flat)
        return feat.reshape(b, t_len, -1)

    def _build_step_tokens(
        self,
        vis_feat: torch.Tensor,  # (..., embed_dim)
        norm_state: torch.Tensor,  # (..., state_dim)
        prev_action: torch.Tensor | None,  # (..., action_dim)
        task_emb: torch.Tensor | None,  # (..., task_embed_dim)
    ) -> torch.Tensor:
        parts = [vis_feat]
        if self.cfg.ark_include_state:
            parts.append(norm_state)
        if self.cfg.include_prev_action:
            if prev_action is None:
                prev_action = torch.zeros(
                    (*vis_feat.shape[:-1], self.cfg.vision.action_dim),
                    device=vis_feat.device,
                    dtype=torch.float32,
                )
            parts.append(self.normalizer.normalize_action(prev_action).to(vis_feat.dtype))
        if task_emb is not None:
            parts.append(task_emb.to(vis_feat.dtype))
        return self.step_proj(torch.cat(parts, dim=-1))

    def _predict_noise(
        self,
        mem_feat: torch.Tensor,
        vis_feat: torch.Tensor,
        norm_state: torch.Tensor,
        noised_chunk: torch.Tensor,
        t_scalar: torch.Tensor,
        task_emb: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b = noised_chunk.shape[0]
        parts = [mem_feat]
        if self.cfg.use_current_vis_skip:
            parts.append(vis_feat)
        parts.append(norm_state)
        if task_emb is not None:
            parts.append(task_emb)
        parts.append(self.fourier(t_scalar))
        parts.append(noised_chunk.reshape(b, -1))
        h = self.in_proj(torch.cat(parts, dim=-1))
        for blk in self.blocks:
            h = blk(h)
        out = self.out_proj(F.silu(self.out_norm(h)))
        return out.reshape(b, self.cfg.vision.chunk_horizon, self.cfg.vision.action_dim)

    def _diffusion_mse(
        self,
        mem_feat: torch.Tensor,  # (B, T, D)
        vis_feat: torch.Tensor,  # (B, T, E)
        norm_state: torch.Tensor,  # (B, T, 8)
        actions: torch.Tensor,  # (B, T, H, 7)
        chunk_mask: torch.Tensor,  # (B, T, H)
        valid_mask: torch.Tensor,  # (B, T) bool
        task_emb_seq: torch.Tensor | None,
    ) -> torch.Tensor:
        device = mem_feat.device
        vcfg = self.cfg.vision
        sup_mask = valid_mask & (chunk_mask.sum(dim=-1) > 0.0)
        if not bool(sup_mask.any().item()):
            return (mem_feat.sum() * 0.0).to(torch.float32)

        mem_sup = mem_feat[sup_mask]
        vis_sup = vis_feat[sup_mask]
        state_sup = norm_state[sup_mask]
        act_sup = self.normalizer.normalize_action(actions[sup_mask])
        cmask_sup = chunk_mask[sup_mask]
        task_sup = task_emb_seq[sup_mask] if task_emb_seq is not None else None

        n_sup = act_sup.shape[0]
        level_idx = torch.randint(0, vcfg.noise_levels, (n_sup,), device=device)
        sqrt_ab = self.schedule.sqrt_alpha_bar[level_idx].view(n_sup, 1, 1)
        sqrt_1m = self.schedule.sqrt_one_minus_alpha_bar[level_idx].view(n_sup, 1, 1)
        noise = torch.randn_like(act_sup)
        noised = sqrt_ab * act_sup + sqrt_1m * noise

        pred_noise = self._predict_noise(
            mem_sup,
            vis_sup,
            state_sup,
            noised,
            self.schedule.t_grid[level_idx],
            task_sup,
        )
        sq_err = (noise - pred_noise) ** 2
        m = cmask_sup.to(sq_err.dtype).unsqueeze(-1)
        denom = (m.sum() * vcfg.action_dim).clamp_min(1.0)
        return (sq_err * m).sum() / denom

    def compute_loss(
        self,
        obs_rgb: torch.Tensor,  # (B, T, C, H, W)
        obs_state: torch.Tensor,  # (B, T, 8)
        actions: torch.Tensor,  # (B, T, H_chunk, 7)
        chunk_mask: torch.Tensor,  # (B, T, H_chunk)
        valid_mask: torch.Tensor,  # (B, T) bool
        prev_actions: torch.Tensor | None = None,  # (B, T, 7)
        task_ids: torch.Tensor | None = None,  # (B,)
        iid_batch: dict[str, torch.Tensor] | None = None,
        iid_loss_weight: float = 0.5,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Jointly compute dense-window masked DDPM loss, optional T=1 i.i.d. visual-anchor loss,
        and detached Ark router loss.

        The optional `iid_batch` passes `B_iid` diverse single-frame transitions (`T=1`) through
        the exact same encoder, Ark stack (`compute_router_loss=False`), and denoiser so the
        SpatialSoftmax visual encoder receives high scene-pose diversity per gradient step without
        perturbing multi-step Ark router statistics.
        """
        b, t_len = obs_rgb.shape[:2]
        device = obs_rgb.device
        vcfg = self.cfg.vision

        vis_feat = self._encode_frames(obs_rgb)  # (B, T, E)
        norm_state = self.normalizer.normalize_state(obs_state)  # (B, T, 8)
        if self.training and self.cfg.state_noise_std > 0.0:
            # Break s_t - s_{t-1} velocity-extrapolation copycatting in temporal BC
            norm_state_ark = norm_state + torch.randn_like(norm_state) * self.cfg.state_noise_std
        else:
            norm_state_ark = norm_state
        task_emb_seq: torch.Tensor | None = None
        if self.task_embed is not None:
            tid = torch.zeros(b, dtype=torch.long, device=device) if task_ids is None else task_ids
            task_emb_seq = self.task_embed(tid.clamp(0, vcfg.num_tasks - 1)).unsqueeze(1).expand(b, t_len, -1)

        step_tokens = self._build_step_tokens(vis_feat, norm_state_ark, prev_actions, task_emb_seq)
        mem_feat, ark_aux = self.ark.forward_sequence(
            step_tokens,
            valid_mask,
            compute_router_loss=True,
            update_budget_dual=self.training,
        )
        # Anti-copycat causal memory-lag augmentation: pair current (vis_t, state_t) with mem_{t - lag}
        # so the denoiser cannot extrapolate recent arm velocity from mem_t and must extract persistent
        # episodic state (e.g. step 0..4 cue flash, completed subtasks) from Ark memory.
        if self.training and self.cfg.mem_lag_max > 0 and t_len > 1 and self.cfg.mem_lag_prob > 0.0:
            max_lag = min(int(self.cfg.mem_lag_max), t_len - 1)
            t_idx = torch.arange(t_len, device=device).unsqueeze(0).expand(b, t_len)
            lags = torch.randint(1, max_lag + 1, (b, t_len), device=device)
            apply_lag = torch.rand((b, t_len), device=device) < float(self.cfg.mem_lag_prob)
            src_idx = torch.where(apply_lag, (t_idx - lags).clamp_min(0), t_idx)
            mem_feat = torch.gather(mem_feat, dim=1, index=src_idx.unsqueeze(-1).expand_as(mem_feat))
        if self.training and self.cfg.mem_dropout > 0.0:
            mem_feat = F.dropout(mem_feat, p=self.cfg.mem_dropout, training=True)

        seq_diff_loss = self._diffusion_mse(
            mem_feat, vis_feat, norm_state, actions, chunk_mask, valid_mask, task_emb_seq
        )

        iid_diff_val = 0.0
        if iid_batch is not None and iid_loss_weight > 0.0:
            iid_raw = iid_batch["obs_feat"] if self.uses_frozen_features else iid_batch["obs_rgb"]
            iid_obs = iid_raw.unsqueeze(1)
            iid_state = iid_batch["obs_state"].unsqueeze(1)  # (B_iid, 1, 8)
            iid_act = iid_batch["actions"].unsqueeze(1)  # (B_iid, 1, H, 7)
            iid_cmask = iid_batch["chunk_mask"].unsqueeze(1)  # (B_iid, 1, H)
            b_iid = iid_obs.shape[0]
            iid_valid = torch.ones((b_iid, 1), device=device, dtype=torch.bool)
            iid_vis = self._encode_frames(iid_obs)
            iid_ns = self.normalizer.normalize_state(iid_state)
            iid_task_emb: torch.Tensor | None = None
            if self.task_embed is not None:
                itid = iid_batch.get("task_ids")
                if itid is None:
                    itid = torch.zeros(b_iid, dtype=torch.long, device=device)
                iid_task_emb = self.task_embed(itid.clamp(0, vcfg.num_tasks - 1)).unsqueeze(1)
            iid_tok = self._build_step_tokens(iid_vis, iid_ns, None, iid_task_emb)
            iid_mem, _ = self.ark.forward_sequence(
                iid_tok, iid_valid, compute_router_loss=False, update_budget_dual=False
            )
            if self.training and self.cfg.mem_dropout > 0.0:
                iid_mem = F.dropout(iid_mem, p=self.cfg.mem_dropout, training=True)
            iid_diff_loss = self._diffusion_mse(iid_mem, iid_vis, iid_ns, iid_act, iid_cmask, iid_valid, iid_task_emb)
            iid_diff_val = float(iid_diff_loss.detach().item())
            w_iid = float(iid_loss_weight)
            diffusion_loss = (1.0 - w_iid) * seq_diff_loss + w_iid * iid_diff_loss
        else:
            diffusion_loss = seq_diff_loss

        router_loss = ark_aux["router_loss"]
        total_loss = diffusion_loss + router_loss
        metrics: dict[str, Any] = {
            "total_loss": float(total_loss.detach().item()),
            "diffusion_loss": float(diffusion_loss.detach().item()),
            "seq_diffusion_loss": float(seq_diff_loss.detach().item()),
            "iid_diffusion_loss": iid_diff_val,
            "router_loss": float(router_loss.detach().item()),
            "approx_loss": float(ark_aux["approx_loss"].item()),
            "budget_loss": float(ark_aux["budget_loss"].item()),
            "realized_linear_frac": float(ark_aux["realized_linear_frac"].item()),
            "budget_lambda": float(ark_aux["budget_lambda"].item()),
            "per_layer_kv_frac": [float(v) for v in ark_aux["per_layer_kv_frac"].cpu().tolist()],
        }
        return total_loss, metrics

    def init_cache(self, batch_size: int = 1, device: torch.device | str | None = None) -> ArkStackCache:
        return self.ark.init_cache(batch_size=batch_size, device=device)

    @torch.inference_mode()
    def observe_step(
        self,
        obs_input: torch.Tensor,
        obs_state: torch.Tensor,
        cache: ArkStackCache,
        *,
        prev_action: torch.Tensor | None = None,
        task_id: int = 0,
        routing_override: RoutingOverride = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        """Encode one frame or cached ViT token map and advance `cache` by 1 Ark decode step."""
        device = next(self.parameters()).device
        if self.uses_frozen_features:
            if obs_input.ndim == 2:
                obs_input = obs_input.unsqueeze(0)
        elif obs_input.ndim == 3:
            obs_input = obs_input.unsqueeze(0)
        if obs_state.ndim == 1:
            obs_state = obs_state.unsqueeze(0)
        obs_input = obs_input.to(device=device)
        obs_state = obs_state.to(device=device, dtype=torch.float32)
        if prev_action is not None:
            if prev_action.ndim == 1:
                prev_action = prev_action.unsqueeze(0)
            prev_action = prev_action.to(device=device, dtype=torch.float32)

        if self.uses_frozen_features:
            vis_feat = self.encoder(obs_input)  # (B, E)
        else:
            x = obs_input.to(torch.float32) / 255.0 if obs_input.dtype == torch.uint8 else obs_input.to(torch.float32)
            vis_feat = self.encoder(x)  # (B, E)
        norm_state = self.normalizer.normalize_state(obs_state)  # (B, 8)
        task_emb: torch.Tensor | None = None
        if self.task_embed is not None:
            tid = torch.full((obs_input.shape[0],), int(task_id), dtype=torch.long, device=device)
            task_emb = self.task_embed(tid.clamp(0, self.cfg.vision.num_tasks - 1))

        step_tok = self._build_step_tokens(vis_feat, norm_state, prev_action, task_emb)
        mem_feat, step_info = self.ark.step_decode(step_tok, cache, routing_override=routing_override)
        return mem_feat, vis_feat, norm_state, step_info

    @torch.inference_mode()
    def sample_chunks_step(
        self,
        obs_rgb: torch.Tensor,
        obs_state: torch.Tensor,
        cache: ArkStackCache,
        *,
        prev_action: torch.Tensor | None = None,
        task_id: int = 0,
        num_candidates: int = 8,
        eta: float = 1.0,
        max_step_pos: float = 0.035,
        generator: torch.Generator | None = None,
        routing_override: RoutingOverride = None,
    ) -> tuple[np.ndarray, float, np.ndarray, dict[str, Any]]:
        """Advance Ark episode memory by 1 step and sample K DDIM action chunks.

        Returns `(selected_chunk (H, 7), chunk_std_m, all_candidates (K, H, 7), step_info)`.
        """
        device = next(self.parameters()).device
        vcfg = self.cfg.vision
        mem_feat, vis_feat, norm_state, step_info = self.observe_step(
            obs_rgb,
            obs_state,
            cache,
            prev_action=prev_action,
            task_id=task_id,
            routing_override=routing_override,
        )

        mem_k = mem_feat.expand(num_candidates, -1)
        vis_k = vis_feat.expand(num_candidates, -1)
        state_k = norm_state.expand(num_candidates, -1)
        task_emb_k: torch.Tensor | None = None
        if self.task_embed is not None:
            tid = torch.full((num_candidates,), int(task_id), dtype=torch.long, device=device)
            task_emb_k = self.task_embed(tid.clamp(0, vcfg.num_tasks - 1))

        x = torch.randn(
            (num_candidates, vcfg.chunk_horizon, vcfg.action_dim),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        for i in range(vcfg.noise_levels - 1, -1, -1):
            t_val = self.schedule.t_grid[i].expand(num_candidates)
            eps = self._predict_noise(mem_k, vis_k, state_k, x, t_val, task_emb_k)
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
        chunk_std = float(np.std(candidates[:, :, :3], axis=0).mean()) if num_candidates > 1 else 0.0
        step_norms = np.linalg.norm(candidates[:, :, :3], axis=-1).max(axis=-1)
        safe_idx = np.where(step_norms <= max_step_pos)[0]
        pool = safe_idx if len(safe_idx) > 0 else np.arange(num_candidates)
        med = np.median(candidates[pool, :, :3], axis=0)
        dists = np.linalg.norm(candidates[pool, :, :3] - med[None, :, :], axis=-1).mean(axis=-1)
        best = int(pool[int(np.argmin(dists))])
        return candidates[best], chunk_std, candidates, step_info
