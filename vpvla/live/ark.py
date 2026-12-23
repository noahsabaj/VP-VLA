"""Attention Routing Kernels (Ark) for long-horizon visuomotor episodic memory.

Faithful PyTorch implementation of Bick et al., "Not Every Token Deserves Softmax"
(arXiv:2612.06276v1), Sections 3-4 and Appendices A/C:

- Per-layer, per-KV-group write-time binary router `r_{l,g}(x_t) = 1[sigma(w_R x_t) > tau]`.
- Shared per-KV-group scalar forget gate `f_{t,g} in (0, 1)` (no RoPE; data-dependent decay).
- Linear-branch-only QK-LoRA applied BEFORE per-branch QK-RMSNorm, positive feature map
  `phi(u) = 1 + elu(u)`, and no short convolutions (Table 7 & Table 8).
- Shared-denominator branch combination (Eqs. 5 & 12) with exact numerical parity, outside autocast, between:
  1. Parallel sequence training (`forward_sequence`) in fp32 log-space, and
  2. Incremental O(1) log-space recurrent + packed-KV online decode (`step_decode`, Algs. 3/7/8).
  Under bf16 autocast, as in training on CUDA, the projections and matmuls of `forward_sequence` run in
  bf16. Only the log-space softmax and the decay sums stay in fp32, so the parity is approximate there.
- Detached router objective (`L_approx` over `|Q|` sampled queries mixing branch-normalized
  distributions Eq. 8 + pooled one-sided STE `L_budget` with online EMA dual weight Eq. 9).
"""

from __future__ import annotations

import collections
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

RoutingMode = Literal["learned", "all_kv", "all_linear", "random_budget", "periodic_budget"]
AsyncMode = Literal["exp_only", "full_mixer"]
RoutingOverride = Literal["all_kv", "all_linear"] | torch.Tensor | None


@dataclass(frozen=True)
class ArkConfig:
    """Architecture, routing, and dual-budget hyperparameters for `ArkStack`."""

    d_model: int = 256
    num_layers: int = 3
    num_heads: int = 8
    num_kv_groups: int = 2
    lora_rank: int = 16
    mlp_ratio: float = 2.6667
    router_threshold: float = 0.5
    target_linear_frac: float = 0.85  # c_lin^* = 1 - c_KV^*
    approx_loss_weight: float = 2.0  # lambda_approx
    num_sampled_queries: int = 10  # |Q|
    budget_lr: float = 0.05  # eta in Eq. 9
    budget_ema_decay: float = 0.95
    budget_lambda_init: float = 0.0
    budget_lambda_max: float = 10.0
    init_forget_bias: float = -2.944  # softplus(-2.944) ~= 0.05 -> f_t ~= 0.95 (fast local group)
    init_forget_bias_min: float = -5.3  # softplus(-5.3) ~= 0.005 -> f_t ~= 0.995 (138-step episodic group)
    routing_mode: RoutingMode = "learned"
    # Async Attention (Knupp et al., arXiv:2612.13771v1): n-token causal shift taking KV attention
    # off the critical path. `exp_only` (Async-Ark) keeps O(1) linear state synchronous and shifts
    # only the exponential KV readout; `full_mixer` shifts the entire mixer output (Eq. 4).
    async_shift: int = 0
    async_mode: AsyncMode = "exp_only"
    async_layers: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.d_model % self.num_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by num_heads ({self.num_heads})")
        if self.num_heads % self.num_kv_groups != 0:
            raise ValueError(f"num_heads ({self.num_heads}) must be divisible by num_kv_groups ({self.num_kv_groups})")
        if not (0.0 <= self.target_linear_frac <= 1.0):
            raise ValueError(f"target_linear_frac must be in [0, 1], got {self.target_linear_frac}")
        if self.async_shift < 0:
            raise ValueError(f"async_shift must be >= 0, got {self.async_shift}")
        if self.async_mode not in ("exp_only", "full_mixer"):
            raise ValueError(f"Unknown async_mode: {self.async_mode!r}")
        if self.async_layers is not None:
            for idx in self.async_layers:
                if not (0 <= int(idx) < self.num_layers):
                    raise ValueError(f"async_layers index {idx} out of range [0, {self.num_layers})")

    def layer_async_shift(self, layer_idx: int) -> int:
        if self.async_shift <= 0:
            return 0
        if self.async_layers is None or layer_idx in self.async_layers:
            return int(self.async_shift)
        return 0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.num_heads

    @property
    def heads_per_group(self) -> int:
        return self.num_heads // self.num_kv_groups

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        if out["async_layers"] is not None:
            out["async_layers"] = list(out["async_layers"])
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArkConfig:
        clean = dict(data)
        if clean.get("async_layers") is not None:
            clean["async_layers"] = tuple(int(i) for i in clean["async_layers"])
        return cls(**clean)


class _RMSNorm(nn.Module):
    """RMSNorm over the trailing dimension, matching Ark's QK-RMSNorm and block norms."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(x.dtype) * self.weight


class _SwiGLU(nn.Module):
    """Gated SwiGLU channel mixer (Shazeer 2020; Ark Section 3.3)."""

    def __init__(self, d_model: int, mlp_ratio: float = 2.6667) -> None:
        super().__init__()
        hidden = max(32, round((d_model * mlp_ratio) / 32.0) * 32)
        self.w_gate_up = nn.Linear(d_model, hidden * 2, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)


def _merge_log_space(
    v_a: torch.Tensor,
    log_z_a: torch.Tensor,
    v_b: torch.Tensor,
    log_z_b: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Ark Algorithm 3 log-space Merge primitive.

    Combines normalized value means `(v_a, log_z_a)` and `(v_b, log_z_b)` where
    `v_*` has shape `(..., d_v)` and `log_z_*` has shape `(...)` (with `-inf` for empty state).
    """
    neg_inf_a = torch.isneginf(log_z_a)
    neg_inf_b = torch.isneginf(log_z_b)
    both_empty = neg_inf_a & neg_inf_b

    m = torch.maximum(log_z_a, log_z_b)
    m_safe = torch.where(both_empty, torch.zeros_like(m), m)
    ea = torch.where(neg_inf_a, torch.zeros_like(m), torch.exp(log_z_a - m_safe))
    eb = torch.where(neg_inf_b, torch.zeros_like(m), torch.exp(log_z_b - m_safe))
    denom = (ea + eb).clamp_min(1e-38)

    log_z_out = torch.where(both_empty, torch.full_like(m, float("-inf")), m_safe + torch.log(denom))
    alpha = (ea / denom).unsqueeze(-1)
    beta = (eb / denom).unsqueeze(-1)
    v_out = torch.where(both_empty.unsqueeze(-1), torch.zeros_like(v_a), alpha * v_a + beta * v_b)
    return v_out, log_z_out


class _GroupKVCache:
    """Contiguous preallocated packed KV cache for one KV group `g` (Ark Algorithm 8)."""

    def __init__(self, batch_size: int, head_dim: int, device: torch.device, init_cap: int = 64) -> None:
        self._b = int(batch_size)
        self._dh = int(head_dim)
        self._device = device
        self._cap = max(8, int(init_cap))
        self.num_slots = 0
        self._k = torch.empty((self._b, self._cap, self._dh), device=device, dtype=torch.float32)
        self._v = torch.empty((self._b, self._cap, self._dh), device=device, dtype=torch.float32)
        self._log_f = torch.empty((self._b, self._cap), device=device, dtype=torch.float32)
        self._valid = torch.empty((self._b, self._cap), device=device, dtype=torch.bool)

    def _grow(self) -> None:
        new_cap = self._cap * 2
        new_k = torch.empty((self._b, new_cap, self._dh), device=self._device, dtype=torch.float32)
        new_v = torch.empty((self._b, new_cap, self._dh), device=self._device, dtype=torch.float32)
        new_lf = torch.empty((self._b, new_cap), device=self._device, dtype=torch.float32)
        new_val = torch.empty((self._b, new_cap), device=self._device, dtype=torch.bool)
        n = self.num_slots
        new_k[:, :n] = self._k[:, :n]
        new_v[:, :n] = self._v[:, :n]
        new_lf[:, :n] = self._log_f[:, :n]
        new_val[:, :n] = self._valid[:, :n]
        self._k, self._v, self._log_f, self._valid = new_k, new_v, new_lf, new_val
        self._cap = new_cap

    def append(
        self,
        k_exp: torch.Tensor,
        v: torch.Tensor,
        pos_log_f: torch.Tensor,
        valid: torch.Tensor,
    ) -> None:
        if self.num_slots >= self._cap:
            self._grow()
        idx = self.num_slots
        self._k[:, idx] = k_exp
        self._v[:, idx] = v
        self._log_f[:, idx] = pos_log_f
        self._valid[:, idx] = valid
        self.num_slots += 1

    def packed(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.num_slots
        return self._k[:, :n], self._v[:, :n], self._log_f[:, :n], self._valid[:, :n]


@dataclass
class ArkLayerCache:
    """Per-layer incremental decode state: log-space recurrent state, packed KV, and async FIFOs."""

    v_mean: torch.Tensor  # (B, G, d_h, d_h) fp32
    log_z: torch.Tensor  # (B, G, d_h) fp32, initialized to -inf
    cum_log_f: torch.Tensor  # (B, G) fp32, initialized to 0.0
    kv_groups: list[_GroupKVCache]
    step: int = 0
    routing_seed: int = 0  # Fixes the `random_budget` draws of this episode
    pending_exp_o: collections.deque[torch.Tensor] = field(default_factory=collections.deque)
    pending_exp_logz: collections.deque[torch.Tensor] = field(default_factory=collections.deque)
    pending_mix_out: collections.deque[torch.Tensor] = field(default_factory=collections.deque)

    @classmethod
    def empty(
        cls,
        batch_size: int,
        num_kv_groups: int,
        head_dim: int,
        device: torch.device | str,
        routing_seed: int = 0,
    ) -> ArkLayerCache:
        dev = torch.device(device)
        return cls(
            v_mean=torch.zeros((batch_size, num_kv_groups, head_dim, head_dim), device=dev, dtype=torch.float32),
            log_z=torch.full((batch_size, num_kv_groups, head_dim), float("-inf"), device=dev, dtype=torch.float32),
            cum_log_f=torch.zeros((batch_size, num_kv_groups), device=dev, dtype=torch.float32),
            kv_groups=[_GroupKVCache(batch_size, head_dim, dev) for _ in range(num_kv_groups)],
            step=0,
            routing_seed=int(routing_seed),
        )

    def carried_scalars(self) -> dict[str, int]:
        """Carried memory footprint per sequence (Ark Appendix A.4), including delayed Async-Ark outputs.

        The G cumulative log-forget scalars of the layer are not counted.
        """
        g = self.v_mean.shape[1]
        d = self.v_mean.shape[2]
        recurrent = int(g * (d * d + d))
        retained_entries = sum(grp.num_slots for grp in self.kv_groups)
        kv = int(retained_entries * (2 * d + 1))  # k_exp, v, L(p_n)
        pending = (*self.pending_exp_o, *self.pending_exp_logz, *self.pending_mix_out)
        async_fifo = sum(t.numel() // t.shape[0] for t in pending)
        return {
            "recurrent": recurrent,
            "kv": kv,
            "async_fifo": async_fifo,
            "total": recurrent + kv + async_fifo,
            "retained_entries": retained_entries,
        }


@dataclass
class ArkStackCache:
    """Full multi-layer online decode cache for one episode session."""

    layers: list[ArkLayerCache]
    step: int = 0

    @classmethod
    def empty(
        cls,
        cfg: ArkConfig,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        routing_seed: int = 0,
    ) -> ArkStackCache:
        return cls(
            layers=[
                ArkLayerCache.empty(batch_size, cfg.num_kv_groups, cfg.head_dim, device, routing_seed)
                for _ in range(cfg.num_layers)
            ],
            step=0,
        )

    def carried_scalars(self) -> dict[str, int]:
        stats = [layer.carried_scalars() for layer in self.layers]
        return {
            "recurrent": sum(s["recurrent"] for s in stats),
            "kv": sum(s["kv"] for s in stats),
            "async_fifo": sum(s["async_fifo"] for s in stats),
            "total": sum(s["total"] for s in stats),
            "retained_entries": sum(s["retained_entries"] for s in stats),
            "step": self.step,
        }


class ArkMixer(nn.Module):
    """Single Ark sequence-mixing layer with per-KV-group routing and shared-denominator readout."""

    def __init__(self, cfg: ArkConfig, *, layer_idx: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self._async_shift = cfg.layer_async_shift(self.layer_idx)
        self._async_mode = cfg.async_mode
        d = cfg.d_model
        h = cfg.num_heads
        g = cfg.num_kv_groups
        dh = cfg.head_dim
        kv_dim = g * dh
        r = min(cfg.lora_rank, d)

        # Shared base Q/K/V projections (GQA)
        self.w_q = nn.Linear(d, d, bias=False)
        self.w_k = nn.Linear(d, kv_dim, bias=False)
        self.w_v = nn.Linear(d, kv_dim, bias=False)

        # Linear-branch-only QK-LoRA applied BEFORE QK-RMSNorm (Ark Table 8a)
        self.lora_q_a = nn.Linear(d, r, bias=False)
        self.lora_q_b = nn.Linear(r, d, bias=False)
        self.lora_k_a = nn.Linear(kv_dim, min(r, kv_dim), bias=False)
        self.lora_k_b = nn.Linear(min(r, kv_dim), kv_dim, bias=False)
        nn.init.zeros_(self.lora_q_b.weight)
        nn.init.zeros_(self.lora_k_b.weight)

        # Per-branch QK-RMSNorm
        self.q_norm_exp = _RMSNorm(dh)
        self.k_norm_exp = _RMSNorm(dh)
        self.q_norm_lin = _RMSNorm(dh)
        self.k_norm_lin = _RMSNorm(dh)

        # Shared per-KV-group scalar forget gate f_{t,g} in (0, 1) with multi-scale horizon init
        # (long-horizon episodic KV group ~0.995 + fast local working-memory group ~0.95)
        self.w_f = nn.Linear(d, g, bias=True)
        nn.init.zeros_(self.w_f.weight)
        with torch.no_grad():
            if g > 1:
                self.w_f.bias.copy_(torch.linspace(cfg.init_forget_bias_min, cfg.init_forget_bias, g))
            else:
                self.w_f.bias.fill_(cfg.init_forget_bias_min)

        # Per-KV-group write-time router (supervised solely by L_router, never L_diffusion)
        self.w_r = nn.Linear(d, g, bias=True)
        nn.init.zeros_(self.w_r.bias)

        # Output RMSNorm + Swish gate + output projection (Ark Section 3.3)
        self.o_norm = _RMSNorm(dh)
        self.w_g = nn.Linear(d, d, bias=False)
        self.w_o = nn.Linear(d, d, bias=False)

        self._scale = 1.0 / math.sqrt(dh)
        self._h = h
        self._g = g
        self._dh = dh
        self._hpg = cfg.heads_per_group

    def _project_branches(
        self,
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project input `x (..., D)` into per-branch normalized Q/K, V, and log forget gate."""
        lead = x.shape[:-1]
        q_base_flat = self.w_q(x)
        k_base_flat = self.w_k(x)
        v = self.w_v(x).view(*lead, self._g, self._dh)

        q_base = q_base_flat.view(*lead, self._h, self._dh)
        k_base = k_base_flat.view(*lead, self._g, self._dh)

        # Exponential branch: base Q/K -> QK-RMSNorm
        q_exp = self.q_norm_exp(q_base)
        k_exp = self.k_norm_exp(k_base)

        # Linear branch: QK-LoRA BEFORE QK-RMSNorm, then phi(u) = 1 + elu(u) > 0
        q_lin_pre = q_base + self.lora_q_b(self.lora_q_a(q_base_flat)).view(*lead, self._h, self._dh)
        k_lin_pre = k_base + self.lora_k_b(self.lora_k_a(k_base_flat)).view(*lead, self._g, self._dh)
        q_lin = F.elu(self.q_norm_lin(q_lin_pre).float()) + 1.0
        k_lin = F.elu(self.k_norm_lin(k_lin_pre).float()) + 1.0

        # Shared per-KV-group scalar forget gate: log f_{t,g} = -softplus(...) < 0
        log_f = -F.softplus(self.w_f(x).float())
        return q_exp, k_exp, q_lin, k_lin, v, log_f

    def _resolve_hard_routing(
        self,
        r_prob: torch.Tensor,
        *,
        step_indices: torch.Tensor,
        routing_override: RoutingOverride = None,
        random_seed: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        """Return detached boolean hard routing mask `r_hard` (`True` = retain in KV cache).

        `random_budget` draws from `random_seed` when given, otherwise from the global training RNG.
        """
        if isinstance(routing_override, torch.Tensor):
            mask = routing_override.to(device=r_prob.device, dtype=torch.bool)
            if mask.ndim == r_prob.ndim - 1:
                mask = mask.unsqueeze(-1).expand_as(r_prob)
            return mask.detach()
        if routing_override == "all_kv":
            return torch.ones_like(r_prob, dtype=torch.bool)
        if routing_override == "all_linear":
            return torch.zeros_like(r_prob, dtype=torch.bool)
        if routing_override is not None:
            raise ValueError(f"Unknown routing_override: {routing_override!r}")

        mode = self.cfg.routing_mode
        if mode == "learned":
            return (r_prob > self.cfg.router_threshold).detach()
        if mode == "all_kv":
            return torch.ones_like(r_prob, dtype=torch.bool)
        if mode == "all_linear":
            return torch.zeros_like(r_prob, dtype=torch.bool)
        if mode == "random_budget":
            kv_prob = max(0.0, min(1.0, 1.0 - self.cfg.target_linear_frac))
            if random_seed is None:
                draw = torch.rand_like(r_prob)
            else:
                draw = torch.from_numpy(np.random.default_rng(random_seed).random(r_prob.shape)).to(r_prob.device)
            return (draw < kv_prob).detach()
        if mode == "periodic_budget":
            kv_prob = 1.0 - self.cfg.target_linear_frac
            if kv_prob <= 0.0:
                return torch.zeros_like(r_prob, dtype=torch.bool)
            # Both rules are evenly spaced, retain step 0 and treat all KV groups alike
            if kv_prob <= 0.5:
                keep = (step_indices % round(1.0 / kv_prob)) == 0
            else:
                per_mille = round(kv_prob * 1000)
                keep = (step_indices * per_mille) % 1000 < per_mille
            while keep.ndim < r_prob.ndim:
                keep = keep.unsqueeze(-1)
            return keep.expand_as(r_prob).detach()
        raise ValueError(f"Unknown routing_mode: {mode!r}")

    def _compute_approx_loss(
        self,
        s_exp_det: torch.Tensor,  # (B, H, T, T) fp32 detached
        s_lin_det: torch.Tensor,  # (B, H, T, T) fp32 detached
        r_prob_grad: torch.Tensor,  # (B, T, G) fp32, grad ONLY to w_r
        attn_valid: torch.Tensor,  # (B, 1, T, T) bool
        valid_mask: torch.Tensor,  # (B, T) bool
    ) -> torch.Tensor:
        """Exact Ark Eq. 8 approximation loss over `|Q|` uniformly sampled valid queries."""
        b, h, t_len, _ = s_exp_det.shape
        device = s_exp_det.device
        q_count = max(1, int(self.cfg.num_sampled_queries))

        # Sample |Q| valid query positions per sequence with replacement (unbiased Eq. 8 estimator)
        q_indices = torch.zeros((b, q_count), device=device, dtype=torch.long)
        valid_counts = valid_mask.sum(dim=-1)  # (B,)
        for i in range(b):
            n_val = int(valid_counts[i].item())
            if n_val > 0:
                valid_pos = torch.nonzero(valid_mask[i], as_tuple=False).squeeze(-1)
                draw = torch.randint(0, n_val, (q_count,), device=device)
                q_indices[i] = valid_pos[draw]

        # Gather sampled rows: (B, H, Q, T)
        idx_expand = q_indices[:, None, :, None].expand(b, h, q_count, t_len)
        s_exp_q = torch.gather(s_exp_det, dim=2, index=idx_expand)
        s_lin_q = torch.gather(s_lin_det, dim=2, index=idx_expand)
        m_q = torch.gather(attn_valid.expand(b, 1, t_len, t_len), dim=2, index=idx_expand[:, :1])
        has_any = m_q.any(dim=-1, keepdim=True)

        # Branch-normalized distributions P^exp and P^lin over keys u <= t
        p_exp = torch.where(
            has_any,
            torch.softmax(s_exp_q.masked_fill(~m_q, float("-inf")).masked_fill(~has_any, 0.0), dim=-1),
            torch.zeros_like(s_exp_q),
        )
        p_lin = torch.where(
            has_any,
            torch.softmax(s_lin_q.masked_fill(~m_q, float("-inf")).masked_fill(~has_any, 0.0), dim=-1),
            torch.zeros_like(s_lin_q),
        )

        # Expand soft router scores r_tilde_j: (B, T, G) -> (B, H, 1, T)
        r_h = r_prob_grad.permute(0, 2, 1).repeat_interleave(self._hpg, dim=1).unsqueeze(2)
        unnorm = (r_h * p_exp + (1.0 - r_h) * p_lin) * m_q.to(p_exp.dtype)
        p_tilde = unnorm / unnorm.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        # KL(P^exp || P_tilde) averaged over sequences, sampled queries, and heads
        log_ratio = torch.log(p_exp.clamp_min(1e-12)) - torch.log(p_tilde.clamp_min(1e-12))
        kl = torch.where(p_exp > 0.0, p_exp * log_ratio, torch.zeros_like(p_exp)).sum(dim=-1)  # (B, H, Q)
        seq_active = (valid_counts > 0).to(kl.dtype).view(b, 1, 1)
        denom = (seq_active.sum() * h * q_count).clamp_min(1.0)
        return (kl * seq_active).sum() / denom

    def forward_sequence(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        routing_override: RoutingOverride = None,
        compute_router_aux: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Parallel causal Ark forward over sequence `x (B, T, D)`, exact against `step_decode` outside autocast.

        Returns `(out (B, T, D), aux)` where `aux` contains `r_prob` (grad ONLY into `w_r`),
        `r_hard` (bool), and `approx_loss` (scalar fp32).
        """
        b, t_len, _ = x.shape
        device = x.device
        if valid_mask is None:
            valid_mask = torch.ones((b, t_len), device=device, dtype=torch.bool)

        q_exp, k_exp, q_lin, k_lin, v, log_f = self._project_branches(x)
        # Zero forget decay on padded tokens so padding cannot affect valid positions
        log_f = torch.where(valid_mask.unsqueeze(-1), log_f, torch.zeros_like(log_f))

        # Router receives ONLY detached backbone activations (Ark Section 3.2)
        r_prob_grad = torch.sigmoid(self.w_r(x.detach()).float())  # (B, T, G)
        step_ids = torch.arange(t_len, device=device, dtype=torch.long).unsqueeze(0).expand(b, t_len)
        r_hard = self._resolve_hard_routing(
            r_prob_grad.detach(),
            step_indices=step_ids,
            routing_override=routing_override,
        )

        # Cumulative log-forget L_g(t) and pairwise decay matrix L_g(t) - L_g(j)
        cum_log_f = torch.cumsum(log_f, dim=1)  # (B, T, G) fp32
        decay_g = (cum_log_f[:, :, None, :] - cum_log_f[:, None, :, :]).permute(0, 3, 1, 2)  # (B, G, T, T)
        decay_h = decay_g.repeat_interleave(self._hpg, dim=1)  # (B, H, T, T)

        # Expand GQA tensors to (B, H, T, d_h) in fp32. Autocast still runs the matmuls below in bf16.
        q_exp_h = q_exp.float().permute(0, 2, 1, 3)
        k_exp_h = k_exp.float().permute(0, 2, 1, 3).repeat_interleave(self._hpg, dim=1)
        q_lin_h = q_lin.float().permute(0, 2, 1, 3)
        k_lin_h = k_lin.float().permute(0, 2, 1, 3).repeat_interleave(self._hpg, dim=1)
        v_h = v.float().permute(0, 2, 1, 3).repeat_interleave(self._hpg, dim=1)

        s_exp = torch.matmul(q_exp_h, k_exp_h.transpose(-2, -1)) * self._scale + decay_h
        lin_dot = torch.matmul(q_lin_h, k_lin_h.transpose(-2, -1)).clamp_min(1e-12)
        s_lin = torch.log(lin_dot) + decay_h

        # Causal + valid-key mask
        causal = torch.tril(torch.ones((t_len, t_len), device=device, dtype=torch.bool)).view(1, 1, t_len, t_len)
        attn_valid = causal & valid_mask[:, None, None, :]

        # Joint Ark readout (sync) or Async-Ark branch-split readout (exp branch shifted by n tokens)
        r_key_h = r_hard.permute(0, 2, 1).repeat_interleave(self._hpg, dim=1).unsqueeze(2)  # (B, H, 1, T)
        if self._async_shift > 0 and self._async_mode == "exp_only":
            lin_valid = (~r_key_h) & attn_valid
            lin_has = lin_valid.any(dim=-1, keepdim=True)
            s_lin_m = s_lin.masked_fill(~lin_valid, float("-inf")).masked_fill(~lin_has, 0.0)
            log_z_lin = torch.where(
                lin_has.squeeze(-1),
                torch.logsumexp(s_lin_m, dim=-1),
                torch.full((b, self._h, t_len), float("-inf"), device=device, dtype=torch.float32),
            )
            w_lin = torch.where(lin_has, torch.softmax(s_lin_m, dim=-1), torch.zeros_like(s_lin))
            o_lin = torch.matmul(w_lin, v_h)

            exp_valid = r_key_h & attn_valid
            exp_has = exp_valid.any(dim=-1, keepdim=True)
            s_exp_m = s_exp.masked_fill(~exp_valid, float("-inf")).masked_fill(~exp_has, 0.0)
            log_z_exp = torch.where(
                exp_has.squeeze(-1),
                torch.logsumexp(s_exp_m, dim=-1),
                torch.full((b, self._h, t_len), float("-inf"), device=device, dtype=torch.float32),
            )
            w_exp = torch.where(exp_has, torch.softmax(s_exp_m, dim=-1), torch.zeros_like(s_exp))
            o_exp = torch.matmul(w_exp, v_h)

            n_shift = self._async_shift
            if n_shift < t_len:
                o_exp_used = torch.cat([torch.zeros_like(o_exp[:, :, :n_shift]), o_exp[:, :, :-n_shift]], dim=2)
                log_z_exp_used = torch.cat(
                    [torch.full_like(log_z_exp[:, :, :n_shift], float("-inf")), log_z_exp[:, :, :-n_shift]], dim=2
                )
            else:
                o_exp_used = torch.zeros_like(o_exp)
                log_z_exp_used = torch.full_like(log_z_exp, float("-inf"))
            o_h, _ = _merge_log_space(o_lin, log_z_lin, o_exp_used, log_z_exp_used)
        else:
            s_ark = torch.where(r_key_h, s_exp, s_lin).masked_fill(~attn_valid, float("-inf"))
            has_any = attn_valid.any(dim=-1, keepdim=True)
            weights = torch.where(
                has_any,
                torch.softmax(s_ark.masked_fill(~has_any, 0.0), dim=-1),
                torch.zeros_like(s_ark),
            )
            o_h = torch.matmul(weights, v_h)  # (B, H, T, d_h) fp32
        o = o_h.permute(0, 2, 1, 3).to(x.dtype)  # (B, T, H, d_h)

        # Per-head RMSNorm + Swish output gate + output projection
        o_normed = self.o_norm(o).reshape(b, t_len, self.cfg.d_model)
        out = self.w_o(F.silu(self.w_g(x)) * o_normed)
        out = out * valid_mask.unsqueeze(-1).to(out.dtype)

        if compute_router_aux and self.cfg.routing_mode == "learned" and routing_override is None:
            approx_loss = self._compute_approx_loss(
                s_exp.detach(),
                s_lin.detach(),
                r_prob_grad,
                attn_valid,
                valid_mask,
            )
        else:
            approx_loss = torch.zeros((), device=device, dtype=torch.float32)

        return out, {
            "r_prob": r_prob_grad,
            "r_hard": r_hard,
            "approx_loss": approx_loss,
        }

    def step_decode(
        self,
        x_t: torch.Tensor,
        cache: ArkLayerCache,
        *,
        routing_override: RoutingOverride = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Exact incremental O(1) recurrent + packed-KV online decode for one step `x_t (B, D)`.

        Updates `cache` in-place following Ark Algorithms 3, 7, and 8 and returns `(out_t, info)`.
        """
        b = x_t.shape[0]
        device = x_t.device
        pos = cache.step

        q_exp, k_exp, q_lin, k_lin, v, log_f = self._project_branches(x_t)
        r_prob = torch.sigmoid(self.w_r(x_t.detach()).float())  # (B, G)
        step_ids = torch.full((b,), pos, device=device, dtype=torch.long)
        r_hard = self._resolve_hard_routing(
            r_prob.detach(),
            step_indices=step_ids,
            routing_override=routing_override,
            random_seed=(cache.routing_seed, pos, self.layer_idx),
        )

        # 1. Advance cumulative log-forget and decay recurrent log-mass on full timeline (Alg. 7)
        cache.cum_log_f = cache.cum_log_f + log_f
        cache.log_z = cache.log_z + log_f.unsqueeze(-1)

        # 2. Update recurrent state ONLY where r_hard == False (skip value write when retained)
        k_log = torch.log(k_lin.float().clamp_min(1e-12))  # (B, G, d_h)
        v_f = v.float()  # (B, G, d_h)
        v_new = v_f.unsqueeze(-2).expand(-1, -1, self._dh, -1)  # (B, G, d_h, d_h)
        merged_v, merged_log_z = _merge_log_space(cache.v_mean, cache.log_z, v_new, k_log)
        keep_mask = r_hard.unsqueeze(-1)  # (B, G, 1)
        cache.log_z = torch.where(keep_mask, cache.log_z, merged_log_z)
        cache.v_mean = torch.where(keep_mask.unsqueeze(-1), cache.v_mean, merged_v)

        # 3. Append retained entries to per-KV-group packed KV caches & read out both branches (Alg. 8)
        q_exp_f = q_exp.float().view(b, self._g, self._hpg, self._dh)
        q_lin_f = q_lin.float().view(b, self._g, self._hpg, self._dh)
        k_exp_f = k_exp.float()  # (B, G, d_h)

        o_lin_groups: list[torch.Tensor] = []
        log_z_lin_groups: list[torch.Tensor] = []
        o_exp_groups: list[torch.Tensor] = []
        log_z_exp_groups: list[torch.Tensor] = []
        for g_idx in range(self._g):
            r_g = r_hard[:, g_idx]  # (B,) bool
            grp_cache = cache.kv_groups[g_idx]
            if bool(r_g.any().item()):
                grp_cache.append(
                    k_exp_f[:, g_idx],
                    v_f[:, g_idx],
                    cache.cum_log_f[:, g_idx].clone(),
                    r_g,
                )

            # Linear branch readout in log-space: (B, hpg, d_h)
            log_z_g = cache.log_z[:, g_idx]  # (B, d_h)
            lin_empty = torch.isneginf(log_z_g).all(dim=-1)  # (B,)
            a = torch.log(q_lin_f[:, g_idx].clamp_min(1e-12)) + log_z_g.unsqueeze(1)  # (B, hpg, d_h)
            a_safe = a.masked_fill(lin_empty[:, None, None], 0.0)
            log_z_lin = torch.where(
                lin_empty[:, None],
                torch.full((b, self._hpg), float("-inf"), device=device, dtype=torch.float32),
                torch.logsumexp(a_safe, dim=-1),
            )
            p_d = torch.where(lin_empty[:, None, None], torch.zeros_like(a), torch.softmax(a_safe, dim=-1))
            o_lin = torch.einsum("bhd,bdv->bhv", p_d, cache.v_mean[:, g_idx])  # (B, hpg, d_h)

            # Exponential branch readout over packed KV cache for group g_idx
            if grp_cache.num_slots > 0:
                k_pack, v_pack, lf_pack, val_pack = grp_cache.packed()  # (B, M, d_h), (B, M, d_h), (B, M), (B, M)
                decay_pack = cache.cum_log_f[:, g_idx : g_idx + 1] - lf_pack  # (B, M)
                logits = torch.einsum("bhd,bmd->bhm", q_exp_f[:, g_idx], k_pack) * self._scale + decay_pack.unsqueeze(1)
                exp_valid = val_pack.unsqueeze(1)  # (B, 1, M)
                exp_empty = ~exp_valid.any(dim=-1)  # (B, 1)
                logits_masked = logits.masked_fill(~exp_valid, float("-inf"))
                logits_safe = logits_masked.masked_fill(exp_empty.unsqueeze(-1), 0.0)
                log_z_exp = torch.where(
                    exp_empty.expand(-1, self._hpg),
                    torch.full((b, self._hpg), float("-inf"), device=device, dtype=torch.float32),
                    torch.logsumexp(logits_safe, dim=-1),
                )
                w_kv = torch.where(
                    exp_empty.unsqueeze(-1),
                    torch.zeros_like(logits),
                    torch.softmax(logits_safe, dim=-1),
                )
                o_exp = torch.einsum("bhm,bmv->bhv", w_kv, v_pack)
            else:
                log_z_exp = torch.full((b, self._hpg), float("-inf"), device=device, dtype=torch.float32)
                o_exp = torch.zeros((b, self._hpg, self._dh), device=device, dtype=torch.float32)

            o_lin_groups.append(o_lin)
            log_z_lin_groups.append(log_z_lin)
            o_exp_groups.append(o_exp)
            log_z_exp_groups.append(log_z_exp)

        o_lin_all = torch.cat(o_lin_groups, dim=1)  # (B, H, d_h)
        log_z_lin_all = torch.cat(log_z_lin_groups, dim=1)  # (B, H)
        o_exp_all = torch.cat(o_exp_groups, dim=1)  # (B, H, d_h)
        log_z_exp_all = torch.cat(log_z_exp_groups, dim=1)  # (B, H)

        if self._async_shift > 0 and self._async_mode == "exp_only":
            cache.pending_exp_o.append(o_exp_all)
            cache.pending_exp_logz.append(log_z_exp_all)
            if len(cache.pending_exp_o) > self._async_shift:
                o_exp_used = cache.pending_exp_o.popleft()
                log_z_exp_used = cache.pending_exp_logz.popleft()
            else:
                o_exp_used = torch.zeros_like(o_exp_all)
                log_z_exp_used = torch.full_like(log_z_exp_all, float("-inf"))
        else:
            o_exp_used = o_exp_all
            log_z_exp_used = log_z_exp_all

        # Shared-denominator branch merge (Ark Eq. 12, empty-safe for Async-Ark t < n)
        o_merged, _ = _merge_log_space(o_lin_all, log_z_lin_all, o_exp_used, log_z_exp_used)
        o = o_merged.to(x_t.dtype)  # (B, H, d_h)
        o_normed = self.o_norm(o).reshape(b, self.cfg.d_model)
        out_t = self.w_o(F.silu(self.w_g(x_t)) * o_normed)
        cache.step += 1
        return out_t, {"r_prob": r_prob.detach(), "r_hard": r_hard}


class ArkBlock(nn.Module):
    """Pre-RMSNorm ArkMixer + Pre-RMSNorm SwiGLU residual block (Ark Section 3.3)."""

    def __init__(self, cfg: ArkConfig, *, layer_idx: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        self.layer_idx = int(layer_idx)
        self._async_shift = cfg.layer_async_shift(self.layer_idx)
        self.norm1 = _RMSNorm(cfg.d_model)
        self.mixer = ArkMixer(cfg, layer_idx=self.layer_idx)
        self.norm2 = _RMSNorm(cfg.d_model)
        self.mlp = _SwiGLU(cfg.d_model, cfg.mlp_ratio)

    def forward_sequence(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        routing_override: RoutingOverride = None,
        compute_router_aux: bool = True,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mix_out, aux = self.mixer.forward_sequence(
            self.norm1(x),
            valid_mask,
            routing_override=routing_override,
            compute_router_aux=compute_router_aux,
        )
        if self._async_shift > 0 and self.cfg.async_mode == "full_mixer":
            n_shift = self._async_shift
            if n_shift < mix_out.shape[1]:
                mix_used = torch.cat([torch.zeros_like(mix_out[:, :n_shift]), mix_out[:, :-n_shift]], dim=1)
            else:
                mix_used = torch.zeros_like(mix_out)
            if valid_mask is not None:
                mix_used = mix_used * valid_mask.unsqueeze(-1).to(mix_used.dtype)
        else:
            mix_used = mix_out
        h = x + mix_used
        out = h + self.mlp(self.norm2(h))
        if valid_mask is not None:
            out = out * valid_mask.unsqueeze(-1).to(out.dtype)
        return out, aux

    def step_decode(
        self,
        x_t: torch.Tensor,
        cache: ArkLayerCache,
        *,
        routing_override: RoutingOverride = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        mix_out, info = self.mixer.step_decode(self.norm1(x_t), cache, routing_override=routing_override)
        if self._async_shift > 0 and self.cfg.async_mode == "full_mixer":
            cache.pending_mix_out.append(mix_out)
            if len(cache.pending_mix_out) > self._async_shift:
                mix_used = cache.pending_mix_out.popleft()
            else:
                mix_used = torch.zeros_like(mix_out)
        else:
            mix_used = mix_out
        h = x_t + mix_used
        return h + self.mlp(self.norm2(h)), info


class ArkStack(nn.Module):
    """Multi-layer Ark temporal backbone with pooled budget penalty and online dual weight (Eq. 9)."""

    def __init__(self, cfg: ArkConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or ArkConfig()
        self.blocks = nn.ModuleList([ArkBlock(self.cfg, layer_idx=i) for i in range(self.cfg.num_layers)])
        self.final_norm = _RMSNorm(self.cfg.d_model)

        # Persisted in state_dict so atomic checkpoints resume exact dual state
        self.register_buffer("budget_lambda", torch.tensor(float(self.cfg.budget_lambda_init), dtype=torch.float32))
        self.register_buffer("budget_ema", torch.tensor(0.0, dtype=torch.float32))

    def init_cache(
        self,
        batch_size: int = 1,
        device: torch.device | str | None = None,
        routing_seed: int = 0,
    ) -> ArkStackCache:
        dev = device if device is not None else next(self.parameters()).device
        return ArkStackCache.empty(self.cfg, batch_size=batch_size, device=dev, routing_seed=routing_seed)

    def router_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = []
        for blk in self.blocks:
            params.extend(blk.mixer.w_r.parameters())
        return params

    def forward_sequence(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        routing_override: RoutingOverride = None,
        compute_router_loss: bool = True,
        update_budget_dual: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Run full causal Ark stack on `x (B, T, D)` and compute pooled router objective."""
        b, t_len, _ = x.shape
        device = x.device
        if valid_mask is None:
            valid_mask = torch.ones((b, t_len), device=device, dtype=torch.bool)

        h = x
        r_probs: list[torch.Tensor] = []
        r_hards: list[torch.Tensor] = []
        approx_losses: list[torch.Tensor] = []

        for l_idx, blk in enumerate(self.blocks):
            layer_override = routing_override
            if isinstance(routing_override, torch.Tensor) and routing_override.ndim == 4:
                # Per-layer explicit mask of shape (B, L, T, G)
                layer_override = routing_override[:, l_idx]
            h, aux = blk.forward_sequence(
                h,
                valid_mask,
                routing_override=layer_override,
                compute_router_aux=compute_router_loss,
            )
            r_probs.append(aux["r_prob"])
            r_hards.append(aux["r_hard"])
            approx_losses.append(aux["approx_loss"])

        out = self.final_norm(h)
        out = out * valid_mask.unsqueeze(-1).to(out.dtype)

        # Stack across layers: (B, L, T, G)
        r_prob_all = torch.stack(r_probs, dim=1)
        r_hard_all = torch.stack(r_hards, dim=1)
        valid_f = valid_mask[:, None, :, None].to(torch.float32)  # (B, 1, T, 1)
        valid_denom_b = valid_f.expand_as(r_prob_all).sum(dim=(1, 2, 3)).clamp_min(1.0)  # (B,)

        # Realized linear fraction per sequence pooled across all layers, KV groups, and valid positions
        lin_hard = (~r_hard_all).to(torch.float32)
        realized_lin_b = (lin_hard * valid_f).sum(dim=(1, 2, 3)) / valid_denom_b
        realized_lin_mean = realized_lin_b.mean()

        # Per-layer KV retention fraction for diagnostics
        layer_denom = valid_f.expand(b, 1, t_len, self.cfg.num_kv_groups).sum(dim=(0, 2, 3)).clamp_min(1.0)
        per_layer_kv = (r_hard_all.to(torch.float32) * valid_f).sum(dim=(0, 2, 3)) / layer_denom

        if compute_router_loss and self.cfg.routing_mode == "learned" and routing_override is None:
            approx_loss = torch.stack(approx_losses).mean()
            # Straight-through estimator (Ark Section 3.2): hard indicator forward, (1 - r_tilde) backward
            lin_hard_thr = (r_prob_all <= self.cfg.router_threshold).to(torch.float32)
            lin_soft = 1.0 - r_prob_all
            lin_ste = lin_hard_thr.detach() - lin_soft.detach() + lin_soft
            c_lin_b = (lin_ste * valid_f).sum(dim=(1, 2, 3)) / valid_denom_b
            shortfall_b = F.relu(self.cfg.target_linear_frac - c_lin_b)
            budget_loss = (shortfall_b**2).mean()
            router_loss = self.cfg.approx_loss_weight * approx_loss + float(self.budget_lambda.item()) * budget_loss

            if update_budget_dual and self.training:
                with torch.no_grad():
                    batch_shortfall = float(self.cfg.target_linear_frac - realized_lin_mean.detach().item())
                    d = float(self.cfg.budget_ema_decay)
                    self.budget_ema.mul_(d).add_(batch_shortfall * (1.0 - d))
                    self.budget_lambda.add_(float(self.cfg.budget_lr) * self.budget_ema).clamp_(
                        0.0, float(self.cfg.budget_lambda_max)
                    )
        else:
            approx_loss = torch.zeros((), device=device, dtype=torch.float32)
            budget_loss = torch.zeros((), device=device, dtype=torch.float32)
            router_loss = torch.zeros((), device=device, dtype=torch.float32)

        return out, {
            "router_loss": router_loss,
            "approx_loss": approx_loss.detach(),
            "budget_loss": budget_loss.detach(),
            "realized_linear_frac": realized_lin_mean.detach(),
            "budget_lambda": self.budget_lambda.detach().clone(),
            "per_layer_kv_frac": per_layer_kv.detach(),
            "r_hard": r_hard_all.detach(),
            "r_prob": r_prob_all.detach(),
        }

    def step_decode(
        self,
        x_t: torch.Tensor,
        cache: ArkStackCache,
        *,
        routing_override: RoutingOverride = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Advance multi-layer Ark cache by 1 step on `x_t (B, D)`."""
        h = x_t
        layer_r_hard: list[torch.Tensor] = []
        layer_r_prob: list[torch.Tensor] = []
        for l_idx, blk in enumerate(self.blocks):
            layer_override = routing_override
            if isinstance(routing_override, torch.Tensor) and routing_override.ndim == 3:
                # Per-layer explicit mask of shape (B, L, G)
                layer_override = routing_override[:, l_idx]
            h, info = blk.step_decode(h, cache.layers[l_idx], routing_override=layer_override)
            layer_r_hard.append(info["r_hard"])
            layer_r_prob.append(info["r_prob"])
        out_t = self.final_norm(h)
        cache.step += 1
        r_hard_all = torch.stack(layer_r_hard, dim=1)  # (B, L, G)
        r_prob_all = torch.stack(layer_r_prob, dim=1)  # (B, L, G)
        return out_t, {
            "r_hard": r_hard_all,
            "r_prob": r_prob_all,
            "kv_retained_frac": float(r_hard_all.float().mean().item()),
            "per_layer_kv_frac": r_hard_all.float().mean(dim=(0, 2)).detach().cpu().tolist(),
            "cache_step": cache.step,
        }
