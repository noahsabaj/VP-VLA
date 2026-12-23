"""Pure PyTorch + NumPy JEPA predictors, linear physical readout, paired oracle ceiling,
and test-time failure-mode detector probe (zero sklearn dependency).

Implements arXiv:2611.24778 residual reuse:
    z_hat_cf(a') = z_obs + f_theta(z_t, a') - f_theta(z_t, a)
together with:
- Uncorrected factual baseline: z_hat_base(a') = f_theta(z_t, a')
- 2-fold CV paired counterfactual oracle ceiling: f_psi(z_t, a, z_obs - z_t, a')
- Closed-form Ridge physical readout g_phi(z) -> [ee_xyz, obj_xyz]
- Test-time failure-mode detector (latent-only vs latent+proprio) + selective / soft-gated residual reuse.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .disturbances import READOUT_INDICES

BACKBONE_MODEL_IDS: dict[str, str] = {
    "dinov2_base": "facebook/dinov2-base",
    "siglip2_base": "google/siglip2-base-patch16-224",
}

LATENT_PROBE_FEATURES: tuple[str, ...] = (
    "latent_resid_norm",
    "latent_pred_disp",
    "latent_obs_disp",
    "latent_log_scale_ratio",
    "latent_disp_cos_dissim",
    "action_diff_norm",
    "action_cf_norm",
    "horizon",
)

PROPRIO_PROBE_FEATURES: tuple[str, ...] = (
    "grip_cmd_diff",
    "grip_transition_fac",
    "grip_transition_cf",
    "finger_t",
    "finger_delta_obs",
    "ee_resid_norm",
    "ee_log_scale_ratio",
)

ALL_PROBE_FEATURES: tuple[str, ...] = LATENT_PROBE_FEATURES + PROPRIO_PROBE_FEATURES


def encode_frames_hf(
    rgb_uint8: np.ndarray,
    backbone: str,
    *,
    batch_size: int = 128,
    device: str = "cuda",
) -> np.ndarray:
    """Encode an arbitrary leading-shape `(..., H, W, 3)` uint8 RGB array using a frozen HF vision backbone."""
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModel

    model_id = BACKBONE_MODEL_IDS[backbone]
    lead_shape = rgb_uint8.shape[:-3]
    flat = rgb_uint8.reshape(-1, *rgb_uint8.shape[-3:])
    n = flat.shape[0]

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id)
    model.eval().to(device)
    use_amp = device.startswith("cuda") and torch.cuda.is_available()

    chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            batch_np = flat[start : start + batch_size]
            imgs = [Image.fromarray(arr) for arr in batch_np]
            inputs = processor(images=imgs, return_tensors="pt")
            pv = inputs["pixel_values"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                if backbone == "dinov2_base":
                    out = model(pixel_values=pv)
                    h = out.last_hidden_state.float()
                    cls_tok = F.normalize(h[:, 0], dim=-1)
                    patch_mean = F.normalize(h[:, 1:].mean(dim=1), dim=-1)
                    feat = torch.cat([cls_tok, patch_mean], dim=-1)
                elif backbone == "siglip2_base":
                    if hasattr(model, "vision_model"):
                        vout = model.vision_model(pixel_values=pv)
                        if getattr(vout, "pooler_output", None) is not None:
                            feat = vout.pooler_output.float()
                        else:
                            feat = vout.last_hidden_state.float().mean(dim=1)
                    else:
                        out = model(pixel_values=pv)
                        if getattr(out, "pooler_output", None) is not None:
                            feat = out.pooler_output.float()
                        else:
                            feat = out.last_hidden_state.float().mean(dim=1)
                    feat = F.normalize(feat, dim=-1)
                else:
                    raise ValueError(f"Unsupported backbone: {backbone!r}")
            chunks.append(feat.cpu().numpy().astype(np.float32))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    emb = np.concatenate(chunks, axis=0)
    return emb.reshape(*lead_shape, emb.shape[-1])


# ---------------------------------------------------------------------------
# Pure NumPy metrics & linear readouts
# ---------------------------------------------------------------------------


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Multivariate R^2 = 1 - SSE / SST (variance-weighted across dimensions)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim == 1:
        yt = yt[:, None]
        yp = yp[:, None]
    sse = float(np.sum((yt - yp) ** 2))
    sst = float(np.sum((yt - yt.mean(axis=0, keepdims=True)) ** 2))
    if sst < 1e-12:
        return 0.0
    return float(1.0 - sse / sst)


def delta_r2_score(y_t: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Multivariate R^2 on displacements (y_{t+h} - y_t), preventing trivial identity inflation at small h."""
    return r2_score(np.asarray(y_true) - np.asarray(y_t), np.asarray(y_pred) - np.asarray(y_t))


def auroc_score(y_true_bin: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U with tie averaging); returns 0.5 if single-class."""
    y = np.asarray(y_true_bin, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0  # 1-indexed
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[y == 1]))
    u = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return float(u / (n_pos * n_neg))


def auprc_score(y_true_bin: np.ndarray, scores: np.ndarray) -> float:
    """Average precision with one threshold per distinct score; returns 0.0 if there are no positives."""
    y = np.asarray(y_true_bin, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-s, kind="mergesort")
    last_of_tie = np.append(np.flatnonzero(np.diff(s[order])), len(s) - 1)
    tp = np.cumsum(y[order] == 1)[last_of_tie]
    prec = tp / (last_of_tie + 1.0)
    return float(np.sum(prec * np.diff(tp, prepend=0)) / n_pos)


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, eps: float = 1e-6) -> Standardizer:
        arr = np.asarray(x, dtype=np.float64)
        mean = arr.mean(axis=0).astype(np.float32)
        std = np.maximum(arr.std(axis=0), eps).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def inverse(self, x_norm: np.ndarray) -> np.ndarray:
        return (np.asarray(x_norm, dtype=np.float32) * self.std + self.mean).astype(np.float32)


@dataclass
class RidgeReadout:
    """Closed-form Ridge linear readout g_phi(z) = z @ W + b (commutes exactly with residual reuse!)."""

    weight: np.ndarray  # (D_z, D_y) float64
    bias: np.ndarray  # (D_y,) float64
    best_alpha: float
    val_r2: float

    @classmethod
    def fit(
        cls,
        z_train: np.ndarray,
        y_train: np.ndarray,
        z_val: np.ndarray,
        y_val: np.ndarray,
        alphas: tuple[float, ...] = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0),
    ) -> RidgeReadout:
        zt = np.asarray(z_train, dtype=np.float64)
        yt = np.asarray(y_train, dtype=np.float64)
        zv = np.asarray(z_val, dtype=np.float64)
        yv = np.asarray(y_val, dtype=np.float64)

        z_mean = zt.mean(axis=0)
        y_mean = yt.mean(axis=0)
        zc = zt - z_mean
        yc = yt - y_mean
        d = zc.shape[1]
        ztz = zc.T @ zc
        zty = zc.T @ yc
        eye = np.eye(d, dtype=np.float64)

        best_r2 = -1e9
        best_w = np.zeros((d, yt.shape[1]), dtype=np.float64)
        best_b = y_mean.copy()
        best_a = alphas[0]

        for alpha in alphas:
            w = np.linalg.solve(ztz + float(alpha) * eye, zty)
            b = y_mean - z_mean @ w
            pred_v = zv @ w + b
            score = r2_score(yv, pred_v)
            if score > best_r2:
                best_r2 = score
                best_w = w
                best_b = b
                best_a = float(alpha)

        return cls(weight=best_w, bias=best_b, best_alpha=best_a, val_r2=float(best_r2))

    def predict(self, z: np.ndarray) -> np.ndarray:
        arr = np.asarray(z, dtype=np.float64)
        return (arr @ self.weight + self.bias).astype(np.float32)


# ---------------------------------------------------------------------------
# Residual MLP World Model & Paired Oracle Ceiling (PyTorch)
# ---------------------------------------------------------------------------


class ResidualMLP(nn.Module):
    """Lightweight 3-layer LayerNorm + GELU residual MLP predicting normalized delta z."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 512, dropout: float = 0.05) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.block1 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.block2 = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
        )
        self.head = nn.Linear(hidden, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = F.gelu(h + self.block1(h))
        h = F.gelu(h + self.block2(h))
        return self.head(h)


class FactualJEPAPredictor:
    """Factual world model f_theta(z_t, a_{t:t+h}) = z_t + Delta_theta(z_t, a_{t:t+h}).

    Trained STRICTLY on unpaired factual transitions. Supports zero-shot residual reuse:
        predict_counterfactual(z_t, a_fac, z_obs, a_cf) = z_obs + f(z_t, a_cf) - f(z_t, a_fac)
    """

    def __init__(
        self,
        *,
        hidden: int = 512,
        epochs: int = 60,
        batch_size: int = 256,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        dropout: float = 0.05,
        device: str = "cpu",
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.device = device
        self.seed = seed

        self.z_scaler: Standardizer | None = None
        self.a_scaler: Standardizer | None = None
        self.dz_scaler: Standardizer | None = None
        self.net: ResidualMLP | None = None
        self.best_val_loss: float = float("inf")

    def fit(
        self,
        z_t_train: np.ndarray,
        a_train: np.ndarray,
        z_next_train: np.ndarray,
        z_t_val: np.ndarray,
        a_val: np.ndarray,
        z_next_val: np.ndarray,
    ) -> dict[str, float]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        a_tr = a_train.reshape(len(a_train), -1)
        a_va = a_val.reshape(len(a_val), -1)
        dz_tr = z_next_train - z_t_train
        dz_va = z_next_val - z_t_val

        self.z_scaler = Standardizer.fit(z_t_train)
        self.a_scaler = Standardizer.fit(a_tr)
        self.dz_scaler = Standardizer.fit(dz_tr)

        x_tr = np.concatenate([self.z_scaler.transform(z_t_train), self.a_scaler.transform(a_tr)], axis=-1)
        y_tr = self.dz_scaler.transform(dz_tr)
        x_va = np.concatenate([self.z_scaler.transform(z_t_val), self.a_scaler.transform(a_va)], axis=-1)
        y_va = self.dz_scaler.transform(dz_va)

        net = ResidualMLP(x_tr.shape[1], y_tr.shape[1], hidden=self.hidden, dropout=self.dropout).to(self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))

        xt_t = torch.from_numpy(x_tr).to(self.device)
        yt_t = torch.from_numpy(y_tr).to(self.device)
        xv_t = torch.from_numpy(x_va).to(self.device)
        yv_t = torch.from_numpy(y_va).to(self.device)

        best_state: dict[str, torch.Tensor] | None = None
        best_val = float("inf")
        n = len(xt_t)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(self.seed)

        for _ in range(self.epochs):
            net.train()
            perm = torch.randperm(n, generator=gen, device=self.device)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                pred = net(xt_t[idx])
                loss = F.mse_loss(pred, yt_t[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

            net.eval()
            with torch.inference_mode():
                val_loss = float(F.mse_loss(net(xv_t), yv_t).item())
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

        if best_state is not None:
            net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        net.eval()
        self.net = net
        self.best_val_loss = best_val

        val_pred = self.predict(z_t_val, a_val)
        return {
            "best_val_norm_mse": float(best_val),
            "val_latent_r2": r2_score(z_next_val, val_pred),
            "val_latent_delta_r2": delta_r2_score(z_t_val, z_next_val, val_pred),
        }

    def predict(self, z_t: np.ndarray, a_seq: np.ndarray) -> np.ndarray:
        assert self.net is not None
        assert self.z_scaler is not None and self.a_scaler is not None and self.dz_scaler is not None
        a_flat = a_seq.reshape(len(a_seq), -1)
        x = np.concatenate([self.z_scaler.transform(z_t), self.a_scaler.transform(a_flat)], axis=-1)
        self.net.eval()
        outs: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(x), 1024):
                xb = torch.from_numpy(x[start : start + 1024]).to(self.device)
                outs.append(self.net(xb).cpu().numpy())
        dz = self.dz_scaler.inverse(np.concatenate(outs, axis=0))
        return (np.asarray(z_t, dtype=np.float32) + dz).astype(np.float32)

    def predict_counterfactual(
        self,
        z_t: np.ndarray,
        a_fac: np.ndarray,
        z_obs: np.ndarray,
        a_cf: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(z_cf_pred, z_fac_pred, z_base_cf_pred)` using residual reuse."""
        z_fac_pred = self.predict(z_t, a_fac)
        z_base_cf_pred = self.predict(z_t, a_cf)
        residual = np.asarray(z_obs, dtype=np.float32) - z_fac_pred
        z_cf_pred = (z_base_cf_pred + residual).astype(np.float32)
        return z_cf_pred, z_fac_pred, z_base_cf_pred


def crossval_paired_oracle(
    z_t: np.ndarray,
    a_fac: np.ndarray,
    z_obs: np.ndarray,
    a_cf: np.ndarray,
    z_cf_true: np.ndarray,
    *,
    z_fac_pred: np.ndarray | None = None,
    z_base_cf_pred: np.ndarray | None = None,
    folds: int = 2,
    hidden: int = 256,
    epochs: int = 50,
    batch_size: int = 128,
    device: str = "cpu",
    seed: int = 7,
) -> np.ndarray:
    """2-fold CV paired counterfactual upper-bound oracle correcting `z_base_cf_pred` via abduction.

    Starting from the pretrained factual prediction `z_base_cf_pred` avoids small-sample starvation on
    high-dimensional visual embeddings and lets the oracle explicitly infer multiplicative gains (from
    the ratio of observed vs predicted factual displacements) as well as contact-conditioned corrections.
    """
    n = len(z_t)
    preds = np.zeros_like(z_cf_true, dtype=np.float32)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    fold_ids = np.zeros(n, dtype=np.int64)
    for k, idx in enumerate(np.array_split(perm, folds)):
        fold_ids[idx] = k

    base_cf = z_t.astype(np.float32) if z_base_cf_pred is None else z_base_cf_pred.astype(np.float32)
    fac_p = z_t.astype(np.float32) if z_fac_pred is None else z_fac_pred.astype(np.float32)

    af = a_fac.reshape(n, -1).astype(np.float32)
    ac = a_cf.reshape(n, -1).astype(np.float32)
    resid_fac = (z_obs - fac_p).astype(np.float32)
    dz_obs = (z_obs - z_t).astype(np.float32)
    dz_fac = (fac_p - z_t).astype(np.float32)
    dz_base_cf = (base_cf - z_t).astype(np.float32)

    # Explicit scalar multiplicative-gain & alignment summaries help the oracle recover alpha even on few pairs.
    obs_norm = np.linalg.norm(dz_obs, axis=-1, keepdims=True)
    fac_norm = np.linalg.norm(dz_fac, axis=-1, keepdims=True)
    scale_ratio = np.clip((obs_norm + 1e-4) / (fac_norm + 1e-4), 0.1, 5.0).astype(np.float32)
    scaled_cf = ((scale_ratio - 1.0) * dz_base_cf).astype(np.float32)

    target_corr = (z_cf_true - base_cf).astype(np.float32)
    feats_all = np.concatenate([resid_fac, scaled_cf, dz_obs, dz_base_cf, scale_ratio, af, ac], axis=-1)

    for f in range(folds):
        tr = fold_ids != f
        te = fold_ids == f
        x_sc = Standardizer.fit(feats_all[tr])
        y_sc = Standardizer.fit(target_corr[tr])

        x_tr = torch.from_numpy(x_sc.transform(feats_all[tr])).to(device)
        y_tr = torch.from_numpy(y_sc.transform(target_corr[tr])).to(device)
        x_te = torch.from_numpy(x_sc.transform(feats_all[te])).to(device)

        torch.manual_seed(seed + f)
        net = ResidualMLP(x_tr.shape[1], y_tr.shape[1], hidden=hidden, dropout=0.15).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + f)

        for _ in range(epochs):
            net.train()
            p = torch.randperm(len(x_tr), generator=gen, device=device)
            for s in range(0, len(x_tr), batch_size):
                idx = p[s : s + batch_size]
                loss = F.mse_loss(net(x_tr[idx]), y_tr[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                opt.step()
            sched.step()

        net.eval()
        with torch.inference_mode():
            pred_corr = y_sc.inverse(net(x_te).cpu().numpy())
        preds[te] = base_cf[te] + pred_corr

    return preds


# ---------------------------------------------------------------------------
# Failure-Mode Detector Probe (pure PyTorch L-BFGS logistic regression)
# ---------------------------------------------------------------------------


def extract_failure_probe_features(
    *,
    z_t: np.ndarray,
    a_fac: np.ndarray,
    z_obs: np.ndarray,
    a_cf: np.ndarray,
    z_pred_fac: np.ndarray,
    state_t: np.ndarray,
    state_obs: np.ndarray,
    ee_pred_fac: np.ndarray,
    horizon: int | np.ndarray,
) -> np.ndarray:
    """Compute 15 observable test-time diagnostic features (8 latent-only + 7 proprio/contact).

    Every feature is strictly causal / observable BEFORE observing the counterfactual outcome `z_cf*`!
    """
    n = len(z_t)
    eps = 1e-6

    dz_pred = z_pred_fac.astype(np.float64) - z_t.astype(np.float64)
    dz_obs = z_obs.astype(np.float64) - z_t.astype(np.float64)
    resid = z_obs.astype(np.float64) - z_pred_fac.astype(np.float64)

    latent_resid_norm = np.linalg.norm(resid, axis=-1)
    latent_pred_disp = np.linalg.norm(dz_pred, axis=-1)
    latent_obs_disp = np.linalg.norm(dz_obs, axis=-1)
    latent_log_scale_ratio = np.abs(np.log((latent_obs_disp + 1e-3) / (latent_pred_disp + 1e-3)))

    dot = np.sum(dz_obs * dz_pred, axis=-1)
    cos = dot / (latent_obs_disp * latent_pred_disp + eps)
    latent_disp_cos_dissim = 1.0 - np.clip(cos, -1.0, 1.0)

    af = a_fac.reshape(n, -1).astype(np.float64)
    ac = a_cf.reshape(n, -1).astype(np.float64)
    action_diff_norm = np.linalg.norm(ac - af, axis=-1)
    action_cf_norm = np.linalg.norm(ac, axis=-1)

    if np.ndim(horizon) == 0:
        h_arr = np.full(n, float(horizon), dtype=np.float64)
    else:
        h_arr = np.asarray(horizon, dtype=np.float64).reshape(n)

    # Proprioceptive & gripper-transition cues (no privileged simulator labels required).
    a_fac_g = a_fac[..., 6].astype(np.float64)
    a_cf_g = a_cf[..., 6].astype(np.float64)
    grip_cmd_diff = np.mean(np.abs(a_cf_g - a_fac_g), axis=-1)
    grip_transition_fac = np.std(a_fac_g, axis=-1)
    grip_transition_cf = np.std(a_cf_g, axis=-1)

    finger_t = state_t[:, 7].astype(np.float64)
    finger_delta_obs = np.abs(state_obs[:, 7].astype(np.float64) - finger_t)

    ee_t = state_t[:, :3].astype(np.float64)
    ee_obs = state_obs[:, :3].astype(np.float64)
    ee_p = ee_pred_fac[:, :3].astype(np.float64)
    ee_resid_norm = np.linalg.norm(ee_obs - ee_p, axis=-1)
    ee_obs_disp = np.linalg.norm(ee_obs - ee_t, axis=-1)
    ee_pred_disp = np.linalg.norm(ee_p - ee_t, axis=-1)
    ee_log_scale_ratio = np.abs(np.log((ee_obs_disp + 5e-3) / (ee_pred_disp + 5e-3)))

    return np.column_stack(
        [
            latent_resid_norm,
            latent_pred_disp,
            latent_obs_disp,
            latent_log_scale_ratio,
            latent_disp_cos_dissim,
            action_diff_norm,
            action_cf_norm,
            h_arr,
            grip_cmd_diff,
            grip_transition_fac,
            grip_transition_cf,
            finger_t,
            finger_delta_obs,
            ee_resid_norm,
            ee_log_scale_ratio,
        ]
    ).astype(np.float32)


@dataclass
class LogisticGate:
    """Calibrated L2-regularized logistic regression classifier in pure PyTorch/NumPy."""

    scaler: Standardizer
    weight: np.ndarray  # (D,)
    bias: float

    @classmethod
    def fit(cls, x: np.ndarray, y_bin: np.ndarray, *, l2: float = 1.0, max_iter: int = 80) -> LogisticGate:
        scaler = Standardizer.fit(x)
        xn = torch.from_numpy(scaler.transform(x)).double()
        yt = torch.from_numpy(np.asarray(y_bin, dtype=np.float64).ravel())
        d = xn.shape[1]
        pos_rate = float(yt.mean().item())
        if pos_rate <= 1e-6 or pos_rate >= 1.0 - 1e-6:
            b0 = float(np.log(np.clip(pos_rate, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - pos_rate, 1e-4, 1.0 - 1e-4)))
            return cls(scaler=scaler, weight=np.zeros(d, dtype=np.float64), bias=b0)

        w = torch.zeros(d, dtype=torch.float64, requires_grad=True)
        b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([w, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
        n = float(len(yt))

        def closure() -> torch.Tensor:
            opt.zero_grad()
            logits = xn @ w + b
            loss = F.binary_cross_entropy_with_logits(logits, yt) + 0.5 * (l2 / n) * torch.sum(w * w)
            loss.backward()
            return loss

        opt.step(closure)
        return cls(scaler=scaler, weight=w.detach().numpy().copy(), bias=float(b.detach().item()))

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        xn = self.scaler.transform(x).astype(np.float64)
        logits = np.clip(xn @ self.weight + self.bias, -40.0, 40.0)
        return (1.0 / (1.0 + np.exp(-logits))).astype(np.float64)


def crossval_logistic_probe(
    x: np.ndarray,
    y_bin: np.ndarray,
    *,
    folds: int = 5,
    l2: float = 1.0,
    seed: int = 42,
    groups: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Run k-fold CV for LogisticGate; returns `(oof_probs, auroc, auprc)`.

    Folds are stratified by label. With `groups`, all rows of a group share a fold instead, and label
    rates vary between folds because rows of one group can have different labels.
    """
    y = np.asarray(y_bin, dtype=np.int64).ravel()
    n = len(y)
    rng = np.random.default_rng(seed)
    fold_ids = np.zeros(n, dtype=np.int64)
    if groups is None:
        pos_idx = rng.permutation(np.where(y == 1)[0])
        neg_idx = rng.permutation(np.where(y == 0)[0])
        for k, sl in enumerate(np.array_split(pos_idx, folds)):
            fold_ids[sl] = k
        for k, sl in enumerate(np.array_split(neg_idx, folds)):
            fold_ids[sl] = k
    else:
        for k, members in enumerate(np.array_split(rng.permutation(np.unique(groups)), folds)):
            fold_ids[np.isin(groups, members)] = k

    oof = np.full(n, 0.5, dtype=np.float64)
    for f in range(folds):
        tr = fold_ids != f
        te = fold_ids == f
        if not np.any(te):
            continue
        clf = LogisticGate.fit(x[tr], y[tr], l2=l2)
        oof[te] = clf.predict_proba(x[te])
    return oof, auroc_score(y, oof), auprc_score(y, oof)


def evaluate_failure_probe(
    features: np.ndarray,
    *,
    y_t: np.ndarray,
    y_true: np.ndarray,
    y_base: np.ndarray,
    y_cf: np.ndarray,
    regimes: np.ndarray,
    groups: np.ndarray | None = None,
    catastrophic_err_m: float = 0.03,
) -> dict[str, Any]:
    """Evaluate single-feature AUROCs, 5-fold CV latent vs full probes, and selective/hybrid R^2.

    Pass `groups` when several rows share an anchor, so no anchor is in both training and test folds.
    """
    err_base = np.linalg.norm(y_true - y_base, axis=-1)
    err_cf = np.linalg.norm(y_true - y_cf, axis=-1)

    reuse_hurts = (err_cf > err_base).astype(np.int64)
    catastrophic = (err_cf > catastrophic_err_m).astype(np.int64)

    # Raw signed AUROCs. A value below 0.5 means that the feature points the other way.
    single_feat: dict[str, dict[str, float]] = {}
    for j, name in enumerate(ALL_PROBE_FEATURES):
        col = features[:, j]
        single_feat[name] = {
            "auroc_reuse_hurts": round(auroc_score(reuse_hurts, col), 4),
            "auroc_catastrophic": round(auroc_score(catastrophic, col), 4),
        }

    n_lat = len(LATENT_PROBE_FEATURES)
    x_lat = features[:, :n_lat]
    x_full = features

    oof_hurt_lat, auc_hurt_lat, ap_hurt_lat = crossval_logistic_probe(x_lat, reuse_hurts, groups=groups)
    oof_hurt_full, auc_hurt_full, ap_hurt_full = crossval_logistic_probe(x_full, reuse_hurts, groups=groups)
    _oof_cat_lat, auc_cat_lat, ap_cat_lat = crossval_logistic_probe(x_lat, catastrophic, groups=groups)
    _oof_cat_full, auc_cat_full, ap_cat_full = crossval_logistic_probe(x_full, catastrophic, groups=groups)

    # Selective abstention & 100%-coverage hybrid fallback curves using OOF `p_hurt` (full probe).
    coverages = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
    selective_curve: list[dict[str, float]] = []
    for cov in coverages:
        k_keep = max(10, round(cov * len(y_true)))
        keep_idx = np.argsort(oof_hurt_full)[:k_keep]
        sel_r2 = r2_score(y_true[keep_idx], y_cf[keep_idx])
        sel_dr2 = delta_r2_score(y_t[keep_idx], y_true[keep_idx], y_cf[keep_idx])
        # Hybrid fallback: use residual reuse on kept safest `cov`, fall back to factual baseline on rest.
        y_hyb = y_base.copy()
        y_hyb[keep_idx] = y_cf[keep_idx]
        hyb_r2 = r2_score(y_true, y_hyb)
        hyb_dr2 = delta_r2_score(y_t, y_true, y_hyb)
        selective_curve.append(
            {
                "coverage": cov,
                "selective_r2": round(sel_r2, 4),
                "selective_delta_r2": round(sel_dr2, 4),
                "hybrid_fallback_r2": round(hyb_r2, 4),
                "hybrid_fallback_delta_r2": round(hyb_dr2, 4),
            }
        )

    # Soft-gated residual reuse: y_soft = y_base + (1 - p_hurt) * (y_cf - y_base)
    w_soft = (1.0 - oof_hurt_full)[:, None]
    y_soft = y_base + w_soft * (y_cf - y_base)
    w_soft_lat = (1.0 - oof_hurt_lat)[:, None]
    y_soft_lat = y_base + w_soft_lat * (y_cf - y_base)

    # Per-regime breakdown of failure rate & soft-gated lift.
    per_regime: dict[str, dict[str, float]] = {}
    for r_id in sorted(set(int(r) for r in regimes)):
        m = regimes == r_id
        per_regime[str(r_id)] = {
            "reuse_hurts_rate": round(float(reuse_hurts[m].mean()), 4),
            "catastrophic_rate": round(float(catastrophic[m].mean()), 4),
            "mean_p_hurt_full": round(float(oof_hurt_full[m].mean()), 4),
            "base_delta_r2": round(delta_r2_score(y_t[m], y_true[m], y_base[m]), 4),
            "cf_delta_r2": round(delta_r2_score(y_t[m], y_true[m], y_cf[m]), 4),
            "soft_gated_delta_r2": round(delta_r2_score(y_t[m], y_true[m], y_soft[m]), 4),
        }

    return {
        "n_samples": len(y_true),
        "reuse_hurts_prevalence": round(float(reuse_hurts.mean()), 4),
        "catastrophic_prevalence": round(float(catastrophic.mean()), 4),
        "catastrophic_threshold_m": float(catastrophic_err_m),
        "latent_only_probe": {
            "auroc_reuse_hurts": round(auc_hurt_lat, 4),
            "auprc_reuse_hurts": round(ap_hurt_lat, 4),
            "auroc_catastrophic": round(auc_cat_lat, 4),
            "auprc_catastrophic": round(ap_cat_lat, 4),
            "soft_gated_r2": round(r2_score(y_true, y_soft_lat), 4),
            "soft_gated_delta_r2": round(delta_r2_score(y_t, y_true, y_soft_lat), 4),
        },
        "full_probe": {
            "auroc_reuse_hurts": round(auc_hurt_full, 4),
            "auprc_reuse_hurts": round(ap_hurt_full, 4),
            "auroc_catastrophic": round(auc_cat_full, 4),
            "auprc_catastrophic": round(ap_cat_full, 4),
            "soft_gated_r2": round(r2_score(y_true, y_soft), 4),
            "soft_gated_delta_r2": round(delta_r2_score(y_t, y_true, y_soft), 4),
        },
        "overall_base_delta_r2": round(delta_r2_score(y_t, y_true, y_base), 4),
        "overall_cf_delta_r2": round(delta_r2_score(y_t, y_true, y_cf), 4),
        "single_feature_auroc": single_feat,
        "selective_curve": selective_curve,
        "per_regime_id": per_regime,
    }


def extract_readout(state: np.ndarray) -> np.ndarray:
    """Slice 6-D physical readout `[ee_xyz, obj_xyz]` from 17-D state arrays."""
    idx = np.array(READOUT_INDICES, dtype=np.int64)
    return np.asarray(state[..., idx], dtype=np.float32)
