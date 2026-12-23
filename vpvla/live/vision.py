"""Pluggable frozen pretrained vision encoders and trainable SpatialPatchAdapter.

Supports:
- `levjepa`: `galilai-group/LeVJEPA-1.5-Large` (ViT-L/16, 303M, block-causal 3D RoPE).
  Follows Liu et al. (arXiv:2612.06223v1, Appendix G.2): feeds 2 frames `[t-4, t]` at 224x224
  and extracts the current frame's penultimate 14x14 patch tokens plus the final `[CLS]` token.
- `dinov2`: `facebook/dinov2-base` (ViT-B/14, 86M, 16x16 dense patches + `[CLS]`).
- `siglip2`: `google/siglip2-base-patch16-224` (ViT-B/16, 86M, 14x14 patches + MAP pooler).
- `mock_vit` / `mock_levjepa`: lightweight deterministic frozen patchifiers for offline unit tests.

Because the ViT backbone stays frozen, `LiveLearnerEngine` keeps a single shared extractor and
caches compact `(1 + H_p * W_p, D)` fp16 token maps per step in `LiveReplayBuffer`, allowing
`SpatialPatchAdapter`, `ArkStack` and the Fourier-conditioned residual MLP denoiser to train at
high throughput without backpropagating through the ViT.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import BACKBONE_BLOCKS, SpatialSoftmax, group_norm

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class FrozenBackboneSpec:
    """Static metadata describing one frozen ViT patch backbone."""

    name: str
    default_model_id: str
    img_size: int
    grid_h: int
    grid_w: int
    feature_dim: int
    temporal_stride: int  # >0 -> feed 2-frame clip [t - stride, t]; 0 -> single frame
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    revision: str | None = None  # Hub commit of `default_model_id`. None loads its current main branch.

    @property
    def num_patches(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def num_tokens(self) -> int:
        return 1 + self.num_patches


FROZEN_BACKBONE_SPECS: dict[str, FrozenBackboneSpec] = {
    "levjepa": FrozenBackboneSpec(
        name="levjepa",
        default_model_id="galilai-group/LeVJEPA-1.5-Large",
        img_size=224,
        grid_h=14,
        grid_w=14,
        feature_dim=1024,
        temporal_stride=4,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    ),
    "dinov2": FrozenBackboneSpec(
        name="dinov2",
        default_model_id="facebook/dinov2-base",
        img_size=224,
        grid_h=16,
        grid_w=16,
        feature_dim=768,
        temporal_stride=0,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    ),
    "siglip2": FrozenBackboneSpec(
        name="siglip2",
        default_model_id="google/siglip2-base-patch16-224",
        img_size=224,
        grid_h=14,
        grid_w=14,
        feature_dim=768,
        temporal_stride=0,
        mean=SIGLIP_MEAN,
        std=SIGLIP_STD,
    ),
    "mock_vit": FrozenBackboneSpec(
        name="mock_vit",
        default_model_id="mock://vit",
        img_size=32,
        grid_h=8,
        grid_w=8,
        feature_dim=64,
        temporal_stride=0,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    ),
    "mock_levjepa": FrozenBackboneSpec(
        name="mock_levjepa",
        default_model_id="mock://levjepa",
        img_size=32,
        grid_h=8,
        grid_w=8,
        feature_dim=64,
        temporal_stride=4,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    ),
}

ALL_BACKBONES: tuple[str, ...] = (*BACKBONE_BLOCKS, *FROZEN_BACKBONE_SPECS)


def is_frozen_backbone(backbone: str) -> bool:
    """Return True iff `backbone` uses a frozen pretrained (or mock) patch extractor."""
    return backbone in FROZEN_BACKBONE_SPECS


def get_frozen_backbone_spec(backbone: str) -> FrozenBackboneSpec:
    if backbone not in FROZEN_BACKBONE_SPECS:
        raise ValueError(f"Unknown frozen backbone {backbone!r}; valid: {sorted(FROZEN_BACKBONE_SPECS)}")
    return FROZEN_BACKBONE_SPECS[backbone]


class _MockPatchBackbone(nn.Module):
    """Deterministic lightweight patchifier for fast offline CPU unit tests."""

    def __init__(self, spec: FrozenBackboneSpec) -> None:
        super().__init__()
        self.spec = spec
        patch = spec.img_size // spec.grid_h
        gen = torch.Generator().manual_seed(1337 if spec.temporal_stride == 0 else 2026)
        in_ch = 6 if spec.temporal_stride > 0 else 3
        self.conv = nn.Conv2d(in_ch, spec.feature_dim, kernel_size=patch, stride=patch, bias=True)
        with torch.no_grad():
            self.conv.weight.normal_(0.0, 0.2, generator=gen)
            self.conv.bias.zero_()

    def forward(self, cur: torch.Tensor, prev: torch.Tensor | None = None) -> torch.Tensor:
        if self.spec.temporal_stride > 0:
            p = cur if prev is None else prev
            x = torch.cat([p, cur], dim=1)
        else:
            x = cur
        grid = self.conv(x)  # (B, D, H_p, W_p)
        patches = grid.flatten(2).transpose(1, 2)  # (B, H_p*W_p, D)
        cls_tok = patches.mean(dim=1, keepdim=True)
        return torch.cat([cls_tok, patches], dim=1)


class FrozenVisionExtractor(nn.Module):
    """Shared frozen pretrained ViT extractor outputting `(B, 1 + H_p*W_p, D)` fp16 token maps."""

    def __init__(
        self,
        backbone: str,
        *,
        model_id: str | None = None,
        device: torch.device | str = "cpu",
        use_bf16: bool = True,
    ) -> None:
        super().__init__()
        spec = get_frozen_backbone_spec(backbone)
        self.spec = spec
        self.backbone_name = backbone
        self.model_id = model_id or spec.default_model_id
        self.device = torch.device(device)
        self.temporal_stride = int(spec.temporal_stride)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda")
        self._amp_dtype = torch.bfloat16 if self.use_bf16 else torch.float32

        self.register_buffer(
            "_mean",
            torch.tensor(spec.mean, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_std",
            torch.tensor(spec.std, dtype=torch.float32, device=self.device).view(1, 3, 1, 1),
            persistent=False,
        )

        self._model: nn.Module
        self._num_register_tokens = 0
        self.revision: str | None = None  # Commit that was actually loaded
        pinned = {"revision": spec.revision} if spec.revision and self.model_id == spec.default_model_id else {}
        if backbone in ("mock_vit", "mock_levjepa"):
            self._model = _MockPatchBackbone(spec).to(self.device)
        elif backbone == "levjepa":
            from transformers import AutoModel

            model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True, **pinned)
            self.revision = getattr(model.config, "_commit_hash", None)
            depth = len(model.encoder.blocks)
            # Appendix G.2 (arXiv:2612.06223v1): penultimate-block patches + final-block [CLS]
            model.encoder.out_layers = [max(0, depth - 2), depth - 1]
            self._model = model.to(device=self.device, dtype=self._amp_dtype)
        elif backbone == "dinov2":
            from transformers import AutoModel

            model = AutoModel.from_pretrained(self.model_id, **pinned)
            self.revision = getattr(model.config, "_commit_hash", None)
            self._num_register_tokens = int(getattr(model.config, "num_register_tokens", 0))
            self._model = model.to(device=self.device, dtype=self._amp_dtype)
        elif backbone == "siglip2":
            from transformers import AutoModel

            model = AutoModel.from_pretrained(self.model_id, **pinned)
            self.revision = getattr(model.config, "_commit_hash", None)
            vision = getattr(model, "vision_model", model)
            self._model = vision.to(device=self.device, dtype=self._amp_dtype)
        else:
            raise ValueError(f"Unsupported frozen backbone: {backbone!r}")

        self._model.eval()
        for p in self._model.parameters():
            p.requires_grad_(False)

    @property
    def feature_shape(self) -> tuple[int, int]:
        return (self.spec.num_tokens, self.spec.feature_dim)

    def _preprocess(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.ndim == 3:
            rgb = rgb.unsqueeze(0)
        if rgb.shape[1] != 3:
            raise ValueError(f"Frozen backbones take 3-channel RGB, got {rgb.shape[1]} channels")
        x = rgb.to(device=self.device, dtype=torch.float32)
        if rgb.dtype == torch.uint8:
            x = x / 255.0
        target = self.spec.img_size
        if x.shape[-2] != target or x.shape[-1] != target:
            x = F.interpolate(x, size=(target, target), mode="bilinear", align_corners=False, antialias=True)
        return (x - self._mean) / self._std

    @torch.inference_mode()
    def encode_step(
        self,
        cur_rgb: torch.Tensor | np.ndarray,
        prev_rgb: torch.Tensor | np.ndarray | None = None,
        *,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Encode one frame (or batch of frames) into `(B, 1 + H_p*W_p, D)` tokens."""
        cur_t = torch.as_tensor(cur_rgb)
        cur = self._preprocess(cur_t)
        prev = self._preprocess(torch.as_tensor(prev_rgb)) if prev_rgb is not None else None

        if self.backbone_name in ("mock_vit", "mock_levjepa"):
            tokens = self._model(cur, prev)
            return tokens.to(dtype=out_dtype)

        if self.backbone_name == "levjepa":
            prev_in = cur if prev is None else prev
            # (B, 3, T=2, 224, 224): block-causal [t - stride, t]
            clip = torch.stack([prev_in, cur], dim=2).to(dtype=self._amp_dtype)
            outs: Any = self._model.encoder(clip)  # type: ignore[operator]
            if not isinstance(outs, (list, tuple)) or len(outs) != 2:
                raise RuntimeError("Expected the penultimate and final block outputs from the LeVJEPA encoder")
            penult, final = outs
            n_patch = self.spec.num_patches
            cls_tok = final[:, 0:1, :]
            # Tokens are laid out as [CLS, frame0_patches(196), frame1_patches(196)]
            cur_patches = penult[:, 1 + n_patch : 1 + 2 * n_patch, :]
            return torch.cat([cls_tok, cur_patches], dim=1).to(dtype=out_dtype)

        if self.backbone_name == "dinov2":
            out = self._model(pixel_values=cur.to(dtype=self._amp_dtype))
            hs = out.last_hidden_state
            cls_tok = hs[:, 0:1, :]
            patches = hs[:, 1 + self._num_register_tokens :, :]
            return torch.cat([cls_tok, patches], dim=1).to(dtype=out_dtype)

        if self.backbone_name == "siglip2":
            out = self._model(pixel_values=cur.to(dtype=self._amp_dtype))
            cls_tok = out.pooler_output.unsqueeze(1)
            patches = out.last_hidden_state
            return torch.cat([cls_tok, patches], dim=1).to(dtype=out_dtype)

        raise ValueError(f"Unsupported frozen backbone: {self.backbone_name!r}")

    @torch.inference_mode()
    def encode_episode(
        self,
        frames: np.ndarray | torch.Tensor,
        *,
        batch_size: int = 32,
        out_device: torch.device | str | None = None,
        out_dtype: torch.dtype = torch.float16,
    ) -> torch.Tensor:
        """Batch-encode an entire episode `(T, C, H, W)` with exact `[max(0, t-stride), t]` pairing."""
        frames_t = torch.as_tensor(frames)
        if frames_t.ndim != 4:
            raise ValueError(f"Expected frames (T, C, H, W), got {tuple(frames_t.shape)}")
        t_len = int(frames_t.shape[0])
        bs = max(1, int(batch_size))
        stride = max(0, self.temporal_stride)
        target_dev = self.device if out_device is None else torch.device(out_device)

        chunks: list[torch.Tensor] = []
        for start in range(0, t_len, bs):
            end = min(t_len, start + bs)
            cur_batch = frames_t[start:end]
            if stride > 0:
                prev_idx = [max(0, i - stride) for i in range(start, end)]
                prev_batch = frames_t[prev_idx]
            else:
                prev_batch = None
            tok = self.encode_step(cur_batch, prev_batch, out_dtype=out_dtype)
            chunks.append(tok.to(device=target_dev, non_blocking=(target_dev.type == "cuda")))
        return torch.cat(chunks, dim=0)


class SpatialPatchAdapter(nn.Module):
    """Lightweight trainable 2D SpatialSoftmax + Peak-Salience + [CLS] adapter over frozen ViT tokens.

    Converts `(..., 1 + H_p * W_p, D)` frozen patch+CLS tokens into a compact `embed_dim` visual
    representation while preserving exact 2D object coordinates (SpatialSoftmax), localized cue
    strength (global max/mean salience), and semantic/motion context (`[CLS]`).
    """

    def __init__(
        self,
        *,
        feature_dim: int,
        grid_h: int,
        grid_w: int,
        embed_dim: int = 512,
        keypoint_channels: int = 96,
        cls_dim: int = 256,
        feat_noise_std: float = 0.02,
        patch_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.grid_h = int(grid_h)
        self.grid_w = int(grid_w)
        self.embed_dim = int(embed_dim)
        self.keypoint_channels = int(keypoint_channels)
        self.feat_noise_std = float(feat_noise_std)
        self.patch_dropout = float(patch_dropout)

        k = self.keypoint_channels
        # Project D -> K directly in (N, N_patch, D) layout before transposing to NCHW
        # (avoids allocating/transposing 10x larger D-channel spatial maps on sequence batches)
        self.patch_proj = nn.Linear(self.feature_dim, k, bias=False)
        self.gn1 = group_norm(k)
        self.dw_conv = nn.Conv2d(k, k, kernel_size=3, padding=1, groups=k, bias=False)
        self.pw_conv = nn.Conv2d(k, k, kernel_size=1, bias=False)
        self.gn2 = group_norm(k)
        self.spatial_softmax = SpatialSoftmax(k)

        self.cls_norm = nn.LayerNorm(self.feature_dim)
        self.cls_proj = nn.Linear(self.feature_dim, cls_dim)

        fused_dim = 4 * k + cls_dim  # keypoints (2k) + mean (k) + max (k) + cls_proj
        self.out_norm = nn.LayerNorm(fused_dim)
        self.out_proj = nn.Linear(fused_dim, self.embed_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Map `(..., 1 + H_p * W_p, D)` frozen tokens -> `(..., embed_dim)`."""
        lead_shape = tokens.shape[:-2]
        n_tok, dim = tokens.shape[-2], tokens.shape[-1]
        expected = 1 + self.grid_h * self.grid_w
        if n_tok != expected or dim != self.feature_dim:
            raise ValueError(f"Expected token shape (..., {expected}, {self.feature_dim}), got {tuple(tokens.shape)}")

        in_dtype = (
            torch.bfloat16 if (tokens.device.type == "cuda" and torch.is_autocast_enabled("cuda")) else torch.float32
        )
        flat = tokens.reshape(-1, n_tok, dim).to(in_dtype)
        cls_tok = flat[:, 0, :]
        patches = flat[:, 1:, :]

        # Reduce D -> K first (10x smaller tensor), normalize via gn1, then apply scale-invariant regularization
        p_red = self.patch_proj(patches)  # (N, H_p*W_p, K)
        p_map = p_red.transpose(1, 2).reshape(-1, self.keypoint_channels, self.grid_h, self.grid_w)
        h_norm = self.gn1(p_map)
        cls_normed = self.cls_norm(cls_tok)
        if self.training:
            if self.feat_noise_std > 0.0:
                h_norm = h_norm + torch.randn_like(h_norm) * self.feat_noise_std
                cls_normed = cls_normed + torch.randn_like(cls_normed) * self.feat_noise_std
            if self.patch_dropout > 0.0:
                keep = (
                    torch.rand((h_norm.shape[0], 1, self.grid_h, self.grid_w), device=h_norm.device)
                    >= self.patch_dropout
                ).to(h_norm.dtype)
                h_norm = h_norm * keep / max(1e-6, 1.0 - self.patch_dropout)

        h = F.silu(h_norm)
        h = h + F.silu(self.gn2(self.pw_conv(self.dw_conv(h))))

        keypoints = self.spatial_softmax(h)  # (N, 2K)
        sal_mean = h.mean(dim=(2, 3))  # (N, K)
        sal_max = h.amax(dim=(2, 3))  # (N, K)
        cls_feat = F.silu(self.cls_proj(cls_normed))  # (N, cls_dim)

        fused = torch.cat([keypoints, sal_mean, sal_max, cls_feat], dim=-1)
        out = self.out_proj(self.out_norm(fused))
        return out.reshape(*lead_shape, self.embed_dim)
