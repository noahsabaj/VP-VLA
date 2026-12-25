"""Camera noise models (RGB, depth, and missing depth). Each object is the noise of one episode.

All models use pure NumPy (no SciPy or simulator dependency) and independent RNG streams
so turning one on does not perturb the others' draws:
- DepthNoise: seeded with (NOISE_SEED, crc32(episode_key))
- RGBNoise: seeded with (NOISE_SEED, crc32(episode_key), 1)
- MissingDepth: seeded with (NOISE_SEED, crc32(episode_key), 2)
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from . import measured_depth
from .specs import TASKS

NOISE_SEED = 0  # of every recorded run
RGB_STREAM = 1
MISSING_DEPTH_STREAM = 2
HARSH_DEPTH: dict[str, float] = {
    "k": 0.012,
    "drop": 0.08,
    "edge_drop": 0.9,
    "edge_jump": 0.01,
    "pos_mm": 10.0,
    "rot_deg": 1.0,
}
DEPTH_SWEEP_SCALES = (0.25, 0.5, 0.75, 1.5, 2.0)


def sweep_level(scale: float) -> str:
    """Name a scaled harsh depth-noise level (e.g. 'harsh_x0.5', 'harsh_x2')."""
    return f"harsh_x{scale:g}"


def _scaled_depth_level(cfg: dict[str, float], scale: float) -> dict[str, float]:
    out = {name: value * scale for name, value in cfg.items()}
    out["drop"] = min(out["drop"], 1.0)
    out["edge_drop"] = min(out["edge_drop"], 1.0)
    out["edge_jump"] = cfg["edge_jump"]
    return out


def rotvec_to_mat(rotvec: np.ndarray) -> np.ndarray:
    """Rodrigues' formula: 3D rotation vector -> 3x3 rotation matrix (pure NumPy)."""
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rotvec / theta
    kx, ky, kz = float(k[0]), float(k[1]), float(k[2])
    skew = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * skew + (1.0 - np.cos(theta)) * (skew @ skew)


class DepthNoise:
    """Simulated depth-camera errors (RealSense-like quadratic noise, dropouts, calibration error)."""

    LEVELS: ClassVar[dict[str, dict[str, float] | None]] = {
        "none": None,
        "realistic": {
            "k": 0.004,
            "drop": 0.02,
            "edge_drop": 0.5,
            "edge_jump": 0.02,
            "pos_mm": 3.0,
            "rot_deg": 0.3,
        },
        "harsh": HARSH_DEPTH,
        **{sweep_level(scale): _scaled_depth_level(HARSH_DEPTH, scale) for scale in DEPTH_SWEEP_SCALES},
    }

    def __init__(self, level: str, key: str) -> None:
        self.cfg = self.LEVELS[level]
        self.rng = np.random.default_rng([NOISE_SEED, zlib.crc32(key.encode())])
        self.pose_error = np.eye(4, dtype=np.float64)  # the camera's calibration error, fixed for the episode
        if self.cfg is not None:
            axis = self.rng.normal(size=3)
            angle = np.deg2rad(self.cfg["rot_deg"]) * self.rng.normal()
            self.pose_error[:3, :3] = rotvec_to_mat(axis / np.linalg.norm(axis) * angle)
            self.pose_error[:3, 3] = self.rng.normal(size=3) * self.cfg["pos_mm"] / 1000.0

    def apply(self, depth: np.ndarray) -> np.ndarray:
        if self.cfg is None:
            return depth
        c = self.cfg
        valid = depth > 1e-3
        noisy = depth + self.rng.normal(size=depth.shape) * c["k"] * depth**2
        gy, gx = np.gradient(depth)
        edges = np.hypot(gx, gy) > c["edge_jump"]
        dropped = (self.rng.random(depth.shape) < c["drop"]) | (edges & (self.rng.random(depth.shape) < c["edge_drop"]))
        noisy[dropped | ~valid] = 0.0
        return noisy


def gaussian_blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Separable edge-padded Gaussian blur over axes 0 and 1."""
    if sigma <= 0:
        return x
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k = (k / k.sum()).astype(x.dtype)
    for axis in (0, 1):
        pad = [(0, 0)] * x.ndim
        pad[axis] = (r, r)
        padded = np.pad(x, pad, mode="edge")
        n = x.shape[axis]
        out = np.zeros_like(x)
        for i, w in enumerate(k):
            out += w * padded[(slice(None),) * axis + (slice(i, i + n),)]
        x = out
    return x


class RGBNoise:
    """Simulated color-camera errors (exposure, white balance, defocus blur, Poisson-Gaussian sensor noise)."""

    LEVELS: ClassVar[dict[str, dict[str, float] | None]] = {
        "none": None,
        "realistic": {"shot": 0.0005, "read": 0.005, "exposure": 0.05, "white_balance": 0.02, "blur_px": 0.5},
        "harsh": {"shot": 0.003, "read": 0.02, "exposure": 0.15, "white_balance": 0.05, "blur_px": 1.5},
    }

    def __init__(self, level: str, key: str) -> None:
        self.cfg = self.LEVELS[level]
        self.rng = np.random.default_rng([NOISE_SEED, zlib.crc32(key.encode()), RGB_STREAM])
        if self.cfg is not None:  # exposure and white balance, fixed for the episode
            c = self.cfg
            self.gain = np.exp(c["exposure"] * self.rng.normal() + c["white_balance"] * self.rng.normal(size=3))

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply blur, exposure/WB gain, and shot+read noise to an (H, W, 3) uint8 image."""
        if self.cfg is None:
            return image
        c = self.cfg
        x = gaussian_blur(image.astype(np.float32) / 255.0, c["blur_px"]) * self.gain.astype(np.float32)
        sigma = np.sqrt(c["shot"] * np.clip(x, 0.0, 1.0) + c["read"] ** 2)
        x = x + sigma * self.rng.standard_normal(x.shape, dtype=np.float32)
        return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


class MissingDepth:
    """Surfaces whose pixels drop out of depth completely (glass, dark cloth, mirror metal).

    Mode ``target`` drops all depth pixels of the place target in about half of the episodes, and the other modes
    drop some of them in every episode. Fixed-scene targets in ``SCENE_TARGETS`` (such as the sink basket) keep theirs.
    """

    PARTIAL: ClassVar[dict[str, tuple[str, float]]] = {
        f"target_{pattern}_{pct}": (pattern, pct / 100) for pattern in ("scatter", "side") for pct in (50, 80)
    }
    PARTIAL["target_mixed_80"] = ("mixed", 0.8)
    MODES: ClassVar[tuple[str, ...]] = ("none", "target", *PARTIAL, *measured_depth.MODES)
    # The place target of a sink task is part of the fixed scene.
    SCENE_TARGETS: ClassVar[tuple[str, ...]] = tuple(name for name, spec in TASKS.items() if spec.scene_type == "sink")

    def __init__(self, mode: str, key: str, bank: Path | None) -> None:
        task, _, episode = key.split("/")
        self.mode, self.missing = mode, mode != "none" and task not in self.SCENE_TARGETS
        if not self.missing:
            return
        rng = np.random.default_rng([NOISE_SEED, zlib.crc32(key.encode()), MISSING_DEPTH_STREAM])
        drawn = bool(rng.random() < 0.5)
        if mode == "target":
            self.missing = drawn
        elif mode in self.PARTIAL:
            self.pattern_seed = int(rng.integers(0, 2**32))
            self.pattern, self.fraction = self.PARTIAL[mode]
            if self.pattern == "mixed":
                self.pattern = "side" if int(episode) % 2 else "scatter"
        else:
            patterns = measured_depth.load_bank(bank)
            if key not in patterns:
                raise ValueError(f"Missing depth pattern for {key}")
            self.measured = patterns[key]

    def remove(self, depth: np.ndarray, target: np.ndarray) -> dict[str, Any]:
        """Take the target's lost pixels out of `depth` and describe what was lost."""
        if self.mode == "target":
            depth[target] = 0.0
            return {}
        if self.mode in measured_depth.MODES:
            return self.measured.apply(depth, target, signed=self.mode == "paired_signed")
        removed, pattern = self.partial_mask(target)
        depth[removed] = 0.0
        return {"visible": int(target.sum()), "removed": int(removed.sum()), "pattern": pattern}

    def partial_mask(self, target: np.ndarray) -> tuple[np.ndarray, str]:
        """Order the visible actor pixels once per silhouette. Both patterns remove the same count."""
        pattern = self.pattern
        y, x = np.nonzero(target)
        rng = np.random.default_rng(self.pattern_seed)
        if pattern == "scatter":
            order = rng.permutation(len(y))
        else:
            pattern = "left" if rng.integers(2) == 0 else "right"
            order = np.lexsort((y, x if pattern == "left" else -x))
        drop = order[: round(self.fraction * len(y))]
        removed = np.zeros(target.shape, dtype=bool)
        removed[y[drop], x[drop]] = True
        return removed, pattern
