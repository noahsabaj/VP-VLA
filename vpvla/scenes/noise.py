"""Camera noise models (RGB, depth, and missing depth) seeded deterministically per episode.

All models use pure NumPy (no SciPy or simulator dependency) and independent RNG streams
so turning one on does not perturb the others' draws:
- DepthNoise: seeded with (seed, crc32(episode_key))
- RGBNoise: seeded with (seed, crc32(episode_key), 1)
- MissingDepth: seeded with (seed, crc32(episode_key), 2)
"""

from __future__ import annotations

import zlib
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

    def __init__(self, level: str = "none", seed: int | None = None) -> None:
        if level not in self.LEVELS:
            raise ValueError(f"Unknown depth noise level {level!r}; valid: {', '.join(self.LEVELS)}")
        self.level = level
        self.cfg = self.LEVELS[level]
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.pose_error = np.eye(4, dtype=np.float64)

    @property
    def active(self) -> bool:
        return self.cfg is not None

    def new_episode(self, key: str | None = None) -> None:
        """Draw fixed per-episode camera calibration error."""
        if self.seed is not None and key is not None:
            self.rng = np.random.default_rng([self.seed, zlib.crc32(key.encode())])
        self.pose_error = np.eye(4, dtype=np.float64)
        if not self.active or self.cfg is None:
            return
        axis = self.rng.normal(size=3)
        angle = np.deg2rad(self.cfg["rot_deg"]) * self.rng.normal()
        self.pose_error[:3, :3] = rotvec_to_mat(axis / np.linalg.norm(axis) * angle)
        self.pose_error[:3, 3] = self.rng.normal(size=3) * self.cfg["pos_mm"] / 1000.0

    def apply(self, depth: np.ndarray) -> np.ndarray:
        if not self.active or self.cfg is None:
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

    def __init__(self, level: str = "none", seed: int | None = None) -> None:
        if level not in self.LEVELS:
            raise ValueError(f"Unknown RGB noise level {level!r}; valid: {', '.join(self.LEVELS)}")
        self.level = level
        self.cfg = self.LEVELS[level]
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.gain = np.ones(3, dtype=np.float64)

    @property
    def active(self) -> bool:
        return self.cfg is not None

    def new_episode(self, key: str | None = None) -> None:
        """Draw fixed per-episode exposure and white-balance gains."""
        if self.seed is not None and key is not None:
            self.rng = np.random.default_rng([self.seed, zlib.crc32(key.encode()), RGB_STREAM])
        self.gain = np.ones(3, dtype=np.float64)
        if not self.active or self.cfg is None:
            return
        c = self.cfg
        self.gain = np.exp(c["exposure"] * self.rng.normal() + c["white_balance"] * self.rng.normal(size=3))

    def apply(self, image: np.ndarray) -> np.ndarray:
        """Apply blur, exposure/WB gain, and shot+read noise to an (H, W, 3) uint8 image."""
        if not self.active or self.cfg is None:
            return image
        c = self.cfg
        x = gaussian_blur(image.astype(np.float32) / 255.0, c["blur_px"]) * self.gain.astype(np.float32)
        sigma = np.sqrt(c["shot"] * np.clip(x, 0.0, 1.0) + c["read"] ** 2)
        x = x + sigma * self.rng.standard_normal(x.shape, dtype=np.float32)
        return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    def apply_to_obs(self, obs: dict[str, Any], image: np.ndarray) -> np.ndarray:
        """Apply RGB noise and update any matching camera entry in raw obs dict."""
        if not self.active:
            return image
        noisy = self.apply(image)
        for camera in obs.get("image", {}).values():
            if camera.get("rgb") is image:
                camera["rgb"] = noisy
        return noisy


class MissingDepth:
    """Surfaces whose pixels drop out of depth completely (glass, dark cloth, mirror metal).

    Mode ``target`` drops all depth pixels of the episode's place target with probability ``p``,
    excluding fixed-scene targets in ``SCENE_TARGETS`` (such as the sink basket). Uses stream 2
    so DepthNoise and RGBNoise RNG streams remain identical.
    """

    PARTIAL: ClassVar[dict[str, tuple[str, float]]] = {
        f"target_{pattern}_{pct}": (pattern, pct / 100) for pattern in ("scatter", "side") for pct in (50, 80)
    }
    PARTIAL["target_mixed_80"] = ("mixed", 0.8)
    MODES: ClassVar[tuple[str, ...]] = ("none", "target", *PARTIAL, *measured_depth.MODES)
    STREAM: ClassVar[int] = MISSING_DEPTH_STREAM
    # The place target of a sink task is part of the fixed scene.
    SCENE_TARGETS: ClassVar[tuple[str, ...]] = tuple(name for name, spec in TASKS.items() if spec.scene_type == "sink")

    def __init__(self, mode: str = "none", seed: int | None = None, p: float = 0.5) -> None:
        if mode not in self.MODES:
            raise ValueError(f"Unknown missing_depth mode {mode!r}; valid: {', '.join(self.MODES)}")
        self.mode = mode
        self.seed = seed
        self.p = float(p)
        self.rng = np.random.default_rng(seed)
        self.missing = False
        self.pattern_seed = None
        self.bank = measured_depth.load_bank(measured_depth.bank_path()) if mode in measured_depth.MODES else None
        self.measured = None

    def new_episode(self, key: str | None = None) -> bool:
        """Draw full holes as before. Partial stress conditions affect every eligible episode."""
        self.missing = False
        self.pattern_seed = None
        self.measured = None
        if self.mode == "none":
            return False
        if self.seed is not None and key is not None:
            self.rng = np.random.default_rng([self.seed, zlib.crc32(key.encode()), self.STREAM])
        draw = self.rng.random() < self.p
        task_name = (key or "").split("/")[0]
        if self.bank is not None:
            if task_name in self.SCENE_TARGETS:
                return False
            if key not in self.bank:
                raise ValueError(f"Missing depth pattern for {key}")
            self.measured = self.bank[key]
            self.missing = True
            return True
        if self.mode in self.PARTIAL:
            if self.mode == "target_mixed_80":
                index = int((key or "").split("/")[-1])
                self.mixed_pattern = "side" if index % 2 else "scatter"
            self.pattern_seed = int(self.rng.integers(0, 2**32))
            draw = True
        self.missing = bool(draw) and task_name not in self.SCENE_TARGETS
        return self.missing

    def partial_mask(self, target: np.ndarray) -> tuple[np.ndarray, str]:
        """Order the visible actor pixels once per silhouette. Both patterns remove the same count."""
        if self.pattern_seed is None or not self.missing:
            raise ValueError("No active partial target dropout")
        pattern, fraction = self.PARTIAL[self.mode]
        if pattern == "mixed":
            pattern = self.mixed_pattern
        y, x = np.nonzero(target)
        rng = np.random.default_rng(self.pattern_seed)
        if pattern == "scatter":
            order = rng.permutation(len(y))
        else:
            pattern = "left" if rng.integers(2) == 0 else "right"
            order = np.lexsort((y, x if pattern == "left" else -x))
        drop = order[: round(fraction * len(y))]
        removed = np.zeros(target.shape, dtype=bool)
        removed[y[drop], x[drop]] = True
        return removed, pattern
