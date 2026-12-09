"""Memory-critical policy observation probes and hardware-real Two-Plates task planner.

All observation transforms operate strictly on the policy's RGB input (never on the planner's
observations and never modifying SimplerEnv), enabling provably non-Markovian live imitation
benchmarks and zero-retraining Ark causal keyframe-rerouting diagnostics.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from vpvla.controllers.base import Observation
from vpvla.controllers.perception import SAM_THRESHOLDS
from vpvla.controllers.task_planners import MoveStep, MultiStepRuleTaskPlanner, TaskPlan
from vpvla.services.visual_prompts import extract_place_target, extract_target_from_task


def _select_plate_by_depth(
    sam_client: Any,
    rgb: np.ndarray,
    depth: np.ndarray | None,
    *,
    want_farther: bool,
) -> tuple[float, float] | None:
    """Locate the closer or farther plate pixel centroid `(cx, cy)` using SAM 3.1 + RGB-D depth."""
    if sam_client is None:
        return None
    best_masks: list[np.ndarray] = []
    best_scores: np.ndarray = np.array([])
    for thr in SAM_THRESHOLDS:
        seg = sam_client.segment(rgb, "plate", threshold=thr)
        masks = seg.get("masks", [])
        scores = np.asarray(seg.get("scores", []), dtype=np.float64)
        if len(masks) >= 2:
            best_masks = [np.asarray(m, dtype=np.bool_) for m in masks]
            best_scores = scores
            break
        if len(masks) > len(best_masks):
            best_masks = [np.asarray(m, dtype=np.bool_) for m in masks]
            best_scores = scores
    if not best_masks:
        return None

    # Deduplicate overlapping plate masks by keeping highest-scoring spatially separated masks
    order = np.argsort(-best_scores)
    kept: list[tuple[float, float, float]] = []  # (cx, cy, depth_or_neg_y)
    for idx in order:
        m = best_masks[int(idx)]
        ys, xs = np.nonzero(m)
        if len(xs) < 15:
            continue
        cx, cy = float(xs.mean()), float(ys.mean())
        if any(np.hypot(cx - ox, cy - oy) < 25.0 for ox, oy, _ in kept):
            continue
        if depth is not None and depth.shape[:2] == m.shape[:2]:
            dvals = depth[m]
            valid = dvals[np.isfinite(dvals) & (dvals > 0.05) & (dvals < 5.0)]
            dist_metric = float(np.median(valid)) if len(valid) > 0 else -cy
        else:
            # Fallback if depth absent: larger y is closer to the camera in Bridge table scenes
            dist_metric = -cy
        kept.append((cx, cy, dist_metric))
        if len(kept) >= 2:
            break

    if not kept:
        return None
    kept.sort(key=lambda item: item[2], reverse=want_farther)
    return (kept[0][0], kept[0][1])


def _locate_target_pixel(
    sam_client: Any,
    obs: Observation,
) -> tuple[float, float] | None:
    """Hardware-real target location pixel `(cx, cy)` on frame 0 for CueFlash overlays."""
    instr = obs.instruction.lower()
    if "plate" in instr and ("closer" in instr or "farther" in instr or "further" in instr):
        want_farther = ("farther" in instr) or ("further" in instr)
        pt = _select_plate_by_depth(sam_client, obs.rgb, obs.camera.depth, want_farther=want_farther)
        if pt is not None:
            return pt

    tgt_phrase = extract_place_target(obs.instruction)
    if sam_client is not None and tgt_phrase:
        for thr in SAM_THRESHOLDS:
            seg = sam_client.segment(obs.rgb, tgt_phrase, threshold=thr)
            masks = seg.get("masks", [])
            scores = np.asarray(seg.get("scores", []), dtype=np.float64)
            if len(masks) > 0:
                m = np.asarray(masks[int(np.argmax(scores))], dtype=np.bool_)
                ys, xs = np.nonzero(m)
                if len(xs) > 0:
                    return (float(xs.mean()), float(ys.mean()))
    return None


def _draw_cue_marker_chw(frame_chw: np.ndarray, ux: float, vy: float) -> np.ndarray:
    """Draw a high-contrast cyan target ring + dot on `(C, H, W)` uint8 at normalized `(ux, vy)` in [0, 1]."""
    out = frame_chw.copy()
    _, h, w = out.shape
    cx = round(float(np.clip(ux, 0.0, 1.0)) * (w - 1))
    cy = round(float(np.clip(vy, 0.0, 1.0)) * (h - 1))
    yy, xx = np.ogrid[:h, :w]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    r_outer = max(6, round(0.085 * min(h, w)))
    r_inner = max(3, round(0.055 * min(h, w)))
    r_dot = max(2, round(0.025 * min(h, w)))
    ring = ((dist2 <= r_outer**2) & (dist2 >= r_inner**2)) | (dist2 <= r_dot**2)
    # Bright cyan (0, 255, 255) on base RGB channels
    out[0, ring] = 0
    out[1, ring] = 255
    out[2, ring] = 255
    return out


class TwoPlatesRuleTaskPlanner:
    """Hardware-real SAM 3.1 + RGB-D task planner handling Two-Plates and multi-step instructions."""

    source = "rule_depth"

    def __init__(self, sam_client: Any | None = None) -> None:
        self.sam = sam_client
        self._fallback = MultiStepRuleTaskPlanner()
        self._latest_depth: np.ndarray | None = None
        self.last_target_point: tuple[float, float] | None = None

    def observe(self, obs: Observation) -> None:
        self._latest_depth = obs.camera.depth
        self.last_target_point = None

    def plan(self, episode_key: str, instruction: str, image: np.ndarray) -> TaskPlan:
        instr = instruction.lower()
        if "plate" in instr and ("closer" in instr or "farther" in instr or "further" in instr):
            want_farther = ("farther" in instr) or ("further" in instr)
            pt = _select_plate_by_depth(self.sam, image, self._latest_depth, want_farther=want_farther)
            self.last_target_point = pt
            obj = extract_target_from_task(instruction) or "carrot"
            return TaskPlan(
                source=self.source,
                feasible=pt is not None,
                steps=[MoveStep(object_name=obj, target_name="plate", target_point=pt)] if pt is not None else [],
                error=None if pt is not None else "plate masks not found",
            )
        return self._fallback.plan(episode_key, instruction, image)


class CueFlashTransform:
    """Probe B: Flash the target-destination cue ONLY on frames `0 <= t < cue_steps`.

    After `cue_steps`, returns unmodified RGB frames. On `CarrotOnNearPlate-v0` +
    `CarrotOnFarPlate-v0` mixed under shared `task_id=0`, a 1-frame Markovian policy is
    information-theoretically capped at ~50%, whereas an Ark memory policy can retain the
    cue-flash keyframes in its KV cache and compress all subsequent transit steps.
    """

    def __init__(
        self,
        *,
        cue_steps: int = 5,
        sam_client: Any | None = None,
        task_planner: TwoPlatesRuleTaskPlanner | None = None,
    ) -> None:
        self.cue_steps = max(1, int(cue_steps))
        self.sam = sam_client
        self.task_planner = task_planner
        self._target_uv: tuple[float, float] | None = None

    def reset(self, episode_key: str, instruction: str) -> None:
        self._target_uv = None

    def __call__(self, obs: Observation, frame_chw: np.ndarray, step_idx: int) -> np.ndarray:
        if step_idx >= self.cue_steps:
            return frame_chw
        if step_idx == 0 and self._target_uv is None:
            pt = self.task_planner.last_target_point if self.task_planner is not None else None
            if pt is None:
                pt = _locate_target_pixel(self.sam, obs)
            if pt is not None:
                h_raw, w_raw = obs.rgb.shape[:2]
                self._target_uv = (pt[0] / max(1, w_raw - 1), pt[1] / max(1, h_raw - 1))
        if self._target_uv is None:
            return frame_chw
        return _draw_cue_marker_chw(frame_chw, self._target_uv[0], self._target_uv[1])


class BlackoutTransform:
    """Probe A: Zero out policy RGB frames during a mid-episode occlusion window `[start, end)`."""

    def __init__(self, start_step: int = 12, end_step: int = 24) -> None:
        self.start_step = int(start_step)
        self.end_step = int(end_step)

    def reset(self, episode_key: str, instruction: str) -> None:
        return None

    def __call__(self, obs: Observation, frame_chw: np.ndarray, step_idx: int) -> np.ndarray:
        if self.start_step <= step_idx < self.end_step:
            return np.zeros_like(frame_chw)
        return frame_chw


def make_routing_override_fn(
    mode: str,
    *,
    keyframe_steps: tuple[int, int] = (0, 5),
) -> Callable[[int], Any] | None:
    """Build a per-step `routing_override_fn(step_idx)` for Ark causal interventions (Tables 12-13).

    Supported modes:
    - `"learned"`: `None` (use learned router on every step)
    - `"all_kv"`: force exponential KV retention on every step
    - `"all_linear"`: force linear recurrent compression on every step
    - `"drop_keyframes"`: force ONLY steps in `[start, end)` from KV -> linear recurrent, keeping
      learned routing everywhere else (causally tests whether Ark relies on those exact keyframes!)
    - `"keep_only_keyframes"`: force steps in `[start, end)` to KV and all other steps to linear.
    """
    lo, hi = int(keyframe_steps[0]), int(keyframe_steps[1])
    if mode == "learned":
        return None
    if mode == "all_kv":
        return lambda _step: "all_kv"
    if mode == "all_linear":
        return lambda _step: "all_linear"
    if mode == "drop_keyframes":
        return lambda step: "all_linear" if (lo <= step < hi) else None
    if mode == "keep_only_keyframes":
        return lambda step: "all_kv" if (lo <= step < hi) else "all_linear"
    raise ValueError(f"Unknown causal intervention mode: {mode!r}")
