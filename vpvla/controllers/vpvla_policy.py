"""VP-VLA (QwenOFT + SAM 3.1 visual prompts + Qwen3-VL subtask tracker) Controller.

Preserves VP-VLA's exact inference math (resize, visual prompt overlay, language prefix,
unnormalization, adaptive temporal ensembling, euler->axangle conversion, WidowX gripper
binarization) while supporting:
- Action-chunk execution stride (`action_stride >= 1`) to execute multiple predicted actions per
  QwenOFT forward pass (breaking cleanly on gripper state transitions).
- SAM visual-prompt refresh cadence (`sam_refresh_every >= 1`) that re-composites cached SAM
  overlays onto the live RGB frame between keyframes and always refreshes on frame 0, gripper
  transitions, or prompt/subtask changes.
- Frame-0 VLM handoff (`reset_with_first_look`) from `SelectorController` so Married fallback
  episodes skip redundant frame-0 VLM decomposition and subtask queries.
"""

from __future__ import annotations

import logging
import math
import re
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.scenes.instructions import subtask_instruction
from vpvla.services.rpc import RpcClient
from vpvla.services.sam31 import SAMClient
from vpvla.services.visual_prompts import (
    VisualPromptOverlay,
    apply_visual_prompt_overlay,
    detect_visual_prompt,
    extract_target_from_task,
)
from vpvla.services.vlm import VLMClient

from .base import Observation, StepAction

GRIPPER_OPEN_THRESHOLD = 0.5
VP_INSTRUCTION_PREFIX = (
    "You are given two images: the first is the original robot observation, "
    "and the second has visual prompts overlaid highlighting the target object "
    "and target location. "
)


def parse_explicit_task(task: str) -> list[str]:
    parts = re.split(r",\s*and\s*|,\s*|\s+and\s+", task.lower())
    return [p.strip() for p in parts if p.strip()]


def euler_xyz_to_axangle(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic/extrinsic sxyz Euler angles -> axis * angle (matches transforms3d.euler.euler2axangle)."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    vec = np.array([qx, qy, qz], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(norm, qw)
    if angle > math.pi:
        angle -= 2.0 * math.pi
    return (vec / norm) * angle


class AdaptiveEnsembler:
    """Cosine-similarity weighted temporal action ensembler (preserved verbatim from VP-VLA)."""

    def __init__(self, pred_action_horizon: int = 7, adaptive_ensemble_alpha: float = 0.1) -> None:
        self.pred_action_horizon = pred_action_horizon
        self.action_history: deque[np.ndarray] = deque(maxlen=pred_action_horizon)
        self.adaptive_ensemble_alpha = adaptive_ensemble_alpha

    def reset(self) -> None:
        self.action_history.clear()

    def ensemble_action(self, cur_action: np.ndarray) -> np.ndarray:
        self.action_history.append(cur_action)
        num_actions = len(self.action_history)
        if cur_action.ndim == 1:
            curr_act_preds = np.stack(self.action_history)
        else:
            curr_act_preds = np.stack(
                [
                    pred_actions[i]
                    for i, pred_actions in zip(range(num_actions - 1, -1, -1), self.action_history, strict=True)
                ]
            )
        ref = curr_act_preds[num_actions - 1, :]
        dot = np.sum(curr_act_preds * ref, axis=1)
        cos_sim = dot / (np.linalg.norm(curr_act_preds, axis=1) * np.linalg.norm(ref) + 1e-7)
        weights = np.exp(self.adaptive_ensemble_alpha * cos_sim)
        weights = weights / weights.sum()
        return np.sum(weights[:, None] * curr_act_preds, axis=0)


def load_action_norm_stats(ckpt_path: str | Path, unnorm_key: str = "oxe_bridge") -> dict[str, Any]:
    """Read VP-VLA's dataset_statistics.json next to the checkpoint directory."""
    import json

    ckpt = Path(ckpt_path)
    candidates = [
        ckpt.parent.parent / "dataset_statistics.json",
        ckpt.parent / "dataset_statistics.json",
    ]
    for stats_path in candidates:
        if stats_path.is_file():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            if unnorm_key in stats:
                return stats[unnorm_key]["action"]
            if len(stats) == 1:
                return next(iter(stats.values()))["action"]
            raise KeyError(f"unnorm_key {unnorm_key!r} not found in {stats_path}; keys: {list(stats)}")
    from starVLA.model.tools import read_mode_config

    _, norm_stats = read_mode_config(ckpt)
    return norm_stats[unnorm_key]["action"]


def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: dict[str, Any]) -> np.ndarray:
    mask = np.asarray(action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool)), dtype=bool)
    action_high = np.asarray(action_norm_stats["q99"], dtype=np.float64)
    action_low = np.asarray(action_norm_stats["q01"], dtype=np.float64)
    clipped = np.clip(np.asarray(normalized_actions, dtype=np.float64), -1.0, 1.0)
    clipped[:, 6] = np.where(clipped[:, 6] < 0.5, 0.0, 1.0)
    return np.where(mask, 0.5 * (clipped + 1.0) * (action_high - action_low) + action_low, clipped)


class VpvlaPolicyController:
    """VP-VLA learned policy controller for WidowX Bridge tasks."""

    def __init__(
        self,
        policy_ckpt_path: str | Path,
        *,
        policy_rpc: RpcClient | None = None,
        sam_client: SAMClient | None = None,
        vlm_client: VLMClient | None = None,
        host: str = "127.0.0.1",
        port: int = 10093,
        sam_port: int | None = None,
        vlm_port: int | None = None,
        unix_socket: str | Path | None = None,
        sam_unix_socket: str | Path | None = None,
        vlm_unix_socket: str | Path | None = None,
        use_shm: bool | None = None,
        action_norm_stats: dict[str, Any] | None = None,
        unnorm_key: str = "oxe_bridge",
        image_size: tuple[int, int] = (224, 224),
        action_scale: float = 1.0,
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        action_ensemble: bool = True,
        action_ensemble_horizon: int = 7,
        adaptive_ensemble_alpha: float = 0.1,
        action_stride: int = 1,
        sam_refresh_every: int = 1,
        sam_threshold: float = 0.5,
        sam_mask_threshold: float = 0.5,
        sam_batch_prompts: bool = True,
        vlm_decompose_subtasks: bool = True,
        vlm_query_on_gripper_change: bool = True,
        action_instruction: str = "task",
    ) -> None:
        if action_instruction not in ("task", "subtask"):
            raise ValueError(f"action_instruction must be 'task' or 'subtask', not {action_instruction!r}")
        if action_stride <= 0:
            raise ValueError(f"action_stride must be positive, got {action_stride}")
        if sam_refresh_every <= 0:
            raise ValueError(f"sam_refresh_every must be positive, got {sam_refresh_every}")
        self.policy_rpc = policy_rpc or RpcClient(host, port, unix_socket=unix_socket, use_shm=use_shm, meter_kind="vla")
        self.sam = (
            sam_client
            if sam_client is not None
            else (
                SAMClient(host, sam_port, unix_socket=sam_unix_socket, use_shm=use_shm)
                if (sam_port or sam_unix_socket)
                else None
            )
        )
        self.vlm = (
            vlm_client
            if vlm_client is not None
            else (
                VLMClient(host, vlm_port, unix_socket=vlm_unix_socket, use_shm=use_shm)
                if (vlm_port or vlm_unix_socket)
                else None
            )
        )
        if action_instruction == "subtask" and not (
            self.sam is not None and self.vlm is not None and vlm_decompose_subtasks
        ):
            raise ValueError("action_instruction='subtask' requires SAM, VLM, and vlm_decompose_subtasks=True")

        self.action_norm_stats = (
            action_norm_stats if action_norm_stats is not None else load_action_norm_stats(policy_ckpt_path, unnorm_key)
        )
        self.image_size = tuple(image_size)
        self.action_scale = action_scale
        self.use_ddim = use_ddim
        self.num_ddim_steps = num_ddim_steps
        self.action_stride = int(action_stride)
        self.sam_refresh_every = int(sam_refresh_every)
        self.ensembler = (
            AdaptiveEnsembler(action_ensemble_horizon, adaptive_ensemble_alpha)
            if (action_ensemble and self.action_stride == 1)
            else None
        )
        self.sam_threshold = sam_threshold
        self.sam_mask_threshold = sam_mask_threshold
        self.sam_batch_prompts = sam_batch_prompts
        self.vlm_decompose_subtasks = vlm_decompose_subtasks
        self.vlm_query_on_gripper_change = vlm_query_on_gripper_change
        self.action_instruction = action_instruction

        self.episode_key = ""
        self.task_description = ""
        self._clear()

    def _clear(self) -> None:
        if self.ensembler is not None:
            self.ensembler.reset()
        self._action_queue: deque[np.ndarray] = deque()
        self._cached_overlay: VisualPromptOverlay | None = None
        self._cached_overlay_key: tuple[str, str | None] | None = None
        self._sam_queries = 0
        self._policy_queries = 0
        self._vlm_queried = False
        self._cached_grasp_object = ""
        self._cached_place_target: str | None = None
        self._recorded_gripper = "OPEN"
        self._last_action_gripper = "OPEN"
        self._is_first_frame = True
        self._reference_image: np.ndarray | None = None
        self._subtasks: list[str] = []
        self._current_subtask_idx = 0
        self._subtasks_from_vlm = False
        self._handoff_used = False
        self._step_count = 0

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self.task_description = instruction
        self._clear()
        if self.vlm_decompose_subtasks and self.vlm is not None:
            vlm_subtasks = self.vlm.decompose_task(instruction)
            if vlm_subtasks:
                self._subtasks = vlm_subtasks
                self._subtasks_from_vlm = True
            else:
                self._subtasks = parse_explicit_task(instruction)
        else:
            self._subtasks = parse_explicit_task(instruction)
        if not self._subtasks:
            self._subtasks = [instruction]

    def reset_with_first_look(
        self,
        episode_key: str,
        instruction: str,
        first_look_stats: dict[str, Any],
        frame0: np.ndarray,
    ) -> None:
        """Initialize episode reusing Planner First Look's frame-0 VLM plan (zero duplicate VLM calls)."""
        vlm_plan = first_look_stats.get("vlm_plan")
        steps = vlm_plan.get("steps") if isinstance(vlm_plan, dict) and vlm_plan.get("feasible") else None
        if not steps:
            self.reset(episode_key, instruction)
            return
        first = steps[0]
        obj = str(first.get("object") or "").strip()
        tgt = str(first.get("target") or "").strip() or None
        if not obj:
            self.reset(episode_key, instruction)
            return

        self.episode_key = episode_key
        self.task_description = instruction
        self._clear()
        self._cached_grasp_object = obj
        self._cached_place_target = tgt
        self._is_first_frame = False
        self._reference_image = frame0.copy()
        self._vlm_queried = True
        self._subtasks = [f"pick up the {obj}", f"place the {obj} on the {tgt}"] if tgt else [f"pick up the {obj}"]
        self._subtasks_from_vlm = True
        self._handoff_used = True

    def reset_for_subtask(
        self,
        episode_key: str,
        atomic_instruction: str,
        grasp_object: str,
        place_target: str | None,
        frame: np.ndarray,
        *,
        holding: bool = False,
    ) -> None:
        """Initialize controller for a single atomic MoveStep (per-subtask routing or online escalation)."""
        self.episode_key = episode_key
        self.task_description = atomic_instruction
        self._clear()
        self._cached_grasp_object = grasp_object
        self._cached_place_target = place_target
        self._is_first_frame = False
        self._reference_image = frame.copy()
        self._vlm_queried = True
        self._subtasks = (
            [f"pick up the {grasp_object}", f"place the {grasp_object} on the {place_target}"]
            if place_target
            else [f"pick up the {grasp_object}"]
        )
        self._subtasks_from_vlm = True
        self._handoff_used = True
        if holding:
            self._recorded_gripper = "CLOSED"
            self._last_action_gripper = "CLOSED"
            if len(self._subtasks) > 1:
                self._current_subtask_idx = 1

    def probe_frame0_confidence(
        self,
        obs: Observation,
        grasp_object: str,
        place_target: str | None,
        grasp_xyz: np.ndarray | None,
        *,
        counterfactual: bool = True,
    ) -> dict[str, float]:
        """Non-destructive frame-0 VLA grounding probe (target alignment + counterfactual VP sensitivity)."""
        image = obs.rgb
        resized_orig = self._resize(image)
        if self.sam is not None and grasp_object:
            overlay = detect_visual_prompt(
                self.sam,
                image,
                grasp_object,
                place_target,
                threshold=self.sam_threshold,
                mask_threshold=self.sam_mask_threshold,
                batch_prompts=self.sam_batch_prompts,
                top_score_only=True,
            )
            overlaid = apply_visual_prompt_overlay(image, overlay)
            vp_images = [resized_orig, self._resize(overlaid)]
            null_images = [resized_orig, resized_orig]
        else:
            vp_images = [resized_orig]
            null_images = [resized_orig]

        prompt = VP_INSTRUCTION_PREFIX + obs.instruction
        reply = self.policy_rpc.call(
            {
                "examples": [{"image": vp_images, "lang": prompt}],
                "do_sample": False,
                "use_ddim": self.use_ddim,
                "num_ddim_steps": self.num_ddim_steps,
            }
        )
        raw_vp = unnormalize_actions(reply["data"]["normalized_actions"][0], self.action_norm_stats)
        steps_k = min(3, len(raw_vp))
        disp_vp = raw_vp[:steps_k, :3].sum(axis=0)
        move_norm = float(np.linalg.norm(disp_vp))
        chunk_var = float(np.var(raw_vp[:, :3], axis=0).mean()) if len(raw_vp) > 1 else 0.0

        align = 0.0
        if grasp_xyz is not None and move_norm > 1e-6:
            to_obj = np.asarray(grasp_xyz, dtype=np.float64) - np.asarray(obs.robot.ee_pose[:3], dtype=np.float64)
            dist = float(np.linalg.norm(to_obj))
            if dist > 1e-6:
                align = float(np.clip(np.dot(disp_vp, to_obj) / (move_norm * dist), -1.0, 1.0))

        out: dict[str, float] = {
            "vla_target_align": align,
            "vla_move_norm": move_norm,
            "vla_chunk_disp_var": chunk_var,
        }
        if counterfactual and self.sam is not None and grasp_object:
            null_reply = self.policy_rpc.call(
                {
                    "examples": [{"image": null_images, "lang": VP_INSTRUCTION_PREFIX}],
                    "do_sample": False,
                    "use_ddim": self.use_ddim,
                    "num_ddim_steps": self.num_ddim_steps,
                }
            )
            raw_null = unnormalize_actions(null_reply["data"]["normalized_actions"][0], self.action_norm_stats)
            out["vla_vp_sensitivity"] = float(np.linalg.norm(raw_vp[:steps_k, :3] - raw_null[:steps_k, :3]))
        return out

    def _resize(self, image: np.ndarray) -> np.ndarray:
        import cv2

        return cv2.resize(image, self.image_size, interpolation=cv2.INTER_AREA)

    def _emit_step_action(self, action_row: np.ndarray) -> StepAction:
        world_raw = np.asarray(action_row[:3], dtype=np.float64)
        rot_euler = np.asarray(action_row[3:6], dtype=np.float64)
        open_grip = float(action_row[6])
        self._last_action_gripper = "OPEN" if open_grip > GRIPPER_OPEN_THRESHOLD else "CLOSED"

        world_vec = world_raw * self.action_scale
        rot_ax = euler_xyz_to_axangle(float(rot_euler[0]), float(rot_euler[1]), float(rot_euler[2])) * self.action_scale
        gripper = 1.0 if open_grip > 0.5 else -1.0
        return StepAction(
            world_vector=world_vec,
            rot_axangle=rot_ax,
            gripper=gripper,
            terminate=False,
            raw={"world_vector": world_raw, "rotation_delta": rot_euler, "open_gripper": np.array([open_grip])},
        )

    def step(self, obs: Observation) -> StepAction:
        if obs.instruction != self.task_description:
            self.reset(self.episode_key, obs.instruction)
        self._step_count += 1

        # Open-loop chunk execution when `action_stride > 1` (interrupt immediately on gripper flip)
        gripper_changed = self._last_action_gripper != self._recorded_gripper
        if self._action_queue and not (gripper_changed and self.vlm_query_on_gripper_change):
            return self._emit_step_action(self._action_queue.popleft())
        self._action_queue.clear()

        image = obs.rgb
        if self.sam is not None:
            original_image = image.copy()
            current_gripper = self._last_action_gripper

            should_query_vlm = False
            if self.vlm is not None:
                if self.vlm_query_on_gripper_change:
                    should_query_vlm = self._is_first_frame or gripper_changed
                else:
                    should_query_vlm = not self._vlm_queried

            vlm_updated = False
            if should_query_vlm and self.vlm is not None:
                vlm_updated = True
                cur_sub = self._subtasks[self._current_subtask_idx] if self._subtasks else ""
                next_sub = (
                    self._subtasks[self._current_subtask_idx + 1]
                    if self._current_subtask_idx + 1 < len(self._subtasks)
                    else None
                )
                vlm_res = self.vlm.detect_subtask(
                    reference_image=self._reference_image,
                    current_image=image,
                    task_description=self.task_description,
                    current_subtask=cur_sub,
                    next_subtask=next_sub,
                    gripper_state=current_gripper,
                    gripper_state_changed=gripper_changed,
                    previous_gripper_state=self._recorded_gripper if gripper_changed else None,
                )
                if vlm_res.get("target_object"):
                    self._cached_grasp_object = str(vlm_res["target_object"])
                if vlm_res.get("target_location"):
                    self._cached_place_target = str(vlm_res["target_location"])
                if self._is_first_frame:
                    self._is_first_frame = False
                    self._reference_image = image.copy()
                    self._vlm_queried = True
                    if not self._cached_grasp_object:
                        self._cached_grasp_object = extract_target_from_task(self.task_description)
                elif gripper_changed:
                    if vlm_res.get("decision") == "proceed" and self._current_subtask_idx + 1 < len(self._subtasks):
                        self._current_subtask_idx += 1
                        self._reference_image = image.copy()
                        logging.debug("VLM proceeded to subtask %d", self._current_subtask_idx)
                    self._recorded_gripper = current_gripper
            elif self.vlm is None and not self._vlm_queried:
                self._cached_grasp_object = extract_target_from_task(self.task_description)
                self._vlm_queried = True
            elif gripper_changed:
                self._recorded_gripper = current_gripper

            overlay_key = (self._cached_grasp_object, self._cached_place_target)
            need_sam = (
                self._cached_overlay is None
                or self._cached_overlay_key != overlay_key
                or vlm_updated
                or gripper_changed
                or (self._policy_queries % self.sam_refresh_every == 0)
            )
            if need_sam:
                self._cached_overlay = detect_visual_prompt(
                    self.sam,
                    image,
                    self._cached_grasp_object,
                    self._cached_place_target,
                    threshold=self.sam_threshold,
                    mask_threshold=self.sam_mask_threshold,
                    batch_prompts=self.sam_batch_prompts,
                    top_score_only=True,
                )
                self._cached_overlay_key = overlay_key
                self._sam_queries += 1

            overlaid = apply_visual_prompt_overlay(image, self._cached_overlay)
            image_list = [self._resize(original_image), self._resize(overlaid)]
        else:
            image_list = [self._resize(image)]

        lang = self.task_description
        if self.action_instruction == "subtask":
            lang = subtask_instruction(
                self.task_description, self._subtasks, self._current_subtask_idx, self._subtasks_from_vlm
            )
        full_prompt = VP_INSTRUCTION_PREFIX + lang

        self._policy_queries += 1
        reply = self.policy_rpc.call(
            {
                "examples": [{"image": image_list, "lang": full_prompt}],
                "do_sample": False,
                "use_ddim": self.use_ddim,
                "num_ddim_steps": self.num_ddim_steps,
            }
        )
        normalized = reply["data"]["normalized_actions"][0]
        raw_actions = unnormalize_actions(normalized, self.action_norm_stats)
        if self.ensembler is not None:
            raw_actions = self.ensembler.ensemble_action(raw_actions)[None]
        elif self.action_stride > 1 and len(raw_actions) > 1:
            n_keep = min(self.action_stride, len(raw_actions))
            for i in range(1, n_keep):
                self._action_queue.append(raw_actions[i])

        return self._emit_step_action(raw_actions[0])

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        return {
            "mode": "vla",
            "policy": "vpvla",
            "subtasks": list(self._subtasks),
            "subtasks_from_vlm": self._subtasks_from_vlm,
            "action_stride": self.action_stride,
            "sam_refresh_every": self.sam_refresh_every,
            "policy_queries": self._policy_queries,
            "sam_queries": self._sam_queries,
            "handoff_used": self._handoff_used,
        }
