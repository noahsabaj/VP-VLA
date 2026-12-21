"""VP-VLA (QwenOFT + SAM 3.1 visual prompts + Qwen3-VL subtask tracker) Controller."""

from __future__ import annotations

import json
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
    return [p.strip() for p in re.split(r",\s*and\s*|,\s*|\s+and\s+", task.lower()) if p.strip()]


def euler_xyz_to_axangle(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic/extrinsic sxyz Euler angles -> axis * angle (matches transforms3d.euler.euler2axangle)."""
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    qw = cr * cp * cy + sr * sp * sy
    vec = np.array(
        [sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy], dtype=np.float64
    )
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * math.atan2(norm, qw)
    return (vec / norm) * (angle - 2.0 * math.pi if angle > math.pi else angle)


class AdaptiveEnsembler:
    """Cosine-similarity weighted temporal action ensembler from VP-VLA."""

    def __init__(self, pred_action_horizon: int = 7, adaptive_ensemble_alpha: float = 0.1) -> None:
        self.pred_action_horizon = pred_action_horizon
        self.action_history: deque[np.ndarray] = deque(maxlen=pred_action_horizon)
        self.adaptive_ensemble_alpha = adaptive_ensemble_alpha

    def reset(self) -> None:
        self.action_history.clear()

    def ensemble_action(self, cur_action: np.ndarray) -> np.ndarray:
        self.action_history.append(cur_action)
        n = len(self.action_history)
        curr = (
            np.stack(self.action_history)
            if cur_action.ndim == 1
            else np.stack([p[i] for i, p in zip(range(n - 1, -1, -1), self.action_history, strict=True)])
        )
        return self.combine(curr)

    def combine(self, curr: np.ndarray) -> np.ndarray:
        ref = curr[-1, :]
        cos_sim = np.sum(curr * ref, axis=1) / (np.linalg.norm(curr, axis=1) * np.linalg.norm(ref) + 1e-7)
        weights = np.exp(self.adaptive_ensemble_alpha * cos_sim)
        return np.sum((weights / weights.sum())[:, None] * curr, axis=0)


class AlignedEnsembler:
    """Average predictions for the same execution step even when the next query arrives early."""

    def __init__(self, horizon: int, alpha: float, *, gripper_only: bool = False):
        self.horizon = horizon
        self.mixer = AdaptiveEnsembler(horizon, alpha)
        self.gripper_only = gripper_only
        self.history: deque[tuple[int, np.ndarray]] = deque(maxlen=horizon)

    def reset(self):
        self.history.clear()

    def predict(self, step: int, actions: np.ndarray, stride: int) -> np.ndarray:
        if (self.history and step <= self.history[-1][0]) or not 0 < stride <= self.horizon:
            raise ValueError("Expected increasing query steps and a stride inside the forecast horizon")
        if actions.ndim != 2 or not len(actions) or actions.shape[1] != 7:
            raise ValueError("Expected a nonempty chunk of seven-dimensional actions")
        self.history.append((step, actions[: self.horizon].copy()))
        commands = []
        for offset in range(min(stride, len(actions))):
            t = step + offset
            rows = np.stack([chunk[t - origin] for origin, chunk in self.history if t - origin < len(chunk)])
            mixed = self.mixer.combine(rows)
            if self.gripper_only:
                mixed[:6] = actions[offset, :6]
            commands.append(mixed)
        return np.stack(commands)


def load_action_norm_stats(ckpt_path: str | Path, unnorm_key: str = "oxe_bridge") -> dict[str, Any]:
    """Read VP-VLA's dataset_statistics.json next to the checkpoint directory."""
    ckpt = Path(ckpt_path)
    for stats_path in (ckpt.parent.parent / "dataset_statistics.json", ckpt.parent / "dataset_statistics.json"):
        if stats_path.is_file():
            stats = json.loads(stats_path.read_text(encoding="utf-8"))
            if unnorm_key in stats:
                return stats[unnorm_key]["action"]
            if len(stats) == 1:
                return next(iter(stats.values()))["action"]
            raise KeyError(f"unnorm_key {unnorm_key!r} not found in {stats_path}; keys: {list(stats)}")
    from starVLA.model.tools import read_mode_config

    return read_mode_config(ckpt)[1][unnorm_key]["action"]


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
        action_aggregation: str = "legacy",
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
        if action_stride <= 0 or sam_refresh_every <= 0:
            raise ValueError("action_stride and sam_refresh_every must be positive")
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
        if action_instruction == "subtask" and not (self.sam and self.vlm and vlm_decompose_subtasks):
            raise ValueError("action_instruction='subtask' requires SAM, VLM, and vlm_decompose_subtasks=True")

        self.action_norm_stats = (
            action_norm_stats if action_norm_stats is not None else load_action_norm_stats(policy_ckpt_path, unnorm_key)
        )
        self.image_size = tuple(image_size)
        self.action_scale, self.use_ddim, self.num_ddim_steps = action_scale, use_ddim, num_ddim_steps
        self.action_stride, self.sam_refresh_every = int(action_stride), int(sam_refresh_every)
        if action_aggregation not in ("legacy", "aligned", "direct", "gripper"):
            raise ValueError("Unknown action aggregation mode")
        self.action_aggregation = action_aggregation
        self.aligned = None
        if action_aggregation in ("aligned", "gripper"):
            if not action_ensemble or self.action_stride > action_ensemble_horizon:
                raise ValueError("Aligned averaging needs an ensemble horizon at least as long as the stride")
            self.aligned = AlignedEnsembler(
                action_ensemble_horizon, adaptive_ensemble_alpha, gripper_only=action_aggregation == "gripper"
            )
        self.ensembler = (
            AdaptiveEnsembler(action_ensemble_horizon, adaptive_ensemble_alpha)
            if (action_aggregation == "legacy" and action_ensemble and self.action_stride == 1)
            else None
        )
        self.sam_threshold, self.sam_mask_threshold, self.sam_batch_prompts = (
            sam_threshold,
            sam_mask_threshold,
            sam_batch_prompts,
        )
        self.vlm_decompose_subtasks = vlm_decompose_subtasks
        self.vlm_query_on_gripper_change = vlm_query_on_gripper_change
        self.action_instruction = action_instruction
        self.episode_key = self.task_description = ""
        self._clear()

    def _clear(self) -> None:
        if self.ensembler is not None:
            self.ensembler.reset()
        if self.aligned is not None:
            self.aligned.reset()
        self._closed_queries = self._later_open = 0
        self._command_changes: list[tuple[int, str]] = []
        self._action_queue: deque[np.ndarray] = deque()
        self._cached_overlay: VisualPromptOverlay | None = None
        self._cached_overlay_key: tuple[str, str | None] | None = None
        self._sam_queries = self._policy_queries = self._current_subtask_idx = self._step_count = 0
        self._vlm_queried = self._subtasks_from_vlm = self._handoff_used = False
        self._cached_grasp_object = ""
        self._cached_place_target: str | None = None
        self._recorded_gripper = self._last_action_gripper = "OPEN"
        self._is_first_frame = True
        self._reference_image: np.ndarray | None = None
        self._subtasks: list[str] = []

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key, self.task_description = episode_key, instruction
        self._clear()
        vlm_subtasks = self.vlm.decompose_task(instruction) if (self.vlm_decompose_subtasks and self.vlm) else []
        if vlm_subtasks:
            self._subtasks, self._subtasks_from_vlm = vlm_subtasks, True
        else:
            self._subtasks = parse_explicit_task(instruction) or [instruction]

    def reset_with_first_look(
        self, episode_key: str, instruction: str, first_look_stats: dict[str, Any], frame0: np.ndarray
    ) -> None:
        """Initialize episode reusing Planner First Look's frame-0 VLM plan (zero duplicate VLM calls)."""
        vlm_plan = first_look_stats.get("vlm_plan")
        steps = vlm_plan.get("steps") if isinstance(vlm_plan, dict) and vlm_plan.get("feasible") else None
        obj = str(steps[0].get("object") or "").strip() if steps else ""
        if not obj:
            self.reset(episode_key, instruction)
            return
        tgt = str(steps[0].get("target") or "").strip() or None
        self.reset_for_subtask(episode_key, instruction, obj, tgt, frame0)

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
        self.episode_key, self.task_description = episode_key, atomic_instruction
        self._clear()
        self._cached_grasp_object, self._cached_place_target = grasp_object, place_target
        self._is_first_frame, self._reference_image = False, frame.copy()
        self._vlm_queried = self._subtasks_from_vlm = self._handoff_used = True
        self._subtasks = (
            [f"pick up the {grasp_object}", f"place the {grasp_object} on the {place_target}"]
            if place_target
            else [f"pick up the {grasp_object}"]
        )
        if holding:
            self._recorded_gripper = self._last_action_gripper = "CLOSED"
            if len(self._subtasks) > 1:
                self._current_subtask_idx = 1

    def _call_policy(self, images: list[np.ndarray], prompt: str) -> np.ndarray:
        reply = self.policy_rpc.call(
            {
                "examples": [{"image": images, "lang": prompt}],
                "do_sample": False,
                "use_ddim": self.use_ddim,
                "num_ddim_steps": self.num_ddim_steps,
            }
        )
        return unnormalize_actions(reply["data"]["normalized_actions"][0], self.action_norm_stats)

    def _detect_overlay(self, image: np.ndarray, grasp_object: str, place_target: str | None) -> VisualPromptOverlay:
        assert self.sam is not None
        return detect_visual_prompt(
            self.sam,
            image,
            grasp_object,
            place_target,
            threshold=self.sam_threshold,
            mask_threshold=self.sam_mask_threshold,
            batch_prompts=self.sam_batch_prompts,
            top_score_only=True,
        )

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
        resized_orig = self._resize(obs.rgb)
        has_vp = self.sam is not None and bool(grasp_object)
        if has_vp:
            overlaid = apply_visual_prompt_overlay(obs.rgb, self._detect_overlay(obs.rgb, grasp_object, place_target))
            vp_images, null_images = [resized_orig, self._resize(overlaid)], [resized_orig, resized_orig]
        else:
            vp_images = null_images = [resized_orig]

        raw_vp = self._call_policy(vp_images, VP_INSTRUCTION_PREFIX + obs.instruction)
        steps_k = min(3, len(raw_vp))
        disp_vp = raw_vp[:steps_k, :3].sum(axis=0)
        move_norm = float(np.linalg.norm(disp_vp))
        align = 0.0
        if grasp_xyz is not None and move_norm > 1e-6:
            to_obj = np.asarray(grasp_xyz, dtype=np.float64) - np.asarray(obs.robot.ee_pose[:3], dtype=np.float64)
            dist = float(np.linalg.norm(to_obj))
            if dist > 1e-6:
                align = float(np.clip(np.dot(disp_vp, to_obj) / (move_norm * dist), -1.0, 1.0))

        out: dict[str, float] = {
            "vla_target_align": align,
            "vla_move_norm": move_norm,
            "vla_chunk_disp_var": float(np.var(raw_vp[:, :3], axis=0).mean()) if len(raw_vp) > 1 else 0.0,
        }
        if counterfactual and has_vp:
            raw_null = self._call_policy(null_images, VP_INSTRUCTION_PREFIX)
            out["vla_vp_sensitivity"] = float(np.linalg.norm(raw_vp[:steps_k, :3] - raw_null[:steps_k, :3]))
        return out

    def _resize(self, image: np.ndarray) -> np.ndarray:
        import cv2

        return cv2.resize(image, self.image_size, interpolation=cv2.INTER_AREA)

    def _emit_step_action(self, action_row: np.ndarray) -> StepAction:
        world_raw = np.asarray(action_row[:3], dtype=np.float64)
        rot_euler = np.asarray(action_row[3:6], dtype=np.float64)
        open_grip = float(action_row[6])
        command = "OPEN" if open_grip > GRIPPER_OPEN_THRESHOLD else "CLOSED"
        if self.action_aggregation != "legacy" and self._last_action_gripper != command:
            self._command_changes.append((self._step_count, command))
        self._last_action_gripper = command
        return StepAction(
            world_vector=world_raw * self.action_scale,
            rot_axangle=euler_xyz_to_axangle(*map(float, rot_euler)) * self.action_scale,
            gripper=1.0 if open_grip > 0.5 else -1.0,
            terminate=False,
            raw={"world_vector": world_raw, "rotation_delta": rot_euler, "open_gripper": np.array([open_grip])},
        )

    def step(self, obs: Observation) -> StepAction:
        if obs.instruction != self.task_description:
            self.reset(self.episode_key, obs.instruction)
        self._step_count += 1

        gripper_changed = self._last_action_gripper != self._recorded_gripper
        if self._action_queue and not (gripper_changed and self.vlm_query_on_gripper_change):
            return self._emit_step_action(self._action_queue.popleft())
        self._action_queue.clear()

        image = obs.rgb
        if self.sam is not None:
            original_image = image.copy()
            current_gripper = self._last_action_gripper
            should_query_vlm = self.vlm is not None and (
                (self._is_first_frame or gripper_changed) if self.vlm_query_on_gripper_change else not self._vlm_queried
            )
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
                    self._is_first_frame, self._reference_image, self._vlm_queried = False, image.copy(), True
                    if not self._cached_grasp_object:
                        self._cached_grasp_object = extract_target_from_task(self.task_description)
                elif gripper_changed:
                    if vlm_res.get("decision") == "proceed" and self._current_subtask_idx + 1 < len(self._subtasks):
                        self._current_subtask_idx += 1
                        self._reference_image = image.copy()
                        logging.debug("VLM proceeded to subtask %d", self._current_subtask_idx)
                    self._recorded_gripper = current_gripper
            elif self.vlm is None and not self._vlm_queried:
                self._cached_grasp_object, self._vlm_queried = extract_target_from_task(self.task_description), True
            elif gripper_changed:
                self._recorded_gripper = current_gripper

            overlay_key = (self._cached_grasp_object, self._cached_place_target)
            if (
                self._cached_overlay is None
                or self._cached_overlay_key != overlay_key
                or vlm_updated
                or gripper_changed
                or (self._policy_queries % self.sam_refresh_every == 0)
            ):
                self._cached_overlay = self._detect_overlay(image, *overlay_key)
                self._cached_overlay_key = overlay_key
                self._sam_queries += 1

            overlaid = apply_visual_prompt_overlay(image, self._cached_overlay)
            image_list = [self._resize(original_image), self._resize(overlaid)]
        else:
            # Consume the gripper transition even when there is no visual prompt tracker.
            self._recorded_gripper = self._last_action_gripper
            image_list = [self._resize(image)]

        lang = (
            subtask_instruction(
                self.task_description, self._subtasks, self._current_subtask_idx, self._subtasks_from_vlm
            )
            if self.action_instruction == "subtask"
            else self.task_description
        )
        self._policy_queries += 1
        raw_actions = self._call_policy(image_list, VP_INSTRUCTION_PREFIX + lang)
        if self.action_aggregation != "legacy" and self._last_action_gripper == "CLOSED":
            self._closed_queries += 1
            opens = raw_actions[:7, 6] > GRIPPER_OPEN_THRESHOLD
            if not opens[: self.action_stride].any() and opens[self.action_stride :].any():
                self._later_open += 1
        if self.aligned is not None:
            raw_actions = self.aligned.predict(self._step_count, raw_actions, self.action_stride)
        if self.ensembler is not None:
            raw_actions = self.ensembler.ensemble_action(raw_actions)[None]
        elif self.action_stride > 1 and len(raw_actions) > 1:
            self._action_queue.extend(raw_actions[1 : min(self.action_stride, len(raw_actions))])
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
            **(
                {
                    "action_aggregation": self.action_aggregation,
                    "command_changes": self._command_changes,
                    "closed_queries": self._closed_queries,
                    "later_open": self._later_open,
                }
                if self.action_aggregation != "legacy"
                else {}
            ),
        }
