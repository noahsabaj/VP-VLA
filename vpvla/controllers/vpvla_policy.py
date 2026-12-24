"""VP-VLA (QwenOFT + SAM 3.1 visual prompts + Qwen3-VL subtask tracker) Controller."""

from __future__ import annotations

import logging
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.policy_io import GRIPPER, LOOKAHEAD, ActionRange, decode_action, policy_input, resize_for_serving
from vpvla.services.rpc import RpcClient
from vpvla.services.sam31 import SAMClient
from vpvla.services.visual_prompts import (
    VisualPromptOverlay,
    apply_visual_prompt_overlay,
    detect_visual_prompt,
    extract_target_from_task,
    split_subtasks,
)
from vpvla.services.vlm import VLMClient, clean_mark

from .base import Observation, StepAction


class AdaptiveEnsembler:
    """Cosine-similarity weighted temporal action ensembler from VP-VLA."""

    def __init__(self, pred_action_horizon: int = LOOKAHEAD, adaptive_ensemble_alpha: float = 0.1) -> None:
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
                mixed[:GRIPPER] = actions[offset, :GRIPPER]
            commands.append(mixed)
        return np.stack(commands)


class VpvlaPolicyController:
    """VP-VLA learned policy controller for WidowX Bridge tasks."""

    def __init__(
        self,
        action_range: ActionRange,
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
        action_ensemble: bool = True,
        action_ensemble_horizon: int = LOOKAHEAD,
        adaptive_ensemble_alpha: float = 0.1,
        action_stride: int = 1,
        action_aggregation: str = "legacy",
        sam_refresh_every: int = 1,
        sam_threshold: float = 0.5,
        sam_mask_threshold: float = 0.5,
    ) -> None:
        if action_stride <= 0 or sam_refresh_every <= 0:
            raise ValueError("action_stride and sam_refresh_every must be positive")
        self.policy_rpc = policy_rpc or RpcClient(host, port, unix_socket=unix_socket, meter_kind="vla")
        self.sam = (
            sam_client
            if sam_client is not None
            else (SAMClient(host, sam_port, unix_socket=sam_unix_socket) if (sam_port or sam_unix_socket) else None)
        )
        self.vlm = (
            vlm_client
            if vlm_client is not None
            else (VLMClient(host, vlm_port, unix_socket=vlm_unix_socket) if (vlm_port or vlm_unix_socket) else None)
        )
        self.action_range = action_range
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
        self.sam_threshold, self.sam_mask_threshold = sam_threshold, sam_mask_threshold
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
        vlm_subtasks = self.vlm.decompose_task(instruction) if self.vlm else []
        if vlm_subtasks:
            self._subtasks, self._subtasks_from_vlm = vlm_subtasks, True
        else:
            self._subtasks = split_subtasks(instruction.lower())

    def reset_with_first_look(
        self, episode_key: str, instruction: str, first_look_stats: dict[str, Any], frame0: np.ndarray
    ) -> None:
        """Initialize episode reusing Planner First Look's frame-0 VLM plan (zero duplicate VLM calls)."""
        vlm_plan = first_look_stats.get("vlm_plan")
        steps = vlm_plan.get("steps") if isinstance(vlm_plan, dict) and vlm_plan.get("feasible") else None
        obj = clean_mark(steps[0].get("object")) if steps else None
        if not obj:
            self.reset(episode_key, instruction)
            return
        self.reset_for_subtask(episode_key, instruction, obj, clean_mark(steps[0].get("target")), frame0)

    def reset_for_subtask(
        self,
        episode_key: str,
        instruction: str,
        grasp_object: str,
        place_target: str | None,
        frame: np.ndarray,
        *,
        holding: bool = False,
    ) -> None:
        """Start at one move of a known plan."""
        self.episode_key, self.task_description = episode_key, instruction
        self._clear()
        self._cached_grasp_object, self._cached_place_target = grasp_object, place_target
        self._is_first_frame, self._reference_image = False, frame.copy()
        self._vlm_queried = self._subtasks_from_vlm = self._handoff_used = True
        self._subtasks.append(f"pick up the {grasp_object}")
        if place_target:
            self._subtasks.append(f"place the {grasp_object} on the {place_target}")
        if holding:
            self._recorded_gripper = self._last_action_gripper = "CLOSED"
            if place_target:
                self._current_subtask_idx = 1

    def _call_policy(self, frame: np.ndarray, marked: np.ndarray, text: str) -> np.ndarray:
        reply = self.policy_rpc.call({"examples": [policy_input(frame, marked, text, resize_for_serving)]})
        return self.action_range.unnormalize(reply["data"]["normalized_actions"][0])

    def _detect_overlay(self, image: np.ndarray, grasp_object: str, place_target: str | None) -> VisualPromptOverlay:
        assert self.sam is not None
        return detect_visual_prompt(
            self.sam,
            image,
            grasp_object,
            place_target,
            threshold=self.sam_threshold,
            mask_threshold=self.sam_mask_threshold,
        )

    def _emit_step_action(self, action_row: np.ndarray) -> StepAction:
        world_vector, rot_axangle, gripper = decode_action(action_row)
        command = "OPEN" if gripper > 0 else "CLOSED"
        if self.action_aggregation != "legacy" and self._last_action_gripper != command:
            self._command_changes.append((self._step_count, command))
        self._last_action_gripper = command
        return StepAction(world_vector, rot_axangle, gripper)

    def step(self, obs: Observation) -> StepAction:
        if obs.instruction != self.task_description:
            self.reset(self.episode_key, obs.instruction)
        self._step_count += 1

        gripper_changed = self._last_action_gripper != self._recorded_gripper
        if self._action_queue and not gripper_changed:
            return self._emit_step_action(self._action_queue.popleft())
        self._action_queue.clear()

        image = obs.rgb
        if self.sam is not None:
            current_gripper = self._last_action_gripper
            vlm_updated = False
            if self.vlm is not None and (self._is_first_frame or gripper_changed):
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
                if obj := clean_mark(vlm_res.get("target_object")):
                    self._cached_grasp_object = obj
                if target := clean_mark(vlm_res.get("target_location")):
                    self._cached_place_target = target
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

            marked = apply_visual_prompt_overlay(image, self._cached_overlay)
        else:
            # Consume the gripper transition even when there is no visual prompt tracker.
            self._recorded_gripper = self._last_action_gripper
            marked = image

        self._policy_queries += 1
        raw_actions = self._call_policy(image, marked, self.task_description)
        if self.action_aggregation != "legacy" and self._last_action_gripper == "CLOSED":
            self._closed_queries += 1
            opens = raw_actions[:LOOKAHEAD, GRIPPER] > 0.5
            if not opens[: self.action_stride].any() and opens[self.action_stride :].any():
                self._later_open += 1
        if self.aligned is not None:
            raw_actions = self.aligned.predict(self._step_count, raw_actions, self.action_stride)
        if self.ensembler is not None:
            raw_actions = self.ensembler.ensemble_action(raw_actions)[None]
        elif self.action_stride > 1 and len(raw_actions) > 1:
            self._action_queue.extend(raw_actions[1 : min(self.action_stride, len(raw_actions))])
        return self._emit_step_action(raw_actions[0])

    def stats(self) -> dict[str, int]:
        """Query counts since the last reset."""
        return {"policy_queries": self._policy_queries, "sam_queries": self._sam_queries}

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        return {
            "mode": "vla",
            "policy": "vpvla",
            "subtasks": list(self._subtasks),
            "subtasks_from_vlm": self._subtasks_from_vlm,
            "action_stride": self.action_stride,
            "sam_refresh_every": self.sam_refresh_every,
            **self.stats(),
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
