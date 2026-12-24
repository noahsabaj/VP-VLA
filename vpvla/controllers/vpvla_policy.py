"""VP-VLA: QwenOFT, visual prompts that SAM 3.1 finds, and a Qwen3-VL that tracks the subtasks."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from vpvla.config import PolicyConfig
from vpvla.policy_io import LOOKAHEAD, MOTION, ActionRange, decode_action, policy_input, resize_for_serving
from vpvla.services.policy import PolicyClient
from vpvla.services.sam31 import SAMClient
from vpvla.services.visual_prompts import (
    VisualPromptOverlay,
    apply_visual_prompt_overlay,
    detect_visual_prompt,
    extract_target_from_task,
    split_subtasks,
)
from vpvla.services.vlm import VLMClient, clean_mark

from .base import Episode, Frame, Move, StepAction

ALPHA = 0.1  # of the averaging over chunks


def mix_forecasts(rows: np.ndarray) -> np.ndarray:
    """VP-VLA's average of several forecasts of one command. The newest is last, and similar ones weigh more."""
    cos_sim = np.sum(rows * rows[-1], axis=1) / (np.linalg.norm(rows, axis=1) * np.linalg.norm(rows[-1]) + 1e-7)
    weights = np.exp(ALPHA * cos_sim)
    return np.sum((weights / weights.sum())[:, None] * rows, axis=0)


@dataclass(frozen=True)
class VpvlaPolicyController:
    """The clients and settings of the policy."""

    client: PolicyClient
    sam: SAMClient
    vlm: VLMClient
    actions: ActionRange
    settings: PolicyConfig

    @property
    def averages(self) -> bool:
        """Whether forecasts are averaged. The original way needs a query at every step, and equals the aligned one."""
        mode = self.settings.action_aggregation
        return mode in ("aligned", "gripper") or (mode == "legacy" and self.settings.action_stride == 1)

    def start(self, episode: Episode) -> VpvlaSession:
        """Drive the whole episode. The policy's own VLM splits the task and names the things in it."""
        found = self.vlm.decompose_task(episode.instruction)
        subtasks = found or split_subtasks(episode.instruction.lower())
        return VpvlaSession(self, episode.first, episode.instruction, subtasks, bool(found), None)

    def start_move(self, frame: Frame, move: Move, instruction: str, *, holding: bool) -> VpvlaSession:
        """Drive one move. The VLM is told nothing about later ones, which others may do.

        With `holding` the planner has grasped the object, so the move begins with placing it.
        """
        subtasks = [f"pick up the {move.object.phrase}"]
        if move.target:
            subtasks.append(f"place the {move.object.phrase} on the {move.target.phrase}")
        session = VpvlaSession(self, frame, instruction, subtasks, True, move)
        if holding:
            session.told_gripper, session.current = "CLOSED", len(subtasks) - 1
        return session


class VpvlaSession:
    """The policy at work from one frame on, with a known `move` or with what its VLM finds in the pictures."""

    def __init__(
        self,
        policy: VpvlaPolicyController,
        frame: Frame,
        instruction: str,
        subtasks: list[str],
        subtasks_from_vlm: bool,
        move: Move | None,
    ) -> None:
        self.policy, self.settings = policy, policy.settings
        self.first_step, self.instruction, self.move = frame.step, instruction, move
        self.subtasks, self.subtasks_from_vlm, self.current = subtasks, subtasks_from_vlm, 0
        self.marks: tuple[str, str | None] = ("", None)  # phrases of the object and the target to mark
        self.reference: np.ndarray | None = None  # the picture at the start of the current subtask
        if move is not None:
            self.marks, self.reference = (move.object.phrase, move.target and move.target.phrase), frame.rgb
        self.told_gripper = "OPEN"  # the state that the subtask tracking has seen last
        self.overlay: VisualPromptOverlay | None = None
        self.chunks: deque[tuple[int, np.ndarray]] = deque(maxlen=LOOKAHEAD)
        self.queue: deque[np.ndarray] = deque()
        self.steps = self.policy_queries = self.sam_queries = 0

    def step(self, frame: Frame) -> StepAction:
        self.steps += 1
        gripper = self.told_gripper  # a hand that someone else left closed is not a change that this policy made
        if frame.step > self.first_step:
            gripper = "CLOSED" if frame.last.action.closed else "OPEN"
        changed = gripper != self.told_gripper
        if changed or not self.queue:
            self.queue = deque(self._query(frame, gripper, changed))
        return StepAction(*decode_action(self.queue.popleft()))

    def _query(self, frame: Frame, gripper: str, changed: bool) -> np.ndarray:
        """Commands for the next `action_stride` steps."""
        track = changed or self.reference is None
        if track:
            self._track_subtask(frame, gripper, changed)
        if track or self.policy_queries % self.settings.sam_refresh_every == 0:
            self.overlay = detect_visual_prompt(self.policy.sam, frame.rgb, *self.marks)
            self.sam_queries += 1
        marked = apply_visual_prompt_overlay(frame.rgb, self.overlay)
        self.policy_queries += 1
        example = policy_input(frame.rgb, marked, self.instruction, resize_for_serving)
        chunk = self.policy.actions.unnormalize(self.policy.client.predict(example))
        stride = self.settings.action_stride
        return self._average(frame.step, chunk, stride) if self.policy.averages else chunk[:stride]

    def _track_subtask(self, frame: Frame, gripper: str, changed: bool) -> None:
        """Ask the VLM what to mark now, and after a change of the gripper also whether the next subtask begins."""
        later = self.subtasks[self.current + 1 :]
        answer = self.policy.vlm.detect_subtask(
            reference_image=self.reference,
            current_image=frame.rgb,
            task_description=self.instruction,
            current_subtask=self.subtasks[self.current],
            next_subtask=later[0] if later else None,
            gripper_state=gripper,
            gripper_state_changed=changed,
            previous_gripper_state=self.told_gripper if changed else None,
        )
        thing = clean_mark(answer.get("target_object")) or self.marks[0]
        target = clean_mark(answer.get("target_location")) or self.marks[1]
        if self.reference is None:
            thing = thing or extract_target_from_task(self.instruction)
            self.reference = frame.rgb
        elif answer.get("decision") == "proceed" and later:
            self.current += 1
            self.reference = frame.rgb
        self.marks, self.told_gripper = (thing, target), gripper

    def _average(self, step: int, chunk: np.ndarray, stride: int) -> np.ndarray:
        """Average what this chunk and earlier ones forecast for the same step."""
        self.chunks.append((step, chunk[:LOOKAHEAD]))
        commands = []
        for t in range(step, step + min(stride, len(chunk))):
            mixed = mix_forecasts(np.stack([c[t - origin] for origin, c in self.chunks if t - origin < len(c)]))
            if self.settings.action_aggregation == "gripper":
                mixed[: len(MOTION)] = chunk[t - step, : len(MOTION)]
            commands.append(mixed)
        return np.stack(commands)

    def result(self) -> dict[str, Any]:
        return {
            "driver": "vpvla",
            "move": self.move and self.move.index,
            "first_step": self.first_step,
            "steps": self.steps,
            "instruction": self.instruction,
            "subtasks": self.subtasks,
            "subtasks_from_vlm": self.subtasks_from_vlm,
            "policy_queries": self.policy_queries,
            "sam_queries": self.sam_queries,
        }
