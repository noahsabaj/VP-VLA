"""mimic-video Controller. It keeps the pictures, the chunk and the target of the episode, and its server nothing."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from vpvla.policy_io import finger_opening
from vpvla.services.mimic_video import CONTROL_MODE, IMAGE_HORIZON, MimicClient

from .base import Observation, StepAction


class MimicPolicyController:
    """Learned world-action-model controller communicating with `vpvla.services.mimic_video`."""

    def __init__(self, client: MimicClient, *, execute: int) -> None:
        self.client, self.execute = client, execute
        self.reset("", "")

    def reset(self, episode_key: str, instruction: str) -> None:
        self.task_description = instruction
        self.chunks = 0
        self._pictures: deque[np.ndarray] = deque(maxlen=IMAGE_HORIZON)
        self._chunk: deque[tuple[np.ndarray, float]] = deque()  # hand pose and gripper command of each later step
        self._target: np.ndarray | None = None  # where the controller's own target is

    def step(self, obs: Observation) -> StepAction:
        if obs.robot.control_mode and obs.robot.control_mode != CONTROL_MODE:
            raise ValueError(f"mimic-video requires control mode {CONTROL_MODE!r}, got {obs.robot.control_mode!r}")
        if obs.instruction != self.task_description:
            self.reset("", obs.instruction)
        self._pictures.append(obs.rgb)
        position, quaternion = obs.robot.ee_pose[:3], obs.robot.ee_pose[3:]
        if not self._chunk:
            opening = finger_opening(obs.robot.finger_mean)
            pictures = np.stack(self._pictures)
            targets, grips = self.client.infer(pictures, position, quaternion, opening, self.task_description)
            if len(targets) < self.execute:
                raise ValueError(f"execute is {self.execute}, but a chunk has {len(targets)} actions")
            self._chunk.extend(list(zip(targets, (2.0 * grips - 1.0).tolist(), strict=True))[: self.execute])
            self.chunks += 1
        target, grip = self._chunk.popleft()
        previous = position if self._target is None else self._target
        move, turn, self._target = steer(target, position, quaternion, previous)
        return StepAction(move, turn, grip)

    def stats(self) -> dict[str, int]:
        """Query counts since the last reset."""
        return {"chunks": self.chunks}

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        return {"mode": "vla", "policy": "mimic_video", **self.stats()}


def steer(
    target: np.ndarray, position: np.ndarray, quaternion: np.ndarray, previous: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Motion of the controller's own target from `previous` to `target`, and its new position.

    The arithmetic and its precision are mimic-video's.
    """
    from scipy.spatial.transform import Rotation

    measured = Rotation.from_quat(quaternion, scalar_first=True).as_matrix().astype(np.float32)
    turn = Rotation.from_matrix(target[:3, :3] @ measured.T).as_rotvec().astype(np.float32) / np.float32(np.pi / 2)
    if (norm := np.linalg.norm(turn)) > 1.0:
        turn /= norm
    applied = Rotation.from_rotvec(np.float32(np.pi / 2) * turn).as_matrix()
    here = np.asarray(position, dtype=np.float32)
    move = target[:3, 3] - applied @ previous + (applied - np.eye(3, dtype=np.float32)) @ here
    return np.asarray(move, np.float64), np.asarray(turn, np.float64), applied @ previous + here + move - applied @ here
