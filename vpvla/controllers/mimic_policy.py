"""mimic-video: its client keeps the pictures, the chunk and the target of the episode, and its server keeps nothing."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

from vpvla.config import PolicyConfig
from vpvla.policy_io import finger_opening
from vpvla.services.mimic_video import CONTROL_MODE, IMAGE_HORIZON, MimicClient

from .base import Episode, Frame, StepAction


@dataclass(frozen=True)
class MimicPolicyController:
    client: MimicClient
    settings: PolicyConfig

    def start(self, episode: Episode) -> MimicSession:
        """Drive the whole episode. The policy has no way to start in the middle of one."""
        if (mode := episode.first.robot.control_mode) != CONTROL_MODE:
            raise ValueError(f"mimic-video requires control mode {CONTROL_MODE!r}, got {mode!r}")
        return MimicSession(self, episode)


class MimicSession:
    """The policy in one episode: the last pictures, the rest of the action chunk, and the target it steers to."""

    def __init__(self, policy: MimicPolicyController, episode: Episode) -> None:
        self.policy, self.instruction = policy, episode.instruction
        self.pictures: deque[np.ndarray] = deque(maxlen=IMAGE_HORIZON)
        self.chunk: deque[tuple[np.ndarray, float]] = deque()  # hand pose and gripper command of each later step
        self.target = episode.first.robot.ee_pose[:3]  # where the controller's own target is
        self.steps = self.chunks = 0

    def step(self, frame: Frame) -> StepAction:
        self.steps += 1
        self.pictures.append(frame.rgb)
        position, quaternion = frame.robot.ee_pose[:3], frame.robot.ee_pose[3:]
        if not self.chunk:
            opening, execute = finger_opening(frame.robot.finger_mean), self.policy.settings.mimic_execute
            pictures = np.stack(self.pictures)
            targets, grips = self.policy.client.infer(pictures, position, quaternion, opening, self.instruction)
            if len(targets) < execute:
                raise ValueError(f"execute is {execute}, but a chunk has {len(targets)} actions")
            self.chunk.extend(list(zip(targets, (2.0 * grips - 1.0).tolist(), strict=True))[:execute])
            self.chunks += 1
        target, grip = self.chunk.popleft()
        move, turn, self.target = steer(target, position, quaternion, self.target)
        return StepAction(move, turn, grip)

    def result(self) -> dict[str, Any]:
        return {"driver": "mimic", "move": None, "first_step": 0, "steps": self.steps, "chunks": self.chunks}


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
