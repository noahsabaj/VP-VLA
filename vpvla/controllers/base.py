"""Unified Controller protocol and simulator-agnostic observation/action types."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

GRIPPER_OPEN = 1.0
GRIPPER_CLOSED = -1.0


@dataclass
class CameraObservation:
    """Calibrated RGB-D camera snapshot expressed in the robot base frame."""

    rgb: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float64 meters
    intrinsic: np.ndarray  # (3, 3) float64
    base_from_cam: np.ndarray  # (4, 4) float64
    actor_seg: np.ndarray | None = None  # (H, W) int actor IDs (optional; used for demo recording only)


@dataclass
class RobotState:
    """Proprioceptive robot state in the robot base frame."""

    qpos: np.ndarray  # (8,) float64 joint positions (6 arm + 2 fingers)
    target_pose: np.ndarray  # (7,) float64 [x, y, z, qw, qx, qy, qz] controller target pose
    ee_pose: np.ndarray  # (7,) float64 [x, y, z, qw, qx, qy, qz] measured TCP pose in base frame
    finger_mean: float  # mean finger joint position (m)
    control_mode: str = ""
    robot_link_ids: tuple[int, ...] = ()


@dataclass
class SimTruth:
    """Optional simulator ground-truth hooks (debugging target_source='sim', missing depth, and transit contact)."""

    grasp_object: dict[str, Any] | None = None
    place_target: dict[str, Any] | None = None
    check_transit_contact: Callable[[bool], bool] | None = None
    target_actor_ids: tuple[int, ...] = ()


@dataclass
class Observation:
    """Typed per-step input passed from the evaluator to any Controller."""

    rgb: np.ndarray  # (H, W, 3) uint8 RGB image (post RGBNoise if active)
    camera: CameraObservation
    robot: RobotState
    instruction: str
    step_info: dict[str, Any] | None = None  # simulator info from previous step (None at step 0)
    sim_truth: SimTruth | None = None
    acquire_side_view: Callable[[], CameraObservation] | None = None


@dataclass
class StepAction:
    """Normalized 7-DOF delta command returned by any Controller."""

    world_vector: np.ndarray  # (3,) float64 delta translation
    rot_axangle: np.ndarray  # (3,) float64 delta axis-angle rotation
    gripper: float = GRIPPER_OPEN  # +1.0 open, -1.0 closed
    terminate: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    def to_env_vector(self) -> np.ndarray:
        return np.concatenate(
            [
                np.asarray(self.world_vector, dtype=np.float64).reshape(3),
                np.asarray(self.rot_axangle, dtype=np.float64).reshape(3),
                np.array([float(self.gripper)], dtype=np.float64),
            ]
        )

    def to_action_dict(self) -> dict[str, np.ndarray]:
        return {
            "world_vector": np.asarray(self.world_vector, dtype=np.float64).reshape(3),
            "rot_axangle": np.asarray(self.rot_axangle, dtype=np.float64).reshape(3),
            "gripper": np.array([float(self.gripper)], dtype=np.float64),
            "terminate_episode": np.array([1.0 if self.terminate else 0.0], dtype=np.float64),
        }

    @classmethod
    def hold(cls, gripper: float = GRIPPER_OPEN, *, terminate: bool = False) -> StepAction:
        zero = np.zeros(3, dtype=np.float64)
        return cls(
            world_vector=zero,
            rot_axangle=zero.copy(),
            gripper=gripper,
            terminate=terminate,
            raw={
                "world_vector": zero,
                "rotation_delta": zero.copy(),
                "open_gripper": np.array([1.0 if gripper > 0 else 0.0]),
            },
        )


class Controller(Protocol):
    """Uniform interface implemented by every policy, planner, agent, and meta-controller."""

    def reset(self, episode_key: str, instruction: str) -> None: ...

    def step(self, obs: Observation) -> StepAction: ...

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]: ...
