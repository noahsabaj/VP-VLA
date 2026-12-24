"""What a controller gets and returns: an episode, its frames, the moves of its plan, and one proposed command per frame.

A controller holds models and settings. `start` gives a new session for each episode, and all that changes during the
episode lives in that session, so nothing has to be cleared between episodes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol

import numpy as np

GRIPPER_OPEN = 1.0
GRIPPER_CLOSED = -1.0
MIN_GRIP_M = 0.0165  # mean finger position below which closed fingers hold nothing


@dataclass(frozen=True)
class StepAction:
    """A proposed 7-DOF delta command."""

    world_vector: np.ndarray  # (3,) float64 delta translation
    rot_axangle: np.ndarray  # (3,) float64 delta axis-angle rotation
    gripper: float = GRIPPER_OPEN  # +1.0 open, -1.0 closed
    terminate: bool = False

    @property
    def closed(self) -> bool:
        return self.gripper < 0.0

    def to_env_vector(self) -> np.ndarray:
        return np.concatenate([self.world_vector, self.rot_axangle, [self.gripper]]).astype(np.float64)

    @classmethod
    def hold(cls, gripper: float = GRIPPER_OPEN, *, terminate: bool = False) -> StepAction:
        return cls(np.zeros(3), np.zeros(3), gripper, terminate)


@dataclass(frozen=True)
class Executed:
    """The command that the robot carried out between the previous frame and this one. Only the simulator makes it."""

    action: StepAction


@dataclass(frozen=True)
class DepthImage:
    """One calibrated depth picture in the robot base frame, with the errors of the episode's camera."""

    depth: np.ndarray  # (H, W) float64 meters, 0 where nothing was measured
    intrinsic: np.ndarray  # (3, 3) float64
    base_from_cam: np.ndarray  # (4, 4) float64


@dataclass(frozen=True)
class RobotState:
    """Proprioceptive robot state in the robot base frame."""

    qpos: np.ndarray  # (8,) float64 joint positions (6 arm + 2 fingers)
    target_pose: np.ndarray  # (7,) float64 [x, y, z, qw, qx, qy, qz] controller target pose
    ee_pose: np.ndarray  # (7,) float64 [x, y, z, qw, qx, qy, qz] measured TCP pose
    finger_mean: float  # mean finger joint position (m)
    control_mode: str


@dataclass(frozen=True)
class SimTruth:
    """What only a simulator knows. It goes into the records and never controls the arm."""

    grasp_object: dict[str, Any] | None
    place_target: dict[str, Any] | None
    touches: Callable[[bool], bool]  # whether the arm touches anything it does not carry


@dataclass(frozen=True)
class Frame:
    """What the robot sees at one control step. Frame 0 comes before the first command."""

    step: int
    rgb: np.ndarray  # (H, W, 3) uint8 with the noise of the episode's camera
    robot: RobotState
    last: Executed | None
    look: Callable[[], DepthImage]  # takes a depth picture, and each one has new pixel noise
    look_aside: Callable[[bool], DepthImage]  # a second one from 7 cm beside it, True: with the target's missing pixels
    truth: SimTruth

    @property
    def holding(self) -> bool:
        """Whether the fingers rest on something: the last command closed them, and they did not meet."""
        return self.last is not None and self.last.action.closed and self.robot.finger_mean >= MIN_GRIP_M


@dataclass(frozen=True)
class Episode:
    """What is fixed when the simulator resets."""

    key: str
    instruction: str
    first: Frame

    @property
    def home(self) -> np.ndarray:
        """Orientation [w, x, y, z] of the hand before the first command."""
        return self.first.robot.target_pose[3:]


class Point(NamedTuple):
    """A pixel, and the frame it was marked on."""

    x: float
    y: float
    step: int


@dataclass(frozen=True)
class Ref:
    """How a plan names a thing: a phrase, and maybe a point on it."""

    phrase: str
    point: Point | None = None

    def seen_at(self, step: int) -> Ref:
        """The same thing, with its point taken as exact on a later frame."""
        return Ref(self.phrase, self.point and self.point._replace(step=step))


@dataclass(frozen=True)
class Move:
    """One pick-and-place move of a plan."""

    index: int
    object: Ref
    target: Ref | None

    @property
    def instruction(self) -> str:
        return (
            f"put the {self.object.phrase} on the {self.target.phrase}"
            if self.target
            else f"pick up the {self.object.phrase}"
        )


class Session(Protocol):
    """One controller at work in one episode, from the frame it was started on."""

    def step(self, frame: Frame) -> StepAction:
        """The command for this frame."""

    def result(self) -> dict[str, Any]: ...


class Controller(Protocol):
    """Drives whole episodes."""

    def start(self, episode: Episode) -> Session: ...
