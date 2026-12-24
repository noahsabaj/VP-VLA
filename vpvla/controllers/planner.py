"""The motion-planning controller: a task plan, SAM 3.1 to find things in the depth picture, and MPlib to move."""

from __future__ import annotations

import time
import zlib
from collections.abc import Generator
from dataclasses import dataclass
from typing import Any

import numpy as np

from vpvla.config import PlannerConfig
from vpvla.sim.timing import METER

from .base import GRIPPER_CLOSED, GRIPPER_OPEN, Episode, Frame, Move, Ref, StepAction
from .geometry import (
    CameraView,
    corridor_points,
    ee_delta_action,
    grasp_orientation,
    interpolate_poses,
    path_length,
    rotation_angle,
)
from .motion import MAX_STEP_POS, MAX_STEP_ROT, WORKSPACE, MPlibPlanner, RobotSpheres, plan_waypoints
from .perception import LocatedObject, ObjectLocalizer
from .task_planners import TaskPlanner

PREGRASP_HEIGHT_M, PLACE_HEIGHT_M = 0.06, 0.05
GRASP_RETRIES = 1
RETRY_PERTURB_M, RETRY_LOWER_Z_M = 0.015, 0.005
SETTLE_STEPS, SETTLE_TOL_M = 3, 0.01
GRIP_STEPS = 5  # and one more, during which the next motion is planned
CARRIED_RADIUS_M = 0.08  # around the tool point, where the depth picture shows the object in the hand

Steps = Generator[StepAction | None, Frame, Frame]


def command(frame: Frame, gripper: float, pose: np.ndarray | None = None, *, terminate: bool = False) -> StepAction:
    """Move the arm controller's target to `pose`, or keep it where it is."""
    target = frame.robot.target_pose
    return StepAction(
        *ee_delta_action(target, target if pose is None else pose, frame.robot.ee_pose[:3]), gripper, terminate
    )


@dataclass(frozen=True)
class PickAndPlaceController:
    """Models and settings of the planner. Drives an episode alone, or one move at a time for a selector."""

    mplib: MPlibPlanner
    spheres: RobotSpheres
    localizer: ObjectLocalizer
    task_planner: TaskPlanner
    settings: PlannerConfig

    def start(self, episode: Episode) -> PlannerEpisode:
        return PlannerEpisode(self, episode)

    def start_move(self, episode: Episode, frame: Frame, moves: tuple[Move, ...], *, describe: bool) -> PlannerMove:
        """Look at this frame, and plan the way to the object of the first of all remaining `moves`."""
        return PlannerMove(self, episode, frame, moves, describe=describe)


class PlannerEpisode:
    """The first look at an episode, and then one session for each move of its plan."""

    def __init__(self, planner: PickAndPlaceController, episode: Episode) -> None:
        self.planner, self.episode = planner, episode
        t0, c0 = time.perf_counter(), time.process_time()
        # MPlib draws from one stream per process, which starts again with each episode.
        planner.mplib.seed(zlib.crc32(f"0/{episode.key}".encode()) % 2147483647 + 1)
        self.plan = planner.task_planner.plan(episode)
        self.moves = self.plan.moves
        self.sessions = [planner.start_move(episode, episode.first, self.moves, describe=True)] if self.moves else []
        self.first_look = {
            "seconds": time.perf_counter() - t0,
            "cpu_seconds": time.process_time() - c0,
            "model_calls": METER.snapshot(),
        }

    def step(self, frame: Frame) -> StepAction:
        if not self.moves:
            return command(frame, GRIPPER_OPEN, terminate=True)
        while (action := self.sessions[-1].step(frame)) is None:
            self.moves = self.moves[1:]
            self.sessions.append(self.planner.start_move(self.episode, frame, self.moves, describe=False))
        return action

    def result(self) -> dict[str, Any]:
        sessions = [session.result() for session in self.sessions]
        return {
            **self.plan.record(),
            "first_look": self.first_look,
            "failure": sessions[-1]["failure"] if sessions else self.plan.failure,
            "sessions": sessions,
        }


class PlannerMove:
    """One move: look, grasp, place, let go. `step` returns None once the hand is free for a later move."""

    def __init__(
        self, planner: PickAndPlaceController, episode: Episode, frame: Frame, moves: tuple[Move, ...], *, describe: bool
    ):
        self.planner, self.home = planner, episode.home
        self.move, self.later = moves[0], moves[1:]
        self.gripper = GRIPPER_OPEN
        self.trace: list[np.ndarray] = []  # of the tool point while MPlib's paths are followed
        self.stats: dict[str, Any] = {
            "driver": "planner",
            "move": self.move.index,
            "first_step": frame.step,
            "steps": 0,
            "failure": None,
            "plans": [],
            "features": {},
            "sam": [],
            "grip_after_lift": [],
            "transit_contact": False,
            "placed": False,
        }
        approach = self._approach(frame, describe=describe)
        self._steps = self._run(approach)
        next(self._steps)

    def step(self, frame: Frame) -> StepAction | None:
        action = self._steps.send(frame)
        self.stats["steps"] += action is not None
        return action

    def result(self) -> dict[str, Any]:
        return {**self.stats, "ee_path_length": path_length(np.array(self.trace)) if self.trace else 0.0}

    # ---- The move, in order. Every `yield` gives a command and gets the next frame. ----

    def _run(self, approach: list[np.ndarray] | None) -> Steps:
        frame = yield None
        for attempt in range(1 + GRASP_RETRIES):
            if attempt:
                self.stats["grasp_retries"] = attempt
                frame = yield from self._grip(frame, GRIPPER_OPEN)
                approach = self._approach(frame, describe=False, retry=True)
                frame = yield self._still(frame)
            if approach is None:
                yield from self._stop(frame)
            self._note_transit(frame, carrying=False)
            frame = yield from self._follow_plan(frame, approach, carrying=False)
            self.stats["pregrasp_error"] = _distance(frame, approach[-1])
            bottom = self.grasp.bottom
            grasp_z = max(0.5 * (self.grasp.top + bottom), bottom + 0.01)
            if attempt:
                grasp_z = max(grasp_z - RETRY_LOWER_Z_M, bottom + 0.004)
            hang = grasp_z - bottom  # how far the object reaches below the tool point
            frame = yield from self._follow(frame, self._straight(frame, grasp_z))
            frame = yield from self._grip(frame, GRIPPER_CLOSED)
            lift = self._straight(frame, frame.robot.target_pose[2] + 0.08)
            frame = yield self._still(frame)
            frame = yield from self._follow(frame, lift)
            self.stats["grip_after_lift"].append(float(frame.robot.finger_mean))
            if frame.holding:
                break
        else:
            yield from self._stop(frame, "grasp missed")

        transit = self._approach_target(frame)
        if transit is None:
            yield from self._stop(frame)
        frame = yield from self._follow_plan(frame, transit, carrying=True)
        release_z = self.place.top + hang + 0.01
        if release_z < float(frame.robot.target_pose[2]) - 0.005:
            frame = yield from self._follow(frame, self._straight(frame, release_z))
        frame = yield from self._grip(frame, GRIPPER_OPEN)
        self.stats["placed"] = True
        if not self.later:
            frame = yield self._still(frame)
            yield from self._stop(frame)
        rise = self._straight(frame, frame.robot.target_pose[2] + 0.06)
        frame = yield self._still(frame)
        yield from self._follow(frame, rise)
        yield None

    def _stop(self, frame: Frame, failure: str | None = None) -> Steps:
        """End the episode here, for the failure given or already recorded, or because the last move is done."""
        self.stats["failure"] = failure or self.stats["failure"]
        while True:
            frame = yield command(frame, self.gripper, terminate=True)

    def _still(self, frame: Frame) -> StepAction:
        return command(frame, self.gripper)

    def _follow(self, frame: Frame, poses: list[np.ndarray]) -> Steps:
        for pose in poses:
            frame = yield command(frame, self.gripper, pose)
        return frame

    def _follow_plan(self, frame: Frame, poses: list[np.ndarray], *, carrying: bool) -> Steps:
        """Follow MPlib's waypoints, and give the hand up to three more steps to arrive at the goal, which is last."""
        *way, goal = poses
        for pose in [*(way or [None]), *[goal] * SETTLE_STEPS]:  # without a way the hand stays for one step
            if pose is goal and _distance(frame, goal) <= SETTLE_TOL_M:
                break
            frame = yield command(frame, self.gripper, pose)
            self._note_transit(frame, carrying=carrying)
        return frame

    def _straight(self, frame: Frame, z: float) -> list[np.ndarray]:
        start = frame.robot.target_pose
        return interpolate_poses(start, np.r_[start[:2], z, start[3:]], MAX_STEP_POS, MAX_STEP_ROT)

    def _grip(self, frame: Frame, gripper: float) -> Steps:
        """Close or open the fingers. The caller plans on the frame it gets back, and holds still for one more step."""
        self.gripper = gripper
        for _ in range(GRIP_STEPS):
            frame = yield self._still(frame)
        return frame

    def _note_transit(self, frame: Frame, *, carrying: bool) -> None:
        self.trace.append(frame.robot.ee_pose[:3])
        if self.move.index == 0 and frame.truth.touches(carrying):
            self.stats["transit_contact"] = True

    # ---- Looking and planning ----

    def _approach(self, frame: Frame, *, describe: bool, retry: bool = False) -> list[np.ndarray] | None:
        """Find the object and plan the way above it. `describe` also finds the target, and measures both."""
        view = self._view(frame)
        features = self.stats["features"] if describe else None
        grasp = self._locate(frame, view, "grasp", self.move.object, features)
        if describe:
            place = self._locate(frame, view, "place", self.move.target, features)
            if frame.step == 0 and place is not None and place.error_xy is not None:
                self.stats["initial_place_error_xy"] = place.error_xy
        if grasp is None:
            self.stats["failure"] = "grasp object not found"
            return None

        self.grasp, grasp_xy = grasp, grasp.center
        if retry:
            offset = _retry_offset_xy(grasp)
            grasp_xy = grasp_xy + offset
            self.stats.setdefault("retry_offsets_xy", []).append(offset.tolist())
        orient = grasp_orientation(self.home, grasp.points_xy)
        goal = np.r_[grasp_xy, grasp.top + PREGRASP_HEIGHT_M, orient]
        if describe:
            features["grasp_turn_rad"] = rotation_angle(np.r_[np.zeros(3), self.home], np.r_[np.zeros(3), orient])
            features["grasp_reach_m"] = float(np.linalg.norm(grasp.center - frame.robot.target_pose[:2]))
            cloud = view.obstacle_cloud(voxel=0.01, workspace=WORKSPACE)
            features["pregrasp_corridor_points"] = corridor_points(cloud, frame.robot.ee_pose[:3], goal[:3])
        return self._plan(frame, goal, view, "pregrasp")

    def _approach_target(self, frame: Frame) -> list[np.ndarray] | None:
        """Find the target again with the object in the hand, and plan the way above it."""
        view = self._view(frame, ignore_carried=True)
        target_view = view
        completion = self.planner.settings.depth_completion
        if completion.startswith("second_") and self.move.index == 0:
            t0 = time.perf_counter()
            aside = CameraView(frame.look_aside(completion == "second_shared"))
            target_view = view.supplement(aside)
            filled = int(np.count_nonzero(target_view.depth != view.depth))
            self.stats["side_view"] = {"seconds": time.perf_counter() - t0, "filled": filled}
        # Its point still counts as exact, as in the published runs. If an earlier move has taken the target away, no
        # mask covers the point, and the first masks that were found are used.
        target = self.move.target and self.move.target.seen_at(frame.step)
        place = self._locate(frame, target_view, "place", target, None)
        if place is None:
            self.stats["failure"] = "place target not found"
            return None
        self.place = place
        z = max(place.top + PLACE_HEIGHT_M, frame.robot.target_pose[2])
        return self._plan(frame, np.r_[place.center, z, self.home], view, "place")

    def _view(self, frame: Frame, *, ignore_carried: bool = False) -> CameraView:
        carried = (frame.robot.ee_pose[:3], CARRIED_RADIUS_M) if ignore_carried else None
        return CameraView(frame.look(), self.planner.spheres(frame.robot.qpos), carried)

    def _locate(
        self, frame: Frame, view: CameraView, which: str, ref: Ref | None, features: dict[str, Any] | None
    ) -> LocatedObject | None:
        truth = None
        if self.move.index == 0:  # the simulator names only the things of the first move
            truth = frame.truth.grasp_object if which == "grasp" else frame.truth.place_target
        found = self.planner.localizer.locate(
            frame, view, ref, which, truth=truth, features=features, sam_log=self.stats["sam"]
        )
        if found is not None:
            for name, value in (
                ("sam3_score", found.sam_score),
                ("error_xy", found.error_xy),
                ("error_3d", found.error_3d),
            ):
                if value is not None:
                    self.stats[f"{which}_{name}"] = value
        return found

    def _plan(self, frame: Frame, goal: np.ndarray, view: CameraView, label: str) -> list[np.ndarray] | None:
        waypoints, record = plan_waypoints(self.planner.mplib, frame, goal, view, label)
        self.stats["plans"].append(record)
        if waypoints is None:
            self.stats["failure"] = f"{label} plan failed: {record['status']}"
        return waypoints


def _distance(frame: Frame, pose: np.ndarray) -> float:
    return float(np.linalg.norm(frame.robot.ee_pose[:3] - pose[:3]))


def _retry_offset_xy(grasp: LocatedObject) -> np.ndarray:
    """Move a retried grasp along the object's major axis so that it does not repeat the same miss."""
    pts = grasp.points_xy
    if pts is None or len(pts) < 10:
        return np.array([RETRY_PERTURB_M, 0.0], dtype=np.float64)
    centered = pts - pts.mean(axis=0)
    major = np.linalg.eigh(centered.T @ centered)[1][:, -1]
    proj = centered @ major
    half_span = 0.5 * float(np.percentile(proj, 90) - np.percentile(proj, 10))
    return min(RETRY_PERTURB_M, max(0.004, 0.45 * half_span)) * np.asarray(major, dtype=np.float64)
