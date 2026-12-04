"""Shared MPlib motion planner, joint-angle robot sphere masking, and waypoint MotionExecutor.

Owns the planning, waypoint queue, settling, gripper-hold, and action-emission stack used
by `PickAndPlaceController`.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.scenes.noise import DepthNoise

from .base import GRIPPER_OPEN, Observation, StepAction
from .geometry import (
    CameraView,
    ee_delta_action,
    interpolate_poses,
    path_length,
    pose_to_mat,
    resample_poses,
    rotate_z_quat,
)

EE_LINK = "ee_gripper_link"
ARM_DOF = 6
FINGER_OPEN = 0.037
WORKSPACE = ((-0.15, -0.45, -0.05), (0.75, 0.45, 0.55))
SPHERES_JSON = Path(__file__).with_name("widowx_spheres.json")


def widowx_asset_dir() -> Path:
    """Writable cached copy of SimplerEnv's WidowX URDF directory (MPlib writes an SRDF beside it)."""
    src = (
        Path(os.environ["SIMPLERENV_PATH"])
        / "ManiSkill2_real2sim"
        / "mani_skill2_real2sim"
        / "assets"
        / "descriptions"
        / "widowx_description"
    )
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vpvla_planner"
    dst = cache / "widowx_description"
    if not dst.exists():
        cache.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src, dst)
    return dst


class RobotSpheres:
    """Collision spheres of the WidowX arm placed via FK from joint angles (real-robot masking)."""

    def __init__(self, margin: float = 0.02, mplib_planner: Any | None = None) -> None:
        if mplib_planner is None:
            import mplib

            urdf = widowx_asset_dir() / "wx250s.urdf"
            mplib_planner = mplib.Planner(urdf=str(urdf), move_group=EE_LINK)
        self._planner = mplib_planner
        names = self._planner.user_link_names
        spheres = json.loads(SPHERES_JSON.read_text(encoding="utf-8"))
        self._links: list[tuple[int, np.ndarray, np.ndarray]] = []
        for link, items in spheres.items():
            if link not in names:
                continue
            centers = np.array([s["center"] for s in items], dtype=np.float64)
            radii = np.array([s["radius"] for s in items], dtype=np.float64) + margin
            self._links.append((names.index(link), centers, radii))

    def __call__(self, qpos: np.ndarray) -> np.ndarray:
        model = self._planner.pinocchio_model
        model.compute_forward_kinematics(np.asarray(qpos, dtype=np.float64)[: ARM_DOF + 2])
        out = []
        for idx, centers, radii in self._links:
            pose = model.get_link_pose(idx)
            mat = pose_to_mat(np.concatenate([pose.p, pose.q]))
            out.append(np.c_[centers @ mat[:3, :3].T + mat[:3, 3], radii])
        return np.concatenate(out, axis=0)


@dataclass
class PlanResult:
    success: bool
    path: np.ndarray | None  # (N, 6) joint waypoints
    plan_time: float
    status: str


class MPlibPlanner:
    """MPlib collision-free motion planner for the 6-DOF WidowX arm."""

    name = "mplib"

    def __init__(
        self,
        planning_time: float = 2.0,
        cloud_voxel: float = 0.01,
        *,
        use_screw_precheck: bool = True,
    ) -> None:
        import mplib

        self._mplib = mplib
        urdf = widowx_asset_dir() / "wx250s.urdf"
        self.planner = mplib.Planner(urdf=str(urdf), move_group=EE_LINK)
        self._ee_idx = self.planner.user_link_names.index(EE_LINK)
        self.planning_time = float(planning_time)
        self.cloud_voxel = float(cloud_voxel)
        self.use_screw_precheck = bool(use_screw_precheck)

    def seed(self, seed: int) -> None:
        self._mplib.set_global_seed(seed)

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        model = self.planner.pinocchio_model
        model.compute_forward_kinematics(np.concatenate([q_arm[:ARM_DOF], [FINGER_OPEN, FINGER_OPEN]]))
        pose = model.get_link_pose(self._ee_idx)
        return np.concatenate([pose.p, pose.q])

    def plan(self, qpos: np.ndarray, goal_pose: np.ndarray, view: CameraView) -> PlanResult:
        cloud = view.obstacle_cloud(voxel=self.cloud_voxel, workspace=WORKSPACE)
        t0 = time.perf_counter()
        self.planner.update_point_cloud(cloud, resolution=self.cloud_voxel)
        q = np.concatenate([qpos[:ARM_DOF], [FINGER_OPEN, FINGER_OPEN]])
        goal = self._mplib.Pose(goal_pose[:3], goal_pose[3:])
        if self.use_screw_precheck and hasattr(self.planner, "plan_screw"):
            screw = self.planner.plan_screw(goal, q, time_step=0.1)
            if screw.get("status") == "Success":
                elapsed = time.perf_counter() - t0
                return PlanResult(True, np.asarray(screw["position"])[:, :ARM_DOF], elapsed, "Screw")
        result = self.planner.plan_pose(goal, q, time_step=0.1, planning_time=self.planning_time)
        elapsed = time.perf_counter() - t0
        if result["status"] != "Success":
            return PlanResult(False, None, elapsed, str(result["status"]))
        return PlanResult(True, np.asarray(result["position"])[:, :ARM_DOF], elapsed, "Success")


@dataclass
class PlannedMotion:
    """Result of planning a single move (either MPlib collision-free or straight-line)."""

    success: bool
    waypoints: list[np.ndarray]
    goal: np.ndarray
    record: dict[str, Any]
    error: str | None = None


class MotionExecutor:
    """Shared low-level robot motion primitive: planning, waypoint queue, settling, gripper holds, actions."""

    def __init__(
        self,
        planner: Any | None = None,
        robot_spheres: Any | None = None,
        *,
        planner_seed: int | None = 0,
        max_step_pos: float = 0.02,
        max_step_rot: float = 0.15,
        settle_steps: int = 3,
        settle_tol: float = 0.01,
        hold_steps: int = 5,
    ) -> None:
        self.planner = planner if planner is not None else MPlibPlanner()
        if robot_spheres is not None:
            self.robot_spheres = robot_spheres
        else:
            shared_mplib = self.planner.planner if isinstance(self.planner, MPlibPlanner) else None
            self.robot_spheres = RobotSpheres(mplib_planner=shared_mplib)
        self.planner_seed = planner_seed
        self.max_step_pos = max_step_pos
        self.max_step_rot = max_step_rot
        self.settle_steps = settle_steps
        self.settle_tol = settle_tol
        self.default_hold_steps = hold_steps
        self.reset_state()

    def reset_state(self) -> None:
        self.home_orientation: np.ndarray | None = None
        self.queue: list[np.ndarray] = []
        self.active_goal: np.ndarray | None = None
        self.settled = 0
        self.hold_remaining = 0
        self.gripper = GRIPPER_OPEN

    def seed_episode(self, episode_key: str) -> None:
        """Deterministically seed MPlib for `episode_key`."""
        if self.planner_seed is not None and hasattr(self.planner, "seed"):
            seed_val = zlib.crc32(f"{self.planner_seed}/{episode_key}".encode()) % 2147483647 + 1
            self.planner.seed(seed_val)

    def start_episode(self, episode_key: str, obs: Observation) -> None:
        """Record home orientation and deterministically seed MPlib for `episode_key`."""
        self.home_orientation = obs.robot.target_pose[3:].copy()
        self.seed_episode(episode_key)

    def ensure_home(self, obs: Observation) -> np.ndarray:
        if self.home_orientation is None:
            self.home_orientation = obs.robot.target_pose[3:].copy()
        return self.home_orientation

    def orientation_from_turn_deg(self, turn_deg: float) -> np.ndarray:
        if self.home_orientation is None:
            raise RuntimeError("home_orientation not initialized; call start_episode first")
        return rotate_z_quat(self.home_orientation, float(np.deg2rad(turn_deg)))

    def obstacle_view(
        self,
        obs: Observation,
        depth_noise: DepthNoise | None = None,
        *,
        ignore_held: bool = False,
        held_radius: float = 0.08,
        no_depth_ids: Sequence[int] = (),
    ) -> CameraView:
        spheres = self.robot_spheres(obs.robot.qpos) if self.robot_spheres is not None else None
        ignore = (obs.robot.ee_pose[:3].copy(), held_radius) if ignore_held else None
        return CameraView(
            obs.camera,
            noise=depth_noise,
            robot_spheres=spheres,
            ignore_sphere=ignore,
            no_depth_ids=no_depth_ids,
        )

    def in_workspace(self, xyz: np.ndarray) -> bool:
        lo, hi = WORKSPACE
        return all(low <= float(v) <= high for v, low, high in zip(xyz, lo, hi, strict=True))

    def plan_to(
        self,
        obs: Observation,
        goal_pose: np.ndarray,
        view: CameraView,
        label: str = "move",
        *,
        straight_limit: float | None = None,
        check_workspace: bool = False,
    ) -> PlannedMotion:
        """Plan collision-free waypoints via MPlib (or straight line if within `straight_limit`)."""
        target = obs.robot.target_pose
        goal = np.asarray(goal_pose, dtype=np.float64)
        if check_workspace and not self.in_workspace(goal[:3]):
            return PlannedMotion(
                False,
                [],
                goal,
                {"label": label, "success": False, "status": "outside workspace"},
                error="the position is outside the robot's workspace",
            )
        if straight_limit is not None and float(np.linalg.norm(goal[:3] - target[:3])) <= straight_limit:
            wps = interpolate_poses(target, goal, self.max_step_pos, self.max_step_rot)
            return PlannedMotion(True, wps, goal, {"label": label, "success": True, "status": "Straight"})

        res = self.planner.plan(obs.robot.qpos, goal, view)
        record: dict[str, Any] = {"label": label, "success": res.success, "time": res.plan_time, "status": res.status}
        if not res.success or res.path is None:
            return PlannedMotion(False, [], goal, record, error=f"no path to the position was found ({res.status})")

        poses = [self.planner.fk(q) for q in res.path]
        record["joint_path_length"] = float(np.abs(np.diff(res.path, axis=0)).sum())
        record["ee_path_length"] = path_length(np.array([p[:3] for p in poses]))
        record["ee_straight_length"] = float(np.linalg.norm(goal[:3] - poses[0][:3]))
        poses[-1] = goal
        wps = resample_poses(poses, self.max_step_pos, self.max_step_rot)
        return PlannedMotion(True, wps, goal, record)

    def start_waypoints(self, waypoints: list[np.ndarray], goal: np.ndarray) -> None:
        self.queue = list(waypoints)
        self.active_goal = np.asarray(goal, dtype=np.float64)
        self.settled = 0

    def start_straight(self, target_pose: np.ndarray, goal_pose: np.ndarray) -> None:
        self.queue = interpolate_poses(target_pose, goal_pose, self.max_step_pos, self.max_step_rot)
        self.active_goal = np.asarray(goal_pose, dtype=np.float64)
        self.settled = 0

    def start_gripper(self, gripper: float, steps: int | None = None) -> None:
        self.gripper = float(gripper)
        self.hold_remaining = self.default_hold_steps if steps is None else int(steps)

    def distance_to(self, obs: Observation, goal: np.ndarray) -> float:
        return float(np.linalg.norm(obs.robot.ee_pose[:3] - goal[:3]))

    def command(self, obs: Observation, desired: np.ndarray | None = None, *, terminate: bool = False) -> StepAction:
        target = obs.robot.target_pose
        goal = target if desired is None else desired
        world_vec, rot_ax = ee_delta_action(target, goal, obs.robot.ee_pose[:3])
        return StepAction(
            world_vector=world_vec,
            rot_axangle=rot_ax,
            gripper=self.gripper,
            terminate=terminate,
            raw={
                "world_vector": world_vec,
                "rotation_delta": rot_ax,
                "open_gripper": np.array([1.0 if self.gripper > 0 else 0.0]),
            },
        )

    def pop_waypoint_or_settle(self, obs: Observation, *, allow_settle: bool = True) -> StepAction | None:
        """Advance waypoint queue or settling hold; returns StepAction while in progress, else None."""
        if self.queue:
            return self.command(obs, self.queue.pop(0))
        if (
            allow_settle
            and self.active_goal is not None
            and self.settled < self.settle_steps
            and self.distance_to(obs, self.active_goal) > self.settle_tol
        ):
            self.settled += 1
            return self.command(obs, self.active_goal)
        return None

    def pop_gripper_hold(self, obs: Observation) -> StepAction | None:
        """Advance gripper open/close hold; returns StepAction while holding, else None."""
        if self.hold_remaining > 0:
            self.hold_remaining -= 1
            return self.command(obs, None)
        return None
