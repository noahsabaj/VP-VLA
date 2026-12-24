"""MPlib motion planning around the depth picture, and the robot's own collision spheres."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.policy_io import FINGER_OPEN
from vpvla.spec import Planner

from .base import Frame
from .geometry import CameraView, path_length, pose_to_mat, resample_poses

EE_LINK = "ee_gripper_link"
ARM_DOF = 6
WORKSPACE = ((-0.15, -0.45, -0.05), (0.75, 0.45, 0.55))
CLOUD_VOXEL_M = 0.01
SPHERE_MARGIN_M = 0.02
MAX_STEP_POS, MAX_STEP_ROT = 0.02, 0.15  # meters and radians of one control step
SPHERES_JSON = Path(__file__).with_name("widowx_spheres.json")


def widowx_asset_dir(simulator: Path) -> Path:
    """Writable cached copy of SimplerEnv's WidowX URDF directory (MPlib writes an SRDF beside it).

    Each simulator checkout has its own copy. The copy is renamed into place when it is complete,
    so parallel workers and interrupted runs never leave a partial one.
    """
    src = simulator / "ManiSkill2_real2sim/mani_skill2_real2sim/assets/descriptions/widowx_description"
    # This cache moves to the store of the machine once the lab has compared the SRDF that MPlib writes.
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "vpvla_planner"  # noqa: TID251
    dst = cache / f"widowx_description_{hashlib.sha256(str(src.resolve()).encode()).hexdigest()[:12]}"
    if not dst.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=cache, prefix=".widowx_") as tmp:
            copy = shutil.copytree(src, Path(tmp) / "copy")
            try:
                os.rename(copy, dst)
            except OSError:
                if not dst.is_dir():  # otherwise another process published its copy first
                    raise
    return dst


class RobotSpheres:
    """Collision spheres of the WidowX arm placed via FK from joint angles (real-robot masking)."""

    def __init__(self, mplib_planner: Any) -> None:
        self._planner = mplib_planner
        names = self._planner.user_link_names
        spheres = json.loads(SPHERES_JSON.read_text(encoding="utf-8"))
        self._links: list[tuple[int, np.ndarray, np.ndarray]] = []
        for link, items in spheres.items():
            if link not in names:
                continue
            centers = np.array([s["center"] for s in items], dtype=np.float64)
            radii = np.array([s["radius"] for s in items], dtype=np.float64) + SPHERE_MARGIN_M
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

    def __init__(self, settings: Planner, simulator: Path) -> None:
        import mplib

        self._mplib = mplib
        urdf = widowx_asset_dir(simulator) / "wx250s.urdf"
        self.planner = mplib.Planner(urdf=str(urdf), move_group=EE_LINK)
        self._ee_idx = self.planner.user_link_names.index(EE_LINK)
        self.settings = settings

    def seed(self, seed: int) -> None:
        self._mplib.set_global_seed(seed)

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        model = self.planner.pinocchio_model
        model.compute_forward_kinematics(np.concatenate([q_arm[:ARM_DOF], [FINGER_OPEN, FINGER_OPEN]]))
        pose = model.get_link_pose(self._ee_idx)
        return np.concatenate([pose.p, pose.q])

    def plan(self, qpos: np.ndarray, goal_pose: np.ndarray, view: CameraView) -> PlanResult:
        cloud = view.obstacle_cloud(voxel=CLOUD_VOXEL_M, workspace=WORKSPACE)
        t0 = time.perf_counter()
        self.planner.update_point_cloud(cloud, resolution=CLOUD_VOXEL_M)
        q = np.concatenate([qpos[:ARM_DOF], [FINGER_OPEN, FINGER_OPEN]])
        goal = self._mplib.Pose(goal_pose[:3], goal_pose[3:])
        if self.settings.screw_precheck:
            screw = self.planner.plan_screw(goal, q, time_step=0.1)
            if screw.get("status") == "Success":
                elapsed = time.perf_counter() - t0
                return PlanResult(True, np.asarray(screw["position"])[:, :ARM_DOF], elapsed, "Screw")
        result = self.planner.plan_pose(goal, q, time_step=0.1, planning_time=self.settings.planning_time)
        elapsed = time.perf_counter() - t0
        if result["status"] != "Success":
            return PlanResult(False, None, elapsed, str(result["status"]))
        return PlanResult(True, np.asarray(result["position"])[:, :ARM_DOF], elapsed, "Success")


def plan_waypoints(
    planner: MPlibPlanner, frame: Frame, goal: np.ndarray, view: CameraView, label: str
) -> tuple[list[np.ndarray] | None, dict[str, Any]]:
    """Collision-free waypoints with `goal` itself as the last one, or None, and the record of the plan."""
    res = planner.plan(frame.robot.qpos, goal, view)
    record: dict[str, Any] = {"label": label, "success": res.success, "time": res.plan_time, "status": res.status}
    if res.path is None:
        return None, record
    poses = [planner.fk(q) for q in res.path]
    record["joint_path_length"] = float(np.abs(np.diff(res.path, axis=0)).sum())
    record["ee_path_length"] = path_length(np.array([p[:3] for p in poses]))
    record["ee_straight_length"] = float(np.linalg.norm(goal[:3] - poses[0][:3]))
    poses[-1] = goal
    return [*resample_poses(poses, MAX_STEP_POS, MAX_STEP_ROT), goal], record
