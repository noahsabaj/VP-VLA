"""Demonstration recording (including measured finger positions) and unified demo discovery/filtering.

Reuses `vpvla.controllers.geometry` for pose math and replaces the marriage-study-specific
`select_demos.py` + duplicated `find_episodes` helpers across exporters with one generic API.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.controllers.base import Observation, StepAction
from vpvla.controllers.geometry import mat_to_rotvec, pose_to_mat

FPS = 5


def euler_to_matrix(rpy: np.ndarray | list[float]) -> np.ndarray:
    """Intrinsic/extrinsic sxyz roll, pitch, yaw -> 3x3 rotation matrix (Rz Ry Rx)."""
    r, p, y = (float(a) for a in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_euler(m: np.ndarray) -> np.ndarray:
    """Inverse of `euler_to_matrix` with pitch in [-pi/2, pi/2]."""
    return np.array(
        [np.arctan2(m[2, 1], m[2, 2]), np.arctan2(-m[2, 0], np.hypot(m[0, 0], m[1, 0])), np.arctan2(m[1, 0], m[0, 0])],
        dtype=np.float64,
    )


def axangle_to_matrix(v: np.ndarray) -> np.ndarray:
    """Axis-angle rotation vector -> 3x3 rotation matrix (Rodrigues)."""
    vec = np.asarray(v, dtype=np.float64).reshape(3)
    angle = float(np.linalg.norm(vec))
    if angle < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = vec / angle
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(angle) * kx + (1.0 - np.cos(angle)) * (kx @ kx)


def label_from_action(action: StepAction | dict[str, Any]) -> np.ndarray:
    """Convert a simulator action into VP-VLA's 7D action label [dx, dy, dz, roll, pitch, yaw, open]."""
    if isinstance(action, StepAction):
        wv, rot, grip = action.world_vector, action.rot_axangle, action.gripper
    else:
        wv = np.asarray(action["world_vector"], dtype=np.float64).reshape(3)
        rot = np.asarray(action["rot_axangle"], dtype=np.float64).reshape(3)
        grip = float(np.asarray(action["gripper"], dtype=np.float64).reshape(-1)[0])
    rpy = matrix_to_euler(axangle_to_matrix(rot))
    return np.concatenate([np.asarray(wv, dtype=np.float64).reshape(3), rpy, [1.0 if grip > 0.0 else 0.0]])


def action_from_label(label: np.ndarray) -> StepAction:
    """Inverse of `label_from_action` (WidowX Bridge, action_scale=1)."""
    arr = np.asarray(label, dtype=np.float64)
    return StepAction(
        world_vector=arr[:3].copy(),
        rot_axangle=mat_to_rotvec(euler_to_matrix(arr[3:6])),
        gripper=1.0 if arr[6] > 0.5 else -1.0,
    )


def state_from_ee_pose(ee_pose: np.ndarray, gripper_open: float) -> np.ndarray:
    """Bridge 8D state: [x, y, z, roll, pitch, yaw, 0.0, gripper_open] in robot base frame."""
    mat = pose_to_mat(ee_pose)
    return np.concatenate([mat[:3, 3], matrix_to_euler(mat[:3, :3]), [0.0, float(gripper_open)]])


def scene_objects_from_env(env: Any) -> dict[str, Any]:
    u = env.unwrapped
    task = getattr(u, "task", None)
    if hasattr(task, "goals") and task.goals:
        goals = [[int(g[0]), int(g[1])] for g in task.goals]
    else:
        ids = [obj.id for obj in u.episode_objs]
        goals = [[ids.index(u.episode_source_obj.id), ids.index(u.episode_target_obj.id)]]
    return {"objects": [obj.name for obj in u.episode_objs], "goals": goals}


def scene_object_map(actor_seg: np.ndarray | None, env: Any) -> np.ndarray | None:
    if actor_seg is None:
        return None
    out = np.zeros(actor_seg.shape, dtype=np.uint8)
    for k, obj in enumerate(env.unwrapped.episode_objs):
        out[actor_seg == obj.id] = k + 1
    return out


def scene_object_xyz(env: Any) -> np.ndarray:
    return np.array([obj.pose.p for obj in env.unwrapped.episode_objs], dtype=np.float32).reshape(-1, 3)


def _write_mp4(path: str, frames: list[np.ndarray], fps: int) -> None:
    import mediapy

    mediapy.write_video(path, frames, fps=fps)


class DemoRecorder:
    """Records episodes as self-contained demonstrations (frames.mp4, episode.npz with fingers, meta.json)."""

    def __init__(
        self, root: str | Path, write_video: Callable[[str, list[np.ndarray], int], None] | None = None
    ) -> None:
        self.root = Path(root)
        self._write_video = write_video or _write_mp4
        self._episode: dict[str, Any] | None = None
        self._open = 1.0

    def start(self, episode_key: str, **info: Any) -> None:
        self._episode = {
            "key": episode_key,
            "info": info,
            "frames": [],
            "actions": [],
            "states": [],
            "fingers": [],
            "instructions": [],
            "object_maps": [],
            "object_xyz": [],
        }
        self._open = 1.0

    def start_from_adapter(self, episode_key: str, adapter: Any, **info: Any) -> None:
        scene_info = scene_objects_from_env(adapter.env) if hasattr(adapter, "env") else {}
        self.start(episode_key, **info, **scene_info)

    def add(
        self,
        image: np.ndarray,
        ee_pose: np.ndarray,
        action: StepAction | dict[str, Any],
        instruction: str,
        *,
        fingers: np.ndarray | None = None,
        object_map: np.ndarray | None = None,
        object_xyz: np.ndarray | None = None,
    ) -> None:
        assert self._episode is not None
        e = self._episode
        e["frames"].append(np.asarray(image, dtype=np.uint8))
        e["states"].append(state_from_ee_pose(ee_pose, self._open))
        if fingers is not None:
            e["fingers"].append(np.asarray(fingers, dtype=np.float32).reshape(2))
        label = label_from_action(action)
        e["actions"].append(label)
        e["instructions"].append(instruction)
        if object_map is not None:
            e["object_maps"].append(np.asarray(object_map, dtype=np.uint8))
        if object_xyz is not None:
            e["object_xyz"].append(np.asarray(object_xyz, dtype=np.float32))
        self._open = float(label[6])

    def add_from_adapter(self, obs: Observation, action: StepAction, adapter: Any) -> None:
        obj_map = scene_object_map(obs.camera.actor_seg, adapter.env) if hasattr(adapter, "env") else None
        obj_xyz = scene_object_xyz(adapter.env) if hasattr(adapter, "env") else None
        fingers = obs.robot.qpos[-2:] if len(obs.robot.qpos) >= 8 else None
        self.add(
            obs.rgb,
            obs.robot.ee_pose,
            action,
            obs.instruction,
            fingers=fingers,
            object_map=obj_map,
            object_xyz=obj_xyz,
        )

    def finish(self, success: bool, first_step: int | None = 0, **info: Any) -> Path:
        assert self._episode is not None
        e, self._episode = self._episode, None
        out = self.root / Path(*e["key"].split("/"))
        out.mkdir(parents=True, exist_ok=True)
        total = len(e["actions"])
        for name in ("fingers", "object_maps", "object_xyz"):
            if e[name] and len(e[name]) != total:
                raise ValueError(f"{e['key']}: {len(e[name])} {name} entries for {total} steps")
        start = total if first_step is None else first_step
        if not 0 <= start <= total:
            raise ValueError(f"{e['key']}: invalid first_step {first_step} for {total} steps")

        frames = e["frames"][start:]
        steps = total - start
        arrays: dict[str, np.ndarray] = {
            "actions": np.array(e["actions"][start:], dtype=np.float32).reshape(steps, 7),
            "states": np.array(e["states"][start:], dtype=np.float32).reshape(steps, 8),
        }
        if e["fingers"]:
            arrays["fingers"] = np.array(e["fingers"][start:], dtype=np.float32).reshape(steps, 2)
        if e["object_maps"]:
            arrays["object_map"] = np.stack(e["object_maps"][start:])
        if e["object_xyz"][start:]:
            arrays["object_xyz"] = np.stack(e["object_xyz"][start:])
        np.savez_compressed(out / "episode.npz", **arrays)

        height, width = frames[0].shape[:2] if steps else (0, 0)
        if steps:
            self._write_video(str(out / "frames.mp4"), frames, FPS)

        meta = {
            **e["info"],
            **info,
            "episode_key": e["key"],
            "success": bool(success),
            "steps": steps,
            "first_step": first_step,
            "episode_steps": total,
            "fps": FPS,
            "height": int(height),
            "width": int(width),
            "instructions": e["instructions"][start:],
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
        return out


# ---- Unified discovery & generic filtering/sampling -------------------------


@dataclass(frozen=True)
class DemoEntry:
    folder: Path
    meta: dict[str, Any]

    @property
    def task(self) -> str:
        return str(self.meta.get("env_name") or self.meta.get("episode_key", "").split("/")[0])

    @property
    def episode_key(self) -> str:
        return str(self.meta["episode_key"])

    @property
    def success(self) -> bool:
        return bool(self.meta.get("success", False))

    @property
    def steps(self) -> int:
        return int(self.meta.get("steps", 0))

    @property
    def is_whole(self) -> bool:
        return self.meta.get("first_step", 0) == 0 and self.steps == int(self.meta.get("episode_steps", self.steps))


def discover_demos(roots: list[str | Path]) -> list[DemoEntry]:
    """Find every recorded demonstration folder (containing meta.json + episode.npz) under `roots`, sorted."""
    found: set[str] = set()
    for root in roots:
        for dirpath, _, files in os.walk(root):
            if "meta.json" in files and "episode.npz" in files:
                found.add(os.path.normpath(dirpath))
    entries = []
    for folder in sorted(found):
        p = Path(folder)
        entries.append(DemoEntry(folder=p, meta=json.loads((p / "meta.json").read_text(encoding="utf-8"))))
    return entries


def filter_demos(
    entries: list[DemoEntry],
    *,
    success_only: bool = True,
    whole_only: bool = False,
    min_steps: int = 1,
    tasks: set[str] | None = None,
    per_task_limit: int | None = None,
    total_limit: int | None = None,
) -> tuple[list[DemoEntry], dict[str, int]]:
    """Generic filter/sampler shared by LeRobot and mimic-video exporters. Returns (kept, skipped_counts)."""
    kept: list[DemoEntry] = []
    skipped: Counter[str] = Counter()
    per_task: Counter[str] = Counter()

    for entry in entries:
        if success_only and not entry.success:
            skipped["not successful"] += 1
            continue
        if whole_only and not entry.is_whole:
            skipped["not a whole episode"] += 1
            continue
        if entry.steps < min_steps:
            skipped[f"fewer than {min_steps} steps"] += 1
            continue
        if tasks is not None and entry.task not in tasks:
            skipped["task excluded"] += 1
            continue
        if per_task_limit is not None and per_task[entry.task] >= per_task_limit:
            skipped["per-task limit"] += 1
            continue
        if total_limit is not None and len(kept) >= total_limit:
            skipped["total limit"] += 1
            continue
        kept.append(entry)
        per_task[entry.task] += 1
    return kept, dict(skipped)


def summarize_demos(entries: list[DemoEntry]) -> list[str]:
    by_task: dict[str, list[DemoEntry]] = {}
    for e in entries:
        by_task.setdefault(e.task, []).append(e)
    lines = [f"Found {len(entries)} recorded demonstrations across {len(by_task)} tasks:"]
    for task, items in sorted(by_task.items()):
        ok = sum(1 for e in items if e.success)
        whole = sum(1 for e in items if e.success and e.is_whole)
        lines.append(f"  {task}: {len(items)} total, {ok} successful ({whole} whole)")
    return lines
