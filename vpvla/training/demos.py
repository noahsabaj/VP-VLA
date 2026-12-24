"""Demonstration recording (including measured finger positions) and unified demo discovery/filtering.

Labels follow `vpvla.policy_io`.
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
from vpvla.controllers.geometry import pose_to_mat
from vpvla.policy_io import ACTION, FPS, GRIPPER, STATE, encode_action, matrix_to_euler
from vpvla.schema import task_from_episode_key


def state_label(ee_pose: np.ndarray, gripper_open: float) -> np.ndarray:
    """The recorded state of a hand pose in the robot base frame. Its pad column is always 0."""
    mat = pose_to_mat(ee_pose)
    return np.concatenate([mat[:3, 3], matrix_to_euler(mat[:3, :3]), [0.0, gripper_open]])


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
        action: StepAction,
        instruction: str,
        *,
        fingers: np.ndarray | None = None,
        object_map: np.ndarray | None = None,
        object_xyz: np.ndarray | None = None,
    ) -> None:
        assert self._episode is not None
        e = self._episode
        e["frames"].append(np.asarray(image, dtype=np.uint8))
        e["states"].append(state_label(ee_pose, self._open))
        if fingers is not None:
            e["fingers"].append(np.asarray(fingers, dtype=np.float32).reshape(2))
        label = encode_action(action.world_vector, action.rot_axangle, action.gripper)
        e["actions"].append(label)
        e["instructions"].append(instruction)
        if object_map is not None:
            e["object_maps"].append(np.asarray(object_map, dtype=np.uint8))
        if object_xyz is not None:
            e["object_xyz"].append(np.asarray(object_xyz, dtype=np.float32))
        self._open = float(label[GRIPPER])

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

    def finish(self, success: bool, **info: Any) -> Path:
        assert self._episode is not None
        e, self._episode = self._episode, None
        out = self.root / Path(*e["key"].split("/"))
        out.mkdir(parents=True, exist_ok=True)
        total = len(e["actions"])
        for name in ("fingers", "object_maps", "object_xyz"):
            if e[name] and len(e[name]) != total:
                raise ValueError(f"{e['key']}: {len(e[name])} {name} entries for {total} steps")
        arrays: dict[str, np.ndarray] = {
            "actions": np.array(e["actions"], dtype=np.float32).reshape(total, len(ACTION)),
            "states": np.array(e["states"], dtype=np.float32).reshape(total, len(STATE)),
        }
        if e["fingers"]:
            arrays["fingers"] = np.array(e["fingers"], dtype=np.float32).reshape(total, 2)
        if e["object_maps"]:
            arrays["object_map"] = np.stack(e["object_maps"])
        if e["object_xyz"]:
            arrays["object_xyz"] = np.stack(e["object_xyz"])
        np.savez_compressed(out / "episode.npz", **arrays)

        height, width = e["frames"][0].shape[:2]
        self._write_video(str(out / "frames.mp4"), e["frames"], FPS)

        meta = {
            **e["info"],
            **info,
            "episode_key": e["key"],
            "success": bool(success),
            "steps": total,
            "first_step": 0,
            "episode_steps": total,
            "fps": FPS,
            "height": int(height),
            "width": int(width),
            "instructions": e["instructions"],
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
        return str(self.meta.get("env_name") or task_from_episode_key(self.meta.get("episode_key", "")))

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
    whole_only: bool = False,
    min_steps: int = 1,
    per_task_limit: int | None = None,
) -> tuple[list[DemoEntry], dict[str, int]]:
    """The successful demonstrations that an exporter can use. Returns (kept, skipped_counts)."""
    kept: list[DemoEntry] = []
    skipped: Counter[str] = Counter()
    per_task: Counter[str] = Counter()

    for entry in entries:
        if not entry.success:
            skipped["not successful"] += 1
            continue
        if whole_only and not entry.is_whole:
            skipped["not a whole episode"] += 1
            continue
        if entry.steps < min_steps:
            skipped[f"fewer than {min_steps} steps"] += 1
            continue
        if per_task_limit is not None and per_task[entry.task] >= per_task_limit:
            skipped["per-task limit"] += 1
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
