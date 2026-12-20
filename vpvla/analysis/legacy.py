"""One-off converter importing legacy `$RUNS_DIR` folders into the unified v2 schema.

Reads legacy `planner_stats.jsonl`, `agent_stats.jsonl`, `episode_costs.jsonl`, and (only
as a fallback for legacy VLA-only runs that predate `episode_costs.jsonl`) `.mp4` video
filenames, writing a clean v2 `<out_dir>/run.json` + `<out_dir>/episodes.jsonl`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from vpvla.scenes import TASKS
from vpvla.schema import EpisodeRecord, RunManifest, append_episode, make_episode_key, write_manifest

LEGACY_VIDEO_RE = re.compile(r"/(success|failure)_obj_episode_(\d+)(?:_[^/]*)?\.mp4$")


def _infer_task(path: Path, root: Path, rec: dict[str, Any] | None = None) -> str | None:
    if rec is not None and rec.get("env_name") in TASKS:
        return str(rec["env_name"])
    rel_parts = path.relative_to(root).parts
    for part in rel_parts:
        if part in TASKS:
            return part
        for task_name in TASKS:
            if task_name in part:
                return task_name
    return None


def import_legacy_run(legacy_dir: str | Path, out_dir: str | Path, *, run_name: str | None = None) -> int:
    """Convert a legacy run directory into v2 (`run.json` + `episodes.jsonl`). Returns episode count."""
    src = Path(legacy_dir)
    dst = Path(out_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Legacy run directory not found: {src}")

    by_key: dict[tuple[str, int], EpisodeRecord] = {}
    costs_by_key: dict[tuple[str, int], dict[str, Any]] = {}

    # 1. Read episode_costs.jsonl if present (contains timing + episode_stats for any controller)
    for cost_file in sorted(src.rglob("episode_costs.jsonl")):
        for line in cost_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            task = _infer_task(cost_file, src, r)
            if task is None or r.get("obj_episode_id") is None:
                continue
            costs_by_key[(task, int(r["obj_episode_id"]))] = r

    # 2. Prefer structured planner_stats.jsonl / agent_stats.jsonl when present
    source_kind = "vla"
    for filename, kind in (("planner_stats.jsonl", "planner"), ("agent_stats.jsonl", "agent")):
        files = sorted(src.rglob(filename))
        if not files:
            continue
        source_kind = kind
        for stats_file in files:
            for line in stats_file.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                task = _infer_task(stats_file, src, r)
                if task is None or r.get("obj_episode_id") is None:
                    continue
                ep_id = int(r["obj_episode_id"])
                cost = costs_by_key.get((task, ep_id), {})
                lseed = r.get("layout_seed", cost.get("layout_seed"))
                lpe = bool(r.get("layout_per_episode", cost.get("layout_per_episode", False)))
                by_key[(task, ep_id)] = EpisodeRecord(
                    episode_key=make_episode_key(task, lseed, lpe, ep_id),
                    task=task,
                    episode_id=ep_id,
                    layout_seed=lseed,
                    layout_per_episode=lpe,
                    instruction=str(r.get("task", "")),
                    success=bool(r["success"]),
                    steps=int(r.get("steps", cost.get("steps", 0))),
                    wall_seconds=float(cost.get("seconds", 0.0)),
                    controller_seconds=float((cost.get("controller") or {}).get("seconds", 0.0)),
                    controller_cpu_seconds=float((cost.get("controller") or {}).get("cpu_seconds", 0.0)),
                    model_calls=dict(cost.get("model") or {}),
                    episode_stats=dict(r.get("episode_stats") or cost.get("episode_stats") or {}),
                    layout_truth=r.get("layout"),
                    controller=r,
                )

    # 3. Fill remaining episodes from episode_costs.jsonl (modern legacy VLA runs)
    for (task, ep_id), cost in sorted(costs_by_key.items()):
        if (task, ep_id) in by_key:
            continue
        lseed = cost.get("layout_seed")
        lpe = bool(cost.get("layout_per_episode", False))
        by_key[(task, ep_id)] = EpisodeRecord(
            episode_key=make_episode_key(task, lseed, lpe, ep_id),
            task=task,
            episode_id=ep_id,
            layout_seed=lseed,
            layout_per_episode=lpe,
            instruction="",
            success=bool(cost["success"]),
            steps=int(cost.get("steps", 0)),
            wall_seconds=float(cost.get("seconds", 0.0)),
            controller_seconds=float((cost.get("controller") or {}).get("seconds", 0.0)),
            controller_cpu_seconds=float((cost.get("controller") or {}).get("cpu_seconds", 0.0)),
            model_calls=dict(cost.get("model") or {}),
            episode_stats=dict(cost.get("episode_stats") or {}),
            controller={"mode": "vla", "legacy_source": "episode_costs"},
        )

    # 4. Fallback: oldest legacy VLA runs that only have .mp4 video filenames
    if not by_key:
        for mp4 in sorted(src.rglob("*.mp4")):
            m = LEGACY_VIDEO_RE.search(str(mp4).replace("\\", "/"))
            task = _infer_task(mp4, src)
            if not m or task is None:
                continue
            ep_id = int(m.group(2))
            by_key[(task, ep_id)] = EpisodeRecord(
                episode_key=make_episode_key(task, None, False, ep_id),
                task=task,
                episode_id=ep_id,
                layout_seed=None,
                layout_per_episode=False,
                instruction="",
                success=(m.group(1) == "success"),
                steps=0,
                wall_seconds=0.0,
                controller={"mode": "vla", "legacy_source": "mp4_filename"},
            )

    if not by_key:
        raise ValueError(f"No importable legacy episodes found in {src}")

    dst.mkdir(parents=True, exist_ok=True)
    ep_file = dst / "episodes.jsonl"
    if ep_file.exists() or (dst / "run.json").exists():
        raise FileExistsError(f"Legacy import would overwrite an existing run in {dst}")
    manifest = RunManifest(
        run_name=run_name or src.name,
        config={"controller": source_kind, "imported_from": str(src)},
        git_commit="unknown",
    )
    write_manifest(dst, manifest)
    for key in sorted(by_key):
        append_episode(dst, by_key[key])
    return len(by_key)
