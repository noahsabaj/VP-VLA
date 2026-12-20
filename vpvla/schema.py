"""Unified on-disk run schema: `run.json` (manifest) and `episodes.jsonl` (per-episode records).

Replaces the 4 separate legacy JSONL schemas (episode_costs.jsonl, planner_stats.jsonl,
agent_stats.jsonl, frames.jsonl) and .mp4-filename outcome parsing with one self-contained,
schema-versioned format per run directory.
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .scenes import layout_label

SCHEMA_VERSION = 2
MANIFEST_FILE = "run.json"
EPISODES_FILE = "episodes.jsonl"


def current_git_commit(repo_root: Path | None = None) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=repo_root or Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def make_episode_key(task: str, layout_seed: int | None, layout_per_episode: bool, episode_id: int) -> str:
    return f"{task}/{layout_label(layout_seed, layout_per_episode)}/{episode_id}"


@dataclass
class RunManifest:
    """Immutable metadata written to `<run_dir>/run.json` when an evaluation starts."""

    run_name: str
    config: dict[str, Any]
    git_commit: str = ""
    created_at: str = ""
    server_metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if not self.git_commit:
            self.git_commit = current_git_commit()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunManifest:
        return cls(
            run_name=data["run_name"],
            config=dict(data["config"]),
            git_commit=data.get("git_commit", "unknown"),
            created_at=data.get("created_at", ""),
            server_metadata=dict(data.get("server_metadata") or {}),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
            provenance=dict(data.get("provenance") or {}),
        )


@dataclass
class EpisodeRecord:
    """Unified per-episode record written as one JSON line to `<run_dir>/episodes.jsonl`."""

    episode_key: str
    task: str
    episode_id: int
    layout_seed: int | None
    layout_per_episode: bool
    instruction: str
    success: bool
    steps: int
    wall_seconds: float
    controller_seconds: float = 0.0
    controller_cpu_seconds: float = 0.0
    gpu_energy_joules: float | None = None
    model_calls: dict[str, dict[str, int | float]] = field(default_factory=dict)
    episode_stats: dict[str, Any] = field(default_factory=dict)
    layout_truth: dict[str, Any] | None = None
    controller: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EpisodeRecord:
        if not isinstance(data["success"], bool):
            raise ValueError(f"Expected boolean success for {data['episode_key']}, got {data['success']!r}")
        raw_energy = data.get("gpu_energy_joules")
        return cls(
            episode_key=data["episode_key"],
            task=data["task"],
            episode_id=int(data["episode_id"]),
            layout_seed=data.get("layout_seed"),
            layout_per_episode=bool(data.get("layout_per_episode", False)),
            instruction=str(data.get("instruction", "")),
            success=bool(data["success"]),
            steps=int(data["steps"]),
            wall_seconds=float(data.get("wall_seconds", 0.0)),
            controller_seconds=float(data.get("controller_seconds", 0.0)),
            controller_cpu_seconds=float(data.get("controller_cpu_seconds", 0.0)),
            gpu_energy_joules=float(raw_energy) if raw_energy is not None else None,
            model_calls=dict(data.get("model_calls") or {}),
            episode_stats=dict(data.get("episode_stats") or {}),
            layout_truth=data.get("layout_truth"),
            controller=dict(data.get("controller") or {}),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )


def write_manifest(run_dir: str | Path, manifest: RunManifest) -> Path:
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / MANIFEST_FILE
    tmp = root / f".{MANIFEST_FILE}.tmp.{os.getpid()}"
    tmp.write_text(json.dumps(manifest.to_dict(), indent=2, default=float) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def read_manifest(run_dir: str | Path) -> RunManifest:
    path = Path(run_dir) / MANIFEST_FILE
    if not path.is_file():
        raise FileNotFoundError(f"No {MANIFEST_FILE} in {run_dir}")
    return RunManifest.from_dict(json.loads(path.read_text(encoding="utf-8")))


def append_episode(run_dir: str | Path, record: EpisodeRecord, filename: str = EPISODES_FILE) -> Path:
    """Append one episode record atomically (single line write) to `run_dir/filename`."""
    root = Path(run_dir)
    root.mkdir(parents=True, exist_ok=True)
    path = root / filename
    line = (json.dumps(record.to_dict(), default=float) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        if os.write(fd, line) != len(line):
            raise OSError(f"Incomplete episode write to {path}")
    finally:
        os.close(fd)
    return path


def load_episodes(run_dir: str | Path, *, allow_missing: bool = False) -> list[EpisodeRecord]:
    """Read all episodes from `<run_dir>/episodes.jsonl`, refusing duplicate (task, episode_id) pairs."""
    path = Path(run_dir) / EPISODES_FILE
    if not path.is_file():
        if allow_missing:
            return []
        raise FileNotFoundError(f"No {EPISODES_FILE} in {run_dir}")
    records: list[EpisodeRecord] = []
    seen: set[tuple[str, int]] = set()
    with path.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            if not raw.strip():
                continue
            rec = EpisodeRecord.from_dict(json.loads(raw))
            key = (rec.task, rec.episode_id)
            if key in seen:
                raise ValueError(f"{path}:{lineno}: duplicate record for {rec.task} episode {rec.episode_id}")
            seen.add(key)
            records.append(rec)
    return records


def completed_episode_ids(run_dir: str | Path) -> set[tuple[str, int]]:
    """Return {(task, episode_id)} already written in `run_dir`, for automatic --resume."""
    return {(r.task, r.episode_id) for r in load_episodes(run_dir, allow_missing=True)}


def matched_keys(
    left: dict[tuple[str, int], EpisodeRecord],
    right: dict[tuple[str, int], EpisodeRecord],
    *,
    allow_partial: bool = False,
    same_instruction: bool = False,
) -> list[tuple[str, int]]:
    """Pair identical physical trials, never just matching indices from different layout seeds.

    An instruction intervention is allowed for a general comparison. Training and replay
    require the same prompt when both logs include it. Some legacy exports omit prompts.
    """
    if not allow_partial and left.keys() != right.keys():
        raise ValueError(
            f"Unpaired episodes: {len(left.keys() - right.keys())} only in first run, "
            f"{len(right.keys() - left.keys())} only in second"
        )
    keys = sorted(left.keys() & right.keys())
    if not keys:
        raise ValueError("No matched episodes between runs")
    for key in keys:
        a, b = left[key], right[key]
        if (a.layout_seed, a.layout_per_episode) != (b.layout_seed, b.layout_per_episode):
            raise ValueError(f"Layout seed or mode mismatch for {key}: {a.episode_key} vs {b.episode_key}")
        if same_instruction and a.instruction and b.instruction and a.instruction != b.instruction:
            raise ValueError(f"Instruction mismatch for {key}: {a.instruction!r} vs {b.instruction!r}")
        if a.layout_truth and b.layout_truth:
            for name in ("source_xy", "target_xy", "source_yaw", "objects_xy"):
                if name in a.layout_truth and name in b.layout_truth:
                    import numpy as np

                    if not np.allclose(a.layout_truth[name], b.layout_truth[name], rtol=0, atol=1e-6):
                        raise ValueError(f"Layout geometry mismatch for {key} at {name}")
    return keys
