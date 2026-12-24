"""A run on disk: `run.json` (its manifest) and `episodes.jsonl` (one record for each episode)."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .codec import SpecError, decode, read_json
from .scenes import layout_label
from .spec import SCHEMA, Manifest

MANIFEST_FILE = "run.json"
EPISODES_FILE = "episodes.jsonl"


def make_episode_key(task: str, layout_seed: int | None, layout_per_episode: bool, episode_id: int) -> str:
    return f"{task}/{layout_label(layout_seed, layout_per_episode)}/{episode_id}"


def task_from_episode_key(key: str) -> str:
    return key.split("/", 1)[0]


@dataclass
class EpisodeRecord:
    """One episode, written as one JSON line to `<run_dir>/episodes.jsonl`."""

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
    depth_faults: dict[str, Any] = field(default_factory=dict)
    controller: dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA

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
            depth_faults=dict(data.get("depth_faults") or {}),
            controller=dict(data.get("controller") or {}),
            schema_version=int(data.get("schema_version", SCHEMA)),
        )


def read_manifest(run_dir: Path) -> Manifest | None:
    """run.json, or None for a run without one or with an older format, which only its pinned commit can read."""
    path = run_dir / MANIFEST_FILE
    data = read_json(path) if path.is_file() else {}
    return decode(Manifest, data, at=str(path)) if data.get("schema") == SCHEMA else None


def append_episode(run_dir: Path, record: EpisodeRecord) -> None:
    """Append one episode record in a single write, so that parallel workers never mix their lines."""
    path = run_dir / EPISODES_FILE
    line = (json.dumps(record.to_dict(), default=float) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_RDWR | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        end = os.fstat(fd).st_size
        if end and os.pread(fd, 1, end - 1) != b"\n":  # a full disk cut the last record
            line = b"\n" + line
        if os.write(fd, line) != len(line):
            raise OSError(f"Incomplete episode write to {path}")
    finally:
        os.close(fd)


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
            try:
                data = json.loads(raw)
            except json.JSONDecodeError:
                raise SpecError(f"{path}:{lineno} is not a complete record. --resume drops it") from None
            rec = EpisodeRecord.from_dict(data)
            key = (rec.task, rec.episode_id)
            if key in seen:
                raise ValueError(f"{path}:{lineno}: duplicate record for {rec.task} episode {rec.episode_id}")
            seen.add(key)
            records.append(rec)
    return records


def matched_keys(
    left: dict[tuple[str, int], EpisodeRecord],
    right: dict[tuple[str, int], EpisodeRecord],
    *,
    allow_partial: bool = False,
    same_instruction: bool = False,
) -> list[tuple[str, int]]:
    """Pair identical physical trials, never just matching indices from different layout seeds.

    An instruction intervention is allowed for a general comparison. Training and replay
    require the same prompt, unless one of the logs has none.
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
