"""Shared run ownership and checkpoint boundaries for the live and memory experiments."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from vpvla.config import REPO_ROOT, MachineConfig
from vpvla.provenance import check_config, check_identity, model_directory, provenance, run_lock
from vpvla.scenes import get_task
from vpvla.schema import RunManifest, read_manifest, write_manifest


def validate_live(cfg: Any, machine: MachineConfig) -> None:
    if not cfg.tasks or len(set(cfg.tasks)) != len(cfg.tasks):
        raise ValueError("Specify at least one task and no duplicates")
    for task in cfg.tasks:
        get_task(task)
    if cfg.train_layout_seed == cfg.eval_layout_seed:
        raise ValueError("Training and evaluation layouts must be disjoint")
    if cfg.gpu < 0 or cfg.gpu in machine.off_limits_gpus:
        raise ValueError(f"GPU {cfg.gpu} unavailable or off limits")
    if not cfg.name.strip() or Path(cfg.name).name != cfg.name or cfg.name == "..":
        raise ValueError("Run name must be a single directory name")
    for key in (
        "minutes",
        "eval_every_minutes",
        "eval_episodes",
        "max_episodes",
        "batch_size",
        "steps_per_block",
        "execute_steps",
        "offline_episodes",
        "offline_train_steps",
    ):
        if getattr(cfg, key) <= 0:
            raise ValueError(f"{key} must be positive")
    if cfg.execute_steps > cfg.chunk_horizon:
        raise ValueError("execute_steps exceeds chunk horizon")


@contextmanager
def live_run(cfg: Any, machine: MachineConfig, experiment: str) -> Iterator[Path]:
    """Serialize writers and never overwrite the config of an earlier run."""
    validate_live(cfg, machine)
    root = (Path(cfg.out_root) / cfg.name).resolve()
    with run_lock(root):
        files = {"selector": Path(cfg.selector_path)} if cfg.selector_path else {}
        roles = ["simpler", "starvla"]
        if (
            cfg.target_source == "camera"
            or getattr(cfg, "use_visual_prompts", False)
            or getattr(cfg, "probe", None) == "cue_flash"
        ):
            roles.append("sam31")
        if cfg.task_source == "vlm":
            from vpvla.services.vlm import DEFAULT_VLM_PATH

            roles.append("vlm")
            files.update(model_directory(REPO_ROOT / DEFAULT_VLM_PATH))
        meta = provenance(machine, extra_packages=[f"experiments/{experiment}"], files=files, roles=roles)
        if "sam31" in roles:
            from vpvla.services.sam31 import SAM31_REVISION, SAM31_SHA256

            meta["inputs"]["sam31"] = {"revision": SAM31_REVISION, "sha256": SAM31_SHA256}
        config = {"experiment": experiment, **cfg.to_dict()}
        if (root / "run.json").exists():
            if not cfg.resume:
                raise FileExistsError(f"{root} already exists. Use --resume or choose a new name.")
            old = read_manifest(root)
            check_config(old.config, config, ignore={"resume", "out_root", "gpu"})
            check_identity(old.provenance, meta)
        elif any(root.iterdir()):
            raise FileExistsError(f"Unversioned run in {root}. Preserve it and use a new name.")
        else:
            write_manifest(root, RunManifest(cfg.name, config, provenance=meta))
        if not (root / "config.json").exists():
            (root / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")
        yield root


def _archive(path: Path) -> None:
    """Retain incomplete attempts outside all paths used for scoring."""
    backup = Path(tempfile.mkdtemp(prefix="interrupted-", dir=path.parent))
    os.replace(path, backup / path.name)


def fresh_probe(path: Path) -> Path:
    if path.exists():
        _archive(path)
    return path


def _restore_prefix(path: Path, count: int) -> list[dict[str, Any]]:
    data = path.read_bytes().splitlines(keepends=True) if path.exists() else []
    if len(data) < count:
        raise ValueError(f"{path} has {len(data)} rows but checkpoint requires {count}")
    rows = [json.loads(line) for line in data[:count]]
    if len(data) > count:
        backup = Path(tempfile.mkdtemp(prefix="interrupted-", dir=path.parent))
        # Link first so an interruption before the atomic replace leaves the original intact.
        os.link(path, backup / path.name)
        tmp = backup / "prefix.tmp"
        tmp.write_bytes(b"".join(data[:count]))
        os.replace(tmp, path)
    return rows


def restore_progress(root: Path, client: Any, *, offline: bool) -> tuple[list[dict], list[dict]]:
    """Recover the last *evaluated* snapshot, not an arbitrary in-flight training step."""
    state = client.status()
    if not state["paused"]:
        raise RuntimeError("Learner must start paused")
    count = state["total_episodes"]
    curve = root / "live_curve.jsonl"
    completed = 0
    if (root / "checkpoints/latest.pt").is_file():
        for i, line in enumerate(curve.read_text().splitlines(), 1):
            row = json.loads(line)
            if row["train_episodes"] == count and row["learner_status"]["grad_steps"] == state["grad_steps"]:
                completed = i
                break
        if not completed:
            raise ValueError("Checkpoint and evaluation curve disagree")
    elif count:
        raise ValueError("Cannot resume training without a checkpoint")
    history = _restore_prefix(curve, completed)
    train = _restore_prefix(root / "train_episodes.jsonl", count)
    _restore_prefix(root / ("offline_demos" if offline else "train_rollouts") / "episodes.jsonl", count)
    return history, train


def publish_probe(root: Path, client: Any, row: dict[str, Any]) -> None:
    """Publish latest.pt last. A crash before that point rolls back to the previous probe."""
    state = client.status()
    if not state["paused"] or state["total_episodes"] != row["train_episodes"]:
        raise RuntimeError("Learner and episode journal are out of sync")
    if state["grad_steps"] != row["learner_status"]["grad_steps"]:
        raise RuntimeError("Weights changed during evaluation")
    with (root / "live_curve.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    client.save_checkpoint(str(root / "checkpoints/latest.pt"), include_buffer=True)
