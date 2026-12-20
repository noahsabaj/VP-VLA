"""Identify the actual experiment code and inputs, independent of checkout location."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from vpvla.config import REPO_ROOT, EvalConfig, MachineConfig
from vpvla.schema import current_git_commit


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_digest(root: Path, packages: Sequence[str]) -> str:
    """Hash actual source bytes, including uncommitted edits, but exclude caches and results."""
    digest = hashlib.sha256()
    for package in sorted(packages):
        for path in sorted((root / package).rglob("*")):
            if path.suffix in {".py", ".json", ".yaml", ".toml", ".yml"} and path.is_file():
                digest.update(path.relative_to(root).as_posix().encode() + b"\0")
                digest.update(file_digest(path).encode())
    return digest.hexdigest()


def checkout(root: Path) -> dict[str, Any]:
    commit = current_git_commit(root)
    dirty = None
    if commit != "unknown":
        result = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=normal"],
            cwd=root,
            text=True,
            capture_output=True,
        )
        if result.returncode == 0:
            dirty = bool(result.stdout)
    return {"commit": commit, "dirty": dirty}


def provenance(
    machine: MachineConfig, *, extra_packages: Sequence[str] = (), files: Mapping[str, Path] | None = None
) -> dict[str, Any]:
    """Record code, simulator and explicit artifact identities once, outside timed episodes."""
    simulator = Path(machine.simplerenv_path)
    info = checkout(REPO_ROOT)
    info["source_sha256"] = source_digest(REPO_ROOT, ["vpvla", "starVLA", *extra_packages])
    if machine.simplerenv_path and simulator.is_dir():
        info["simulator"] = checkout(simulator)
        info["simulator"]["source_sha256"] = source_digest(
            simulator, ["simpler_env", "ManiSkill2_real2sim/mani_skill2_real2sim"]
        )
    info["inputs"] = {
        key: {"path": str(path.resolve()), "sha256": file_digest(path)} for key, path in (files or {}).items()
    }
    return info


def eval_provenance(cfg: EvalConfig, machine: MachineConfig) -> dict[str, Any]:
    files: dict[str, Path] = {}
    if cfg.controller == "selector" and cfg.selector_path:
        files["selector"] = Path(cfg.selector_path)
    if cfg.needs_policy_server() and cfg.policy.kind == "vpvla":
        ckpt = Path(cfg.policy.ckpt_path or machine.default_ckpt)
        files["checkpoint"] = ckpt
        for name in ("config.json", "config.yaml", "dataset_statistics.json"):
            for folder in (ckpt.parent.parent, ckpt.parent):
                if (folder / name).is_file():
                    files[name] = folder / name
                    break
    if cfg.needs_policy_server() and cfg.policy.kind == "mimic":
        args = cfg.policy.policy_extra_args
        for index, arg in enumerate(args):
            flag, _, value = arg.partition("=")
            if flag in ("--stats", "--action-model"):
                files[flag] = Path(value or args[index + 1])
    info = provenance(machine, files=files)
    if cfg.needs_policy_server() and cfg.policy.kind == "mimic":
        info["mimic_checkpoints"] = str(Path(machine.mimic_checkpoints).resolve())
    return info


def check_identity(previous: dict[str, Any], current: dict[str, Any]) -> None:
    """A docs-only commit is fine. Changes to runtime source or model bytes are not."""
    for key in ("source_sha256", "simulator", "inputs", "mimic_checkpoints"):
        if previous.get(key) != current.get(key):
            raise ValueError(f"Cannot resume: {key} changed. Use a new run name.")


def check_config(previous: dict[str, Any], current: dict[str, Any], *, ignore: set[str]) -> None:
    """Compare serialized values (a tuple in Python and a JSON list are equivalent)."""
    keys = (set(previous) | set(current)) - ignore
    diff = [
        k
        for k in sorted(keys)
        if k not in previous
        or k not in current
        or json.dumps(previous[k], sort_keys=True) != json.dumps(current[k], sort_keys=True)
    ]
    if diff:
        raise ValueError(f"Cannot resume: changed configuration fields {', '.join(diff)}. Use a new run name.")


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """One writer per run, including simultaneous resumptions. Released even on a crash."""
    import fcntl

    run_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(run_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing {run_dir}") from exc
        yield
    finally:
        os.close(fd)
