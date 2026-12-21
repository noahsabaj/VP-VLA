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
        before = os.fstat(fh.fileno())
        for chunk in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    after = path.stat()
    if not os.path.samestat(before, after) or (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Input changed while hashing {path}")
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
    machine: MachineConfig,
    *,
    extra_packages: Sequence[str] = (),
    files: Mapping[str, Path] | None = None,
    roles: Sequence[str] = ("simpler",),
) -> dict[str, Any]:
    """Record code, simulator and explicit artifact identities once, outside timed episodes."""
    from vpvla.environment import inventory

    simulator = Path(machine.simplerenv_path)
    info = checkout(REPO_ROOT)
    info["environment"] = inventory(machine, roles)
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


def _option(args: Sequence[str], flag: str, default: str = "") -> str:
    """Resolve the final argparse value, including --option=path overrides."""
    value = default
    for i, arg in enumerate(args):
        key, sep, inline = arg.partition("=")
        if key == flag:
            if not sep and (i + 1 == len(args) or args[i + 1].startswith("--")):
                raise ValueError(f"Missing value for {flag}")
            value = inline if sep else args[i + 1]
    return value


def model_directory(folder: Path) -> dict[str, Path]:
    """Include local model shards, tokenizers and processor settings, excluding documentation and caches."""
    return {
        f"vlm/{p.name}": p
        for p in sorted(folder.glob("*"))
        if p.suffix in {".safetensors", ".bin", ".json", ".txt", ".model", ".jinja"} and p.is_file()
    }


def eval_provenance(cfg: EvalConfig, machine: MachineConfig) -> dict[str, Any]:
    from vpvla.scenes import measured_depth

    files: dict[str, Path] = {}
    if cfg.noise.missing_depth in measured_depth.MODES:
        files["depth_bank"] = measured_depth.bank_path()
    args = cfg.policy.policy_extra_args
    if cfg.needs_vp_servers() or cfg.needs_planner_vlm():
        from vpvla.services.vlm import DEFAULT_VLM_PATH

        vlm_args = cfg.policy.vlm_extra_args if cfg.needs_vp_servers() else []
        folder = Path(_option(vlm_args, "--model-path", DEFAULT_VLM_PATH))
        files.update(model_directory(REPO_ROOT / folder))
    sam_args = {}
    if cfg.needs_vp_servers():
        sam_args["vp_sam"] = cfg.policy.sam_extra_args
    if cfg.needs_planner_sam():
        # An empty planner override shares the VP detector when there is one.
        sam_args["planner_sam"] = cfg.planner.sam_extra_args or sam_args.get("vp_sam", [])
    for name, flags in sam_args.items():
        if checkpoint := _option(flags, "--checkpoint"):
            files[name] = REPO_ROOT / checkpoint
    if cfg.controller == "selector" and cfg.selector_path:
        files["selector"] = Path(cfg.selector_path)
    if cfg.needs_policy_server() and cfg.policy.kind == "vpvla":
        ckpt = REPO_ROOT / _option(args, "--ckpt_path", cfg.policy.ckpt_path or machine.default_ckpt)
        files["checkpoint"] = ckpt
        for name in ("config.json", "config.yaml", "dataset_statistics.json"):
            for folder in (ckpt.parent.parent, ckpt.parent):
                if (folder / name).is_file():
                    files[name] = folder / name
                    break
    if cfg.needs_policy_server() and cfg.policy.kind == "mimic":
        from vpvla.services.mimic_video import EXPERIMENT, checkpoint_files

        def override(flag: str) -> Path | None:
            return REPO_ROOT / value if (value := _option(args, flag)) else None

        checkpoints = REPO_ROOT / _option(args, "--checkpoints", machine.mimic_checkpoints)
        files.update(
            checkpoint_files(
                checkpoints,
                _option(args, "--experiment", EXPERIMENT),
                override("--video-model"),
                override("--action-model"),
                override("--stats"),
            )
        )
    roles = ["simpler"]
    if cfg.needs_policy_server():
        roles.append("mimic" if cfg.policy.kind == "mimic" else "starvla")
    if sam_args:
        roles.append("sam31")
    if cfg.needs_vp_servers() or cfg.needs_planner_vlm() or cfg.needs_depth_server():
        roles.append("vlm")
    info = provenance(machine, files=files, roles=roles)
    if sam_args:
        from vpvla.services.sam31 import SAM31_REVISION, SAM31_SHA256

        for name in sam_args.keys() - files.keys():
            info["inputs"][name] = {"revision": SAM31_REVISION, "sha256": SAM31_SHA256}
    if cfg.needs_policy_server() and cfg.policy.kind == "mimic":
        info["mimic_checkpoints"] = str(checkpoints.resolve())
    return info


def check_identity(previous: dict[str, Any], current: dict[str, Any]) -> None:
    """A docs-only commit is fine. Changes to runtime source or model bytes are not."""
    for key in ("source_sha256", "simulator", "inputs", "mimic_checkpoints"):
        if previous.get(key) != current.get(key):
            raise ValueError(f"Cannot resume: {key} changed. Use a new run name.")
    if previous.get("environment") != current.get("environment"):
        from vpvla.environment import difference

        changes = list(difference(previous.get("environment", {}), current.get("environment", {})))
        raise ValueError(f"Cannot resume with a changed environment ({', '.join(changes)}). Use a new run name.")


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
