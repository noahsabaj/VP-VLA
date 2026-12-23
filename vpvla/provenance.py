"""Identify the actual experiment code and inputs, independent of checkout location."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from vpvla.config import REPO_ROOT, EvalConfig, MachineConfig, checkpoint_sidecar
from vpvla.schema import MANIFEST_FILE, RunManifest, current_git_commit, read_manifest, write_manifest

_held_locks: list[int] = []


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
    models: Mapping[str, str] | None = None,
    roles: Sequence[str] = ("simpler",),
) -> dict[str, Any]:
    """Record code, simulator and explicit artifact identities once, outside timed episodes.

    `models` are Hugging Face style folders or hub ids. The bytes behind a hub id are not identified,
    which its null digest states.
    """
    from vpvla.environment import inventory

    files, unidentified = dict(files or {}), {}
    for name, model in (models or {}).items():
        local = model_directory(REPO_ROOT / model, name)
        files.update(local)
        if not local:
            unidentified[name] = {"model_id": model, "sha256": None}
    simulator = REPO_ROOT / machine.simplerenv_path
    info = checkout(REPO_ROOT)
    info["environment"] = inventory(machine, roles)
    info["source_sha256"] = source_digest(REPO_ROOT, ["vpvla", "starVLA", *extra_packages])
    if machine.simplerenv_path and simulator.is_dir():
        info["simulator"] = checkout(simulator)
        info["simulator"]["source_sha256"] = source_digest(
            simulator, ["simpler_env", "ManiSkill2_real2sim/mani_skill2_real2sim"]
        )
    info["inputs"] = {key: {"path": str(path.resolve()), "sha256": file_digest(path)} for key, path in files.items()}
    info["inputs"].update(unidentified)
    return info


def require_clean(meta: Mapping[str, Any], commit: str | None = None, name: str = "") -> None:
    """Reject a modified or unidentified checkout of this code or the simulator, or another commit than expected.

    `checkout` records dirty=None when git cannot read the folder, so only an explicit False is clean.
    """
    simulator = meta.get("simulator") or {}
    if (
        meta.get("dirty") is not False
        or simulator.get("dirty") is not False
        or "unknown" in (meta.get("commit", "unknown"), simulator.get("commit"))
        or (commit is not None and meta["commit"] != commit)
    ):
        raise ValueError(f"Modified or unknown source revision{f' in {name}' if name else ''}")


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


def model_directory(folder: Path, name: str) -> dict[str, Path]:
    """Include local model shards, tokenizers and processor settings, excluding documentation and caches."""
    return {
        f"{name}/{p.name}": p
        for p in sorted(folder.glob("*"))
        if p.suffix in {".safetensors", ".bin", ".json", ".txt", ".model", ".jinja"} and p.is_file()
    }


def eval_models(cfg: EvalConfig) -> dict[str, str]:
    """Model folders or hub ids that the VLM and depth servers of this run load."""
    models = {}
    if cfg.needs_vp_servers() or cfg.needs_planner_vlm():
        from vpvla.services.vlm import DEFAULT_VLM_PATH

        vlm_args = cfg.policy.vlm_extra_args if cfg.needs_vp_servers() else []
        models["vlm"] = _option(vlm_args, "--model-path", DEFAULT_VLM_PATH)
    if cfg.needs_depth_server():
        models["depth"] = cfg.planner.depth_model
    return models


def eval_provenance(cfg: EvalConfig, machine: MachineConfig) -> dict[str, Any]:
    from vpvla.scenes import measured_depth

    files: dict[str, Path] = {}
    if cfg.noise.missing_depth in measured_depth.MODES:
        files["depth_bank"] = measured_depth.bank_path()
    args = cfg.policy.policy_extra_args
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
        files["selector"] = REPO_ROOT / cfg.selector_path
    if cfg.needs_policy_server() and cfg.policy.kind == "vpvla":
        files["checkpoint"] = ckpt = cfg.checkpoint(machine)
        for name in ("config.json", "config.yaml", "dataset_statistics.json"):
            if sidecar := checkpoint_sidecar(ckpt, name):
                files[name] = sidecar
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
    models = eval_models(cfg)
    if models:
        roles.append("vlm")
    info = provenance(machine, files=files, models=models, roles=roles)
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


def open_run(root: Path, name: str, config: dict[str, Any], meta: dict[str, Any], *, ignore: Iterable[str] = ()) -> None:
    """Start a versioned run in `root`, or check that the run already there has the same name, settings and code."""
    if (root / MANIFEST_FILE).exists():
        old = read_manifest(root)
        if old.run_name != name:
            raise ValueError(f"{root} holds run {old.run_name!r}, not {name!r}. Do not rename run directories.")
        check_config(old.config, config, ignore=set(ignore))
        check_identity(old.provenance, meta)
    elif any(root.iterdir()):
        raise FileExistsError(f"Unversioned run in {root}. Preserve it and use a new name.")
    else:
        write_manifest(root, RunManifest(name, config, provenance=meta))


def held_lock_fds() -> tuple[int, ...]:
    """Lock descriptors to pass to processes that write episodes, so that they hold the lock as well."""
    return tuple(_held_locks)


@contextmanager
def run_lock(run_dir: Path) -> Iterator[None]:
    """One writer per run, including simultaneous resumptions.

    The lock is free once this process and every worker started with `held_lock_fds` have exited. A worker that
    outlives a killed orchestrator therefore still blocks a resume.
    """
    import fcntl

    run_dir.mkdir(parents=True, exist_ok=True)
    fd = os.open(run_dir, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another process is writing {run_dir}") from exc
        _held_locks.append(fd)
        try:
            yield
        finally:
            _held_locks.remove(fd)
    finally:
        os.close(fd)
