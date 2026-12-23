"""Shared run ownership and checkpoint boundaries for the live and memory experiments."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vpvla.config import REPO_ROOT, MachineConfig
from vpvla.provenance import held_lock_fds, open_run, provenance, run_lock
from vpvla.scenes import get_task

from .gpu_guard import wrap_command
from .servers import (
    ServerSpec,
    allocate_ports,
    child_env,
    exit_on_signals,
    make_socket_dir,
    new_log_dir,
    running_servers,
)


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
        "batch_collect_episodes",
        "batch_train_steps",
        "offline_episodes",
        "offline_train_steps",
    ):
        if getattr(cfg, key) <= 0:
            raise ValueError(f"{key} must be positive")
    if cfg.execute_steps > cfg.chunk_horizon:
        raise ValueError("execute_steps exceeds chunk horizon")
    if cfg.update_mode == "offline" and (cfg.handback_mode, cfg.trigger_mode) != ("finish", "progress_watchdog"):
        raise ValueError("Offline demonstrations always run to the end. Omit handback_mode and trigger_mode.")
    if cfg.update_mode == "offline" and cfg.selector_path:
        raise ValueError("Offline demonstrations always come from the planner. Omit selector_path.")
    if cfg.new_data_ratio is not None:
        raise ValueError("new_data_ratio has no effect, because no runner mixes online and offline episodes")


@contextmanager
def live_run(cfg: Any, machine: MachineConfig, experiment: str) -> Iterator[Path]:
    """Serialize writers and never overwrite the config of an earlier run."""
    validate_live(cfg, machine)
    root = (Path(cfg.out_root) / cfg.name).resolve()
    with run_lock(root), exit_on_signals():
        files = {"selector": REPO_ROOT / cfg.selector_path} if cfg.selector_path else {}
        models = {}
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
            models["vlm"] = DEFAULT_VLM_PATH
        if hasattr(cfg, "vision_model_id"):
            from vpvla.live.vision import get_frozen_backbone_spec, is_frozen_backbone

            if is_frozen_backbone(cfg.backbone):
                models["vision"] = cfg.vision_model_id or get_frozen_backbone_spec(cfg.backbone).default_model_id
        meta = provenance(machine, extra_packages=[f"experiments/{experiment}"], files=files, models=models, roles=roles)
        if "sam31" in roles:
            from vpvla.services.sam31 import SAM31_REVISION, SAM31_SHA256

            meta["inputs"]["sam31"] = {"revision": SAM31_REVISION, "sha256": SAM31_SHA256}
        config = {"experiment": experiment, **cfg.to_dict()}
        if (root / "run.json").exists() and not cfg.resume:
            raise FileExistsError(f"{root} already exists. Use --resume or choose a new name.")
        open_run(root, cfg.name, config, meta, ignore={"resume", "out_root", "gpu"})
        if not (root / "config.json").exists():
            (root / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2) + "\n")
        yield root


def launch_live(
    cfg: Any,
    machine: MachineConfig,
    run_dir: Path,
    learner_cmd: Callable[[int, str], list[str]],
    worker_module: str,
    *,
    need_sam: bool,
    need_vlm: bool,
) -> None:
    """Run the learner, detector and VLM servers and one simulator worker inside `live_run`.

    `learner_cmd` receives the learner's port and Unix socket. The worker module reads `--worker-job FILE`.
    """

    def service(python: str, name: str, *flags: str) -> Callable[[int, str], list[str]]:
        module = f"vpvla.services.{name}"
        return lambda port, sock: [python, "-m", module, "--port", str(port), "--unix-socket", sock, *flags]

    commands = [("learner", "live_learner", learner_cmd)]
    if need_sam:
        commands.append(("sam", "sam31", service(machine.sam31_python, "sam31", "--tf32")))
    if need_vlm:
        commands.append(("vlm", "vlm", service(machine.vlm_python, "vlm", "--attn", "sdpa", "--tf32")))

    log_dir = new_log_dir(run_dir)
    socket_dir = make_socket_dir("vpvla_l_")
    try:
        endpoints: dict[str, Any] = {"host": "127.0.0.1"}
        specs = []
        for (role, name, command), port in zip(commands, allocate_ports(len(commands)), strict=True):
            sock = str(socket_dir / f"{name}.sock")
            endpoints.update({f"{role}_port": port, f"{role}_socket": sock})
            specs.append(ServerSpec(name, port, command(port, sock), log_dir / f"{name}.log", unix_socket=sock))
        job_file = log_dir / "worker_job.json"
        job = {"config": cfg.to_dict(), "machine": asdict(machine), "endpoints": endpoints, "run_dir": str(run_dir)}
        job_file.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        worker = wrap_command(
            [machine.simpler_python, "-m", worker_module, "--worker-job", str(job_file)],
            machine.simpler_python,
            machine.off_limits_gpus,
        )
        with running_servers(specs, machine, child_env(machine, cfg.gpu)):
            env = child_env(machine, cfg.gpu, worker=True)
            result = subprocess.run(worker, cwd=str(REPO_ROOT), env=env, pass_fds=held_lock_fds())
        if result.returncode != 0:
            raise RuntimeError(
                f"{worker_module} worker exited with code {result.returncode}; its traceback is above, "
                f"and the service logs are in {log_dir}"
            )
    finally:
        shutil.rmtree(socket_dir, ignore_errors=True)


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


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
