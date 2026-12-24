"""Run one evaluation from its validated EvalConfig to the final episode count.

Verifies Python environments & GPU guard, writes `run.json`, starts required model servers via
`model_servers`, dispatches sharded work items across `K` `vpvla.runner.worker` subprocesses,
and supports automatic `--resume` via `episodes.jsonl`.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vpvla.config import EvalConfig, MachineConfig, _load_structured_file
from vpvla.policy_io import CONFIG_FILE, STATISTICS_FILE, run_file
from vpvla.policy_io import check_config as check_policy_config
from vpvla.provenance import check_config, check_identity, eval_models, eval_provenance, held_lock_fds, run_lock
from vpvla.scenes import get_task
from vpvla.schema import (
    EPISODES_FILE,
    MANIFEST_FILE,
    SCHEMA_VERSION,
    RunManifest,
    load_episodes,
    read_manifest,
    write_manifest,
)
from vpvla.store import REPO_ROOT

from .gpu_guard import wrap_command
from .servers import ServerEndpoints, child_env, exit_on_signals, model_servers, new_log_dir, stop_processes

WORKER_STAGGER_SECONDS = 1.5


def plan_work_items(cfg: EvalConfig, run_dir: Path | None = None) -> list[tuple[str, int]]:
    """Compute ordered (task, episode_id) work items, skipping already-completed episodes on resume."""
    tasks = cfg.resolved_tasks()
    done: set[tuple[str, int]] = set()
    if cfg.resume and run_dir is not None:
        for record in load_episodes(run_dir, allow_missing=True):
            if (
                record.task not in tasks
                or not 0 <= record.episode_id < cfg.layouts.episodes_for(record.task)
                or (record.layout_seed, record.layout_per_episode) != (cfg.layouts.seed, cfg.layouts.per_episode)
            ):
                raise ValueError(f"Unexpected episode or layout in {run_dir}: {record.episode_key}")
            done.add((record.task, record.episode_id))
    items: list[tuple[str, int]] = []
    # Interleave tasks by episode index so every task progresses evenly across workers
    per_task: dict[str, list[int]] = {}
    max_len = 0
    for task in tasks:
        total = cfg.layouts.episodes_for(task)
        start, end = cfg.episode_range if cfg.episode_range is not None else (0, total)
        eps = [e for e in range(start, min(end, total)) if (task, e) not in done]
        per_task[task] = eps
        max_len = max(max_len, len(eps))
    for i in range(max_len):
        for task in tasks:
            if i < len(per_task[task]):
                items.append((task, per_task[task][i]))
    return items


def shard_work_items(
    items: list[tuple[str, int]], workers: int, *, spread_tasks: bool = False
) -> list[list[tuple[str, int]]]:
    """Balance episode counts, optionally balancing each task's count as well."""
    if not items:
        return []
    k = max(1, min(workers, len(items)))
    shards: list[list[tuple[str, int]]] = [[] for _ in range(k)]
    if spread_tasks:
        # The normal item stream interleaves tasks. When the task count is a
        # multiple of k this can send every long episode to one worker.
        # Keep each task contiguous before distributing its pending episodes.
        items = sorted(items, key=lambda item: item[0])
    for idx, item in enumerate(items):
        shards[idx % k].append(item)
    return [s for s in shards if s]


def validate_machine_for_config(cfg: EvalConfig, machine: MachineConfig) -> None:
    """Verify every required interpreter and input before starting anything.

    Relative paths start at REPO_ROOT, because every server and worker runs there.
    """

    def check_file(path: str | Path, label: str) -> None:
        if not path or not (REPO_ROOT / path).is_file():
            raise FileNotFoundError(f"{label} not found: {str(REPO_ROOT / path) if path else 'not set'}")

    def check_dir(path: str, label: str) -> None:
        if not path or not (REPO_ROOT / path).is_dir():
            raise FileNotFoundError(f"{label} directory not found: {str(REPO_ROOT / path) if path else 'not set'}")

    check_file(machine.simpler_python, "SIMPLER_PYTHON")
    check_dir(machine.simplerenv_path, "SIMPLERENV_PATH")
    if cfg.needs_policy_server():
        if cfg.policy.kind == "mimic":
            check_file(machine.mimic_python, "MIMIC_PYTHON")
            check_dir(machine.mimic_checkpoints, "MIMIC_CHECKPOINTS")
        else:
            check_file(machine.starvla_python, "STARVLA_PYTHON")
            check_file(ckpt := cfg.checkpoint(machine), "VP-VLA checkpoint")
            for name in (CONFIG_FILE, STATISTICS_FILE):
                check_file(run_file(ckpt, name), f"{name} of the VP-VLA checkpoint")
            check_policy_config(_load_structured_file(run_file(ckpt, CONFIG_FILE)))
    if cfg.needs_vp_servers() or cfg.needs_planner():
        check_file(machine.sam31_python, "SAM31_PYTHON")
    models = eval_models(cfg)
    if models:
        check_file(machine.vlm_python, "VLM_PYTHON (or SAM3_PYTHON)")
    for name, model in models.items():
        # Anything else is a Hugging Face model id.
        if model.startswith(("./", "../", "/")):
            check_dir(model, f"{name} model")
    if cfg.controller == "selector" and cfg.selector_path:
        check_file(cfg.selector_path, "Selector model file")


def _verify_gpu_guard(machine: MachineConfig) -> None:
    if not machine.off_limits_gpus:
        return
    cmd = wrap_command(["true"], machine.simpler_python, machine.off_limits_gpus)
    res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env(machine), capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"OFF_LIMITS_GPUS guard failed before launch: {res.stderr.strip() or res.stdout.strip()}")


def _check_existing(cfg: EvalConfig, run_dir: Path) -> RunManifest | None:
    if not (run_dir / MANIFEST_FILE).exists():
        if (run_dir / EPISODES_FILE).exists():
            raise ValueError(f"Refusing to append to episodes without a manifest in {run_dir}")
        return None
    if not cfg.resume:
        raise FileExistsError(f"Run {run_dir} already exists. Pass --resume or pick a new name.")
    existing = read_manifest(run_dir)
    if existing.schema_version != SCHEMA_VERSION or existing.run_name != cfg.name:
        raise ValueError(f"Run identity or schema mismatch in {run_dir}")
    runtime = {"resume", "episode_range"}
    if not cfg.measure_energy:
        runtime.update({"workers", "gpu"})
    check_config(existing.config, cfg.to_dict(), ignore=runtime)
    return existing


def run_eval(cfg: EvalConfig, machine: MachineConfig, *, dry_run: bool = False) -> Path:
    """Validate config before launch, then hold the run lock through final verification."""
    cfg.validate()
    if cfg.gpu < 0 or cfg.gpu in machine.off_limits_gpus:
        raise ValueError(f"GPU {cfg.gpu} unavailable or off limits")
    run_dir = machine.run_dir(cfg.name).resolve()
    if scope := os.environ.get("VPVLA_OUTPUT_ROOT"):
        root = Path(scope).resolve()
        if run_dir == root or not run_dir.is_relative_to(root):
            raise ValueError(f"Choose a run directory below {root}")
    if dry_run:
        return _evaluate(cfg, machine, run_dir, dry_run=True)
    with run_lock(run_dir), exit_on_signals():
        return _evaluate(cfg, machine, run_dir, dry_run=False)


def _evaluate(cfg: EvalConfig, machine: MachineConfig, run_dir: Path, *, dry_run: bool) -> Path:
    existing = _check_existing(cfg, run_dir)
    items = plan_work_items(cfg, run_dir if cfg.resume else None)
    shards = shard_work_items(items, cfg.workers, spread_tasks=cfg.spread_tasks)

    if dry_run:
        print(f"DRY RUN: {cfg.name} ({cfg.controller}) -> {run_dir}")
        print(f"  tasks={len(cfg.resolved_tasks())} pending_episodes={len(items)} workers={len(shards)}")
        limits = [sum(cfg.episode_steps or get_task(name).default_steps for name, _ in s) for s in shards]
        print(f"  maximum control steps per worker: {limits}")
        print(
            f"  servers: policy={cfg.needs_policy_server()} vp={cfg.needs_vp_servers()} "
            f"planner_sam={cfg.needs_planner()} planner_vlm={cfg.needs_planner_vlm()}"
        )
        return run_dir

    if not items:
        print(f"{cfg.name}: all episodes already completed in {run_dir}")
        return run_dir

    validate_machine_for_config(cfg, machine)
    _verify_gpu_guard(machine)
    info = eval_provenance(cfg, machine)
    if existing is None:
        write_manifest(run_dir, RunManifest(run_name=cfg.name, config=cfg.to_dict(), provenance=info))
    else:
        check_identity(existing.provenance, info)

    log_dir = new_log_dir(run_dir)
    t0 = time.perf_counter()
    with model_servers(cfg, machine, log_dir) as endpoints:
        _launch_workers(cfg, machine, endpoints, run_dir, shards, log_dir)

    elapsed = time.perf_counter() - t0
    records = load_episodes(run_dir, allow_missing=True)
    missing = set(items) - {(r.task, r.episode_id) for r in records}
    if missing:
        raise RuntimeError(f"{len(missing)} requested episodes missing after workers exited: {min(missing)}")
    rate = 100.0 * sum(r.success for r in records) / len(records) if records else 0.0
    print(f"DONE {cfg.name}: {len(records)} episodes, success={rate:.1f}% ({elapsed:.0f}s) -> {run_dir}")
    return run_dir


def _launch_workers(
    cfg: EvalConfig,
    machine: MachineConfig,
    endpoints: ServerEndpoints,
    run_dir: Path,
    shards: list[list[tuple[str, int]]],
    log_dir: Path,
) -> None:
    env = child_env(machine, cfg.gpu, worker=True)
    jobs_dir = log_dir / "jobs"
    jobs_dir.mkdir()

    procs: list[subprocess.Popen[Any]] = []
    try:
        for idx, shard in enumerate(shards):
            if idx:
                time.sleep(WORKER_STAGGER_SECONDS)
            job_file = jobs_dir / f"worker_{idx}.json"
            job_payload: dict[str, Any] = {
                "config": cfg.to_dict(),
                "endpoints": endpoints.to_dict(),
                "machine": asdict(machine),
                "run_dir": str(run_dir),
                "items": [[t, e] for t, e in shard],
            }
            job_file.write_text(json.dumps(job_payload, indent=2) + "\n", encoding="utf-8")
            cmd = wrap_command(
                [machine.simpler_python, "-m", "vpvla.runner.worker", "--job", str(job_file)],
                machine.simpler_python,
                machine.off_limits_gpus,
            )
            with (log_dir / f"worker_{idx}.log").open("w", encoding="utf-8") as log:
                procs.append(
                    subprocess.Popen(
                        cmd,
                        cwd=str(REPO_ROOT),
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=held_lock_fds(),
                    )
                )

        failed = [(idx, rc) for idx, proc in enumerate(procs) if (rc := proc.wait()) != 0]
        if failed:
            details = ", ".join(f"worker_{i} (exit {rc})" for i, rc in failed)
            raise RuntimeError(f"Evaluation workers failed: {details}; see {log_dir}")
    finally:
        stop_processes(procs)
