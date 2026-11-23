"""Pure-Python EvalOrchestrator replacing all 6 legacy bash eval runners and common.sh.

Validates EvalConfig up front, verifies Python environments & GPU guard, writes `run.json`,
starts required model servers via `ServerManager`, dispatches sharded work items across `K`
`vpvla.runner.worker` subprocesses, and supports automatic `--resume` via `episodes.jsonl`.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from vpvla.config import REPO_ROOT, EvalConfig, MachineConfig
from vpvla.schema import RunManifest, completed_episode_ids, load_episodes, read_manifest, write_manifest

from .gpu_guard import SETTING as OFF_LIMITS_ENV
from .gpu_guard import wrap_command
from .servers import ServerEndpoints, ServerManager


def plan_work_items(cfg: EvalConfig, run_dir: Path | None = None) -> list[tuple[str, int]]:
    """Compute ordered (task, episode_id) work items, skipping already-completed episodes on resume."""
    tasks = cfg.resolved_tasks()
    done = completed_episode_ids(run_dir) if (cfg.resume and run_dir is not None) else set()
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


def shard_work_items(items: list[tuple[str, int]], workers: int) -> list[list[tuple[str, int]]]:
    """Split work items across up to `workers` non-empty balanced shards."""
    if not items:
        return []
    k = max(1, min(workers, len(items)))
    shards: list[list[tuple[str, int]]] = [[] for _ in range(k)]
    for idx, item in enumerate(items):
        shards[idx % k].append(item)
    return [s for s in shards if s]


def validate_machine_for_config(cfg: EvalConfig, machine: MachineConfig) -> None:
    """Verify every required Python interpreter and directory exists before starting anything."""

    def check_exe(path: str, label: str) -> None:
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"{label} not found: {path!r}")

    def check_dir(path: str, label: str) -> None:
        if not path or not os.path.isdir(path):
            raise FileNotFoundError(f"{label} directory not found: {path!r}")

    check_exe(machine.simpler_python, "SIMPLER_PYTHON")
    check_dir(machine.simplerenv_path, "SIMPLERENV_PATH")
    if cfg.needs_policy_server():
        if cfg.policy.kind == "mimic":
            check_exe(machine.mimic_python, "MIMIC_PYTHON")
            check_dir(machine.mimic_checkpoints, "MIMIC_CHECKPOINTS")
        else:
            check_exe(machine.starvla_python, "STARVLA_PYTHON")
            ckpt = cfg.policy.ckpt_path or machine.default_ckpt
            if not os.path.isfile(ckpt):
                raise FileNotFoundError(f"VP-VLA checkpoint not found: {ckpt!r}")
    if cfg.needs_vp_servers() or cfg.needs_planner_sam():
        check_exe(machine.sam31_python, "SAM31_PYTHON")
    if cfg.needs_vp_servers() or cfg.needs_planner_vlm():
        check_exe(machine.vlm_python, "VLM_PYTHON (or SAM3_PYTHON)")
    if cfg.controller == "selector" and cfg.selector_path and not os.path.isfile(cfg.selector_path):
        raise FileNotFoundError(f"Selector model file not found: {cfg.selector_path!r}")
    if cfg.planner.vlm_plan_answers and not os.path.isfile(cfg.planner.vlm_plan_answers):
        raise FileNotFoundError(f"Saved VLM plan answers file not found: {cfg.planner.vlm_plan_answers!r}")


def _verify_gpu_guard(machine: MachineConfig) -> None:
    if not machine.off_limits_gpus:
        return
    env = {**os.environ, OFF_LIMITS_ENV: ",".join(str(i) for i in machine.off_limits_gpus)}
    cmd = wrap_command(["true"], machine.simpler_python, machine.off_limits_gpus)
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"OFF_LIMITS_GPUS guard failed before launch: {res.stderr.strip() or res.stdout.strip()}")


def _prepare_run_dir(cfg: EvalConfig, run_dir: Path) -> None:
    manifest_path = run_dir / "run.json"
    if manifest_path.exists():
        if not cfg.resume:
            raise FileExistsError(
                f"Run directory {run_dir} already exists; pass --resume to continue or pick a new name"
            )
        existing = read_manifest(run_dir)
        if existing.config.get("controller") != cfg.controller:
            prev = existing.config.get("controller")
            raise ValueError(f"Cannot resume {run_dir}: existing controller={prev!r}, got {cfg.controller!r}")
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        write_manifest(run_dir, RunManifest(run_name=cfg.name, config=cfg.to_dict()))


def run_eval(cfg: EvalConfig, machine: MachineConfig, *, dry_run: bool = False) -> Path:
    """Validate config, start model servers, run sharded sim workers, and return `run_dir`."""
    cfg.validate()
    run_dir = machine.run_dir(cfg.name)
    items = plan_work_items(cfg, run_dir if cfg.resume else None)
    shards = shard_work_items(items, cfg.workers)

    if dry_run:
        print(f"DRY RUN: {cfg.name} ({cfg.controller}) -> {run_dir}")
        print(f"  tasks={len(cfg.resolved_tasks())} pending_episodes={len(items)} workers={len(shards)}")
        print(
            f"  servers: policy={cfg.needs_policy_server()} vp={cfg.needs_vp_servers()} "
            f"planner_sam={cfg.needs_planner_sam()} planner_vlm={cfg.needs_planner_vlm()} mps={cfg.resolved_mps()}"
        )
        return run_dir

    validate_machine_for_config(cfg, machine)
    _verify_gpu_guard(machine)
    _prepare_run_dir(cfg, run_dir)

    if not items:
        print(f"{cfg.name}: all episodes already completed in {run_dir}")
        return run_dir

    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = log_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    with ServerManager(cfg, machine, run_dir) as endpoints:
        _launch_workers(cfg, machine, endpoints, run_dir, shards, jobs_dir, log_dir)

    elapsed = time.perf_counter() - t0
    records = load_episodes(run_dir, allow_missing=True)
    rate = 100.0 * sum(r.success for r in records) / len(records) if records else 0.0
    print(f"DONE {cfg.name}: {len(records)} episodes, success={rate:.1f}% ({elapsed:.0f}s) -> {run_dir}")
    return run_dir


def _launch_workers(
    cfg: EvalConfig,
    machine: MachineConfig,
    endpoints: ServerEndpoints,
    run_dir: Path,
    shards: list[list[tuple[str, int]]],
    jobs_dir: Path,
    log_dir: Path,
) -> None:
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
    if cfg.measure_energy:
        env["ENERGY_GPU"] = str(cfg.gpu)
    if machine.off_limits_gpus:
        env[OFF_LIMITS_ENV] = ",".join(str(i) for i in machine.off_limits_gpus)

    procs: list[tuple[int, subprocess.Popen[Any], Any]] = []
    try:
        for idx, shard in enumerate(shards):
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
            log_fh = (log_dir / f"worker_{idx}.log").open("w", encoding="utf-8")
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=log_fh, stderr=subprocess.STDOUT)
            procs.append((idx, proc, log_fh))
            if idx + 1 < len(shards):
                time.sleep(1.5)

        failed = []
        for idx, proc, log_fh in procs:
            rc = proc.wait()
            log_fh.close()
            if rc != 0:
                failed.append((idx, rc))
        if failed:
            details = ", ".join(f"worker_{i} (exit {rc})" for i, rc in failed)
            raise RuntimeError(f"Evaluation workers failed: {details}; see {log_dir}")
    except KeyboardInterrupt:
        for _, proc, log_fh in procs:
            if proc.poll() is None:
                proc.terminate()
            log_fh.close()
        raise
