"""Human-Free Live Imitation orchestrator and SimplerEnv worker loop.

Orchestrator mode launches `vpvla.services.live_learner` (in STARVLA_PYTHON) alongside SAM 3.1
and optional VLM servers, then dispatches `--worker-job` inside SIMPLER_PYTHON to run wall-clock
live imitation episodes with periodic frozen-snapshot autonomous evaluations on disjoint `iid16`
test layouts.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.config import REPO_ROOT, MachineConfig
from vpvla.controllers import (
    InterventionConfig,
    InterventionMonitor,
    LiveImitationController,
    LivePolicyClient,
    MotionExecutor,
    MPlibPlanner,
    ObjectLocalizer,
    PickAndPlaceController,
    RuleTaskPlanner,
    TwoModelASM,
    VlmTaskPlanner,
)
from vpvla.runner.gpu_guard import SETTING as OFF_LIMITS_ENV
from vpvla.runner.gpu_guard import wrap_command
from vpvla.runner.live_runs import fresh_probe, live_run, publish_probe, restore_progress, validate_live
from vpvla.runner.servers import allocate_ports, wait_port
from vpvla.scenes import DepthNoise, MissingDepth, suite_tasks
from vpvla.services.sam31 import SAMClient
from vpvla.services.vlm import VLMClient
from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env
from vpvla.sim.evaluator import evaluate_episode


@dataclass
class LiveRunConfig:
    """Complete declarative configuration for one Human-Free Live Imitation experiment."""

    name: str
    tasks: list[str] = field(default_factory=lambda: ["PutCarrotOnPlateInScene-v0"])
    out_root: str = str(REPO_ROOT / "output" / "live_imitation")
    update_mode: str = "live"  # "live" | "batch" | "offline"
    trigger_mode: str = "progress_watchdog"  # "progress_watchdog" | "curriculum_random" | "always_policy"
    handback_mode: str = "finish"  # "finish" | "after_lift"
    backbone: str = "resnet34"
    image_size: int = 128
    chunk_horizon: int = 5
    execute_steps: int = 3
    use_visual_prompts: bool = False
    task_source: str = "rule"  # "rule" | "vlm"
    target_source: str = "camera"  # "camera" | "sim"
    selector_path: str | None = None
    minutes: float = 30.0
    max_episodes: int = 500
    eval_every_minutes: float = 5.0
    eval_episodes: int = 24
    train_layout_seed: int = 100
    eval_layout_seed: int = 16  # T_1 held-out test set (iid16)
    seed_episodes: int = 2
    rescue_step: int = 55
    uncertainty_threshold: float = 0.012
    batch_size: int = 256
    lr: float = 3e-4
    steps_per_block: int = 5
    batch_collect_episodes: int = 10
    batch_train_steps: int = 250
    offline_episodes: int = 40
    offline_train_steps: int = 3000
    new_data_ratio: float | None = None
    gpu: int = 0
    use_bf16: bool = True
    compile_model: bool = False
    save_videos: bool = False
    resume: bool = False
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LiveRunConfig:
        return cls(**data)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _build_planner(
    cfg: LiveRunConfig,
    endpoints: dict[str, Any],
    *,
    depth_noise: str = "none",
    missing_depth: str = "none",
) -> PickAndPlaceController:
    planner = MPlibPlanner(planning_time=2.0, cloud_voxel=0.01, use_screw_precheck=True)
    motion = MotionExecutor(planner=planner, planner_seed=cfg.seed)
    sam = (
        SAMClient(endpoints["host"], endpoints["sam_port"], unix_socket=endpoints.get("sam_socket"))
        if cfg.target_source == "camera" and endpoints.get("sam_port") is not None
        else None
    )
    localizer = ObjectLocalizer(sam_client=sam, target_source=cfg.target_source)
    task_planner: Any = (
        VlmTaskPlanner(VLMClient(endpoints["host"], endpoints["vlm_port"], unix_socket=endpoints.get("vlm_socket")))
        if cfg.task_source == "vlm" and endpoints.get("vlm_port") is not None
        else RuleTaskPlanner()
    )
    return PickAndPlaceController(
        motion=motion,
        localizer=localizer,
        task_planner=task_planner,
        depth_noise=DepthNoise(depth_noise, cfg.seed),
        missing_depth=MissingDepth(missing_depth, cfg.seed),
    )


def _run_eval_probe(
    cfg: LiveRunConfig,
    adapters: dict[str, SimplerAdapter],
    policy_client: LivePolicyClient,
    sam_client: SAMClient | None,
    run_dir: Path,
    probe_tag: str,
) -> dict[str, Any]:
    """Run pure-autonomous held-out evaluation on disjoint `iid16` layouts (zero interventions)."""
    policy_client.pause()
    t0 = time.perf_counter()
    st = policy_client.status()
    per_task: dict[str, float] = {}
    total_ok = 0
    total_eps = 0
    eval_dir = fresh_probe(run_dir / "eval_probes" / probe_tag)
    for task_idx, task_name in enumerate(cfg.tasks):
        ctrl = LiveImitationController(
            policy_client=policy_client,
            planner=None,
            monitor=InterventionMonitor(InterventionConfig(mode="always_policy")),
            image_size=cfg.image_size,
            execute_steps=cfg.execute_steps,
            task_id=task_idx,
            commit_to_learner=False,
            run_first_look=False,
            use_visual_prompts=cfg.use_visual_prompts,
            sam_client=sam_client,
            eval_ddim_eta=0.0,
            eval_seed=cfg.seed,
        )
        ok = 0
        for ep_id in range(cfg.eval_episodes):
            rec = evaluate_episode(
                adapter=adapters[task_name],
                controller=ctrl,
                task_name=task_name,
                episode_id=ep_id,
                run_dir=eval_dir,
                layout_seed=cfg.eval_layout_seed,
                layout_per_episode=True,
                save_video=cfg.save_videos,
            )
            ok += int(rec.success)
        per_task[task_name] = ok / max(1, cfg.eval_episodes)
        total_ok += ok
        total_eps += cfg.eval_episodes
    ckpt_path = run_dir / "checkpoints" / f"{probe_tag}.pt"
    policy_client.save_checkpoint(str(ckpt_path), include_buffer=False)

    return {
        "probe_tag": probe_tag,
        "eval_success": total_ok / max(1, total_eps),
        "eval_ok": total_ok,
        "eval_total": total_eps,
        "per_task_success": per_task,
        "eval_seconds": time.perf_counter() - t0,
        "learner_status": st,
    }


def run_worker(job: dict[str, Any]) -> None:
    """SimplerEnv worker loop executed inside SIMPLER_PYTHON."""
    ensure_headless_env()
    cfg = LiveRunConfig.from_dict(job["config"])
    machine = MachineConfig(**job["machine"])
    endpoints = dict(job["endpoints"])
    run_dir = Path(job["run_dir"])
    train_log_path = run_dir / "train_episodes.jsonl"

    policy_client = LivePolicyClient(
        endpoints["host"],
        endpoints["learner_port"],
        unix_socket=endpoints.get("learner_socket"),
    )
    sam_client = (
        SAMClient(endpoints["host"], endpoints["sam_port"], unix_socket=endpoints.get("sam_socket"))
        if cfg.use_visual_prompts and endpoints.get("sam_port") is not None
        else None
    )
    asm = TwoModelASM.load(cfg.selector_path) if cfg.selector_path else None
    planner = _build_planner(cfg, endpoints)
    offline = cfg.update_mode == "offline"
    existing_curve, existing_train = restore_progress(run_dir, policy_client, offline=offline)
    monitor = InterventionMonitor(
        InterventionConfig(
            mode=cfg.trigger_mode,  # type: ignore[arg-type]
            handback_mode=cfg.handback_mode,  # type: ignore[arg-type]
            seed_episodes=cfg.seed_episodes,
            rescue_step=cfg.rescue_step,
            uncertainty_threshold=cfg.uncertainty_threshold,
            seed=cfg.seed,
        ),
        asm=asm,
        episodes_seen=len(existing_train),
    )

    adapters = {t: SimplerAdapter(t, machine.simplerenv_path) for t in cfg.tasks}
    prior_active_s = float(existing_curve[-1]["active_wall_seconds"]) if existing_curve else 0.0
    ep_counter = len(existing_train)

    try:
        # Active wall-clock timer excludes evaluation probe overhead (reports pure learning time from power-on)
        active_s = prior_active_s
        next_eval_s = (int(active_s // (cfg.eval_every_minutes * 60.0)) + 1) * (cfg.eval_every_minutes * 60.0)

        if offline:
            if existing_curve:
                return
            policy_client.resume()
            # Offline baseline: collect offline_episodes planner demos, then train offline_train_steps
            t_demo0 = time.perf_counter()
            for idx in range(ep_counter, cfg.offline_episodes):
                task_idx = idx % len(cfg.tasks)
                task_name = cfg.tasks[task_idx]
                ctrl = LiveImitationController(
                    policy_client=policy_client,
                    planner=planner,
                    monitor=InterventionMonitor(
                        InterventionConfig(mode="progress_watchdog", seed_episodes=cfg.offline_episodes + 1),
                        asm=asm,
                    ),
                    image_size=cfg.image_size,
                    execute_steps=cfg.execute_steps,
                    task_id=task_idx,
                    commit_to_learner=True,
                    run_first_look=True,
                    use_visual_prompts=cfg.use_visual_prompts,
                    sam_client=sam_client,
                )
                rec = evaluate_episode(
                    adapter=adapters[task_name],
                    controller=ctrl,
                    task_name=task_name,
                    episode_id=idx,
                    run_dir=run_dir / "offline_demos",
                    layout_seed=cfg.train_layout_seed,
                    layout_per_episode=True,
                    save_video=False,
                )
                _append_jsonl(
                    train_log_path,
                    {"episode_idx": idx, "task": task_name, "success": rec.success, "controller": rec.controller},
                )
            demo_s = time.perf_counter() - t_demo0

            t_tr0 = time.perf_counter()
            train_res = policy_client.train_steps(cfg.offline_train_steps)
            if train_res["steps_run"] != cfg.offline_train_steps:
                raise RuntimeError(f"Offline training stopped early: {train_res}")
            train_s = time.perf_counter() - t_tr0
            active_s += demo_s + train_s

            probe = _run_eval_probe(cfg, adapters, policy_client, sam_client, run_dir, "offline_final")
            row = {
                "active_wall_seconds": active_s,
                "active_minutes": active_s / 60.0,
                "demo_seconds": demo_s,
                "offline_train_seconds": train_s,
                "train_episodes": cfg.offline_episodes,
                "offline_train_res": train_res,
                **probe,
            }
            publish_probe(run_dir, policy_client, row)
            print(
                f"[offline] demos={demo_s / 60:.1f}m train={train_s / 60:.1f}m "
                f"total={active_s / 60:.1f}m eval={100 * probe['eval_success']:.1f}%",
                flush=True,
            )
            return

        # Live or Batch-Online loop
        if not existing_curve:
            probe0 = _run_eval_probe(cfg, adapters, policy_client, sam_client, run_dir, "min_000")
            publish_probe(
                run_dir,
                policy_client,
                {
                    "active_wall_seconds": 0.0,
                    "active_minutes": 0.0,
                    "train_episodes": 0,
                    "recent_autonomy_frac": 0.0,
                    **probe0,
                },
            )

        budget_s = cfg.minutes * 60.0
        recent_autonomy = [float(row["autonomy_frac"]) for row in existing_train[-10:]]
        if active_s < budget_s and ep_counter < cfg.max_episodes:
            policy_client.resume()
        while active_s < budget_s and ep_counter < cfg.max_episodes:
            task_idx = ep_counter % len(cfg.tasks)
            task_name = cfg.tasks[task_idx]
            ctrl = LiveImitationController(
                policy_client=policy_client,
                planner=planner,
                monitor=monitor,
                image_size=cfg.image_size,
                execute_steps=cfg.execute_steps,
                task_id=task_idx,
                commit_to_learner=True,
                run_first_look=True,
                use_visual_prompts=cfg.use_visual_prompts,
                sam_client=sam_client,
            )
            t_ep0 = time.perf_counter()
            rec = evaluate_episode(
                adapter=adapters[task_name],
                controller=ctrl,
                task_name=task_name,
                episode_id=ep_counter,
                run_dir=run_dir / "train_rollouts",
                layout_seed=cfg.train_layout_seed,
                layout_per_episode=True,
                save_video=False,
            )
            ep_wall = time.perf_counter() - t_ep0
            active_s += ep_wall
            ep_counter += 1
            autonomy = float(rec.controller.get("autonomy_frac", 0.0))
            recent_autonomy.append(autonomy)
            _append_jsonl(
                train_log_path,
                {
                    "episode_idx": ep_counter - 1,
                    "active_wall_seconds": active_s,
                    "task": task_name,
                    "success": rec.success,
                    "steps": rec.steps,
                    "autonomy_frac": autonomy,
                    "trigger_reasons": rec.controller.get("trigger_reasons", []),
                    "policy_version_end": rec.controller.get("policy_version_end", 0),
                    "median_weight_age_ms": rec.controller.get("median_weight_age_ms", 0.0),
                    "median_chunk_std": rec.controller.get("median_chunk_std", 0.0),
                },
            )
            print(
                f"[ep {ep_counter:03d} | {active_s / 60:.1f}m] {task_name}: ok={rec.success} "
                f"auton={100 * autonomy:.0f}% ver={rec.controller.get('policy_version_end')} "
                f"trig={rec.controller.get('trigger_reasons')}",
                flush=True,
            )

            if active_s >= next_eval_s or active_s >= budget_s or ep_counter >= cfg.max_episodes:
                tag = f"min_{round(active_s / 60.0):03d}_ep{ep_counter:03d}"
                probe = _run_eval_probe(cfg, adapters, policy_client, sam_client, run_dir, tag)
                row = {
                    "active_wall_seconds": active_s,
                    "active_minutes": active_s / 60.0,
                    "train_episodes": ep_counter,
                    "recent_autonomy_frac": float(np.mean(recent_autonomy[-10:])) if recent_autonomy else 0.0,
                    **probe,
                }
                publish_probe(run_dir, policy_client, row)
                if active_s < budget_s and ep_counter < cfg.max_episodes:
                    policy_client.resume()
                print(
                    f"=== EVAL [{tag}] active={active_s / 60:.1f}m | eval_success={100 * probe['eval_success']:.1f}% "
                    f"| grad_steps={probe['learner_status'].get('grad_steps')} "
                    f"| lag={probe['learner_status'].get('median_weight_age_ms', 0.0):.1f}ms ===",
                    flush=True,
                )
                while next_eval_s <= active_s:
                    next_eval_s += cfg.eval_every_minutes * 60.0
    finally:
        for adapter in adapters.values():
            adapter.close()
        policy_client.close()
        if sam_client is not None:
            sam_client.close()


def launch_live_run(cfg: LiveRunConfig, machine: MachineConfig, *, dry_run: bool = False) -> Path:
    """Orchestrator: start learner + SAM/VLM servers, run SimplerEnv worker, and clean up."""
    run_dir = Path(cfg.out_root) / cfg.name
    validate_live(cfg, machine)

    need_sam = cfg.target_source == "camera" or cfg.use_visual_prompts
    need_vlm = cfg.task_source == "vlm"
    if dry_run:
        print(f"DRY RUN live_imitation {cfg.name} -> {run_dir}")
        print(f"  mode={cfg.update_mode} trigger={cfg.trigger_mode} handback={cfg.handback_mode} tasks={cfg.tasks}")
        print(f"  backbone={cfg.backbone} in_ch={6 if cfg.use_visual_prompts else 3} minutes={cfg.minutes}")
        print(f"  servers: learner=True sam={need_sam} vlm={need_vlm} gpu={cfg.gpu}")
        return run_dir

    with live_run(cfg, machine, "live_imitation") as run_dir:
        return _launch(cfg, machine, run_dir)


def _launch(cfg: LiveRunConfig, machine: MachineConfig, run_dir: Path) -> Path:
    need_sam = cfg.target_source == "camera" or cfg.use_visual_prompts
    need_vlm = cfg.task_source == "vlm"
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    sock_root = "/tmp" if os.path.isdir("/tmp") else tempfile.gettempdir()
    sock_dir = Path(tempfile.mkdtemp(prefix="vpvla_li_", dir=sock_root))
    ports = allocate_ports(1 + int(need_sam) + int(need_vlm))
    port_it = iter(ports)

    learner_port = next(port_it)
    learner_sock = str(sock_dir / "live_learner.sock")
    endpoints: dict[str, Any] = {"host": "127.0.0.1", "learner_port": learner_port, "learner_socket": learner_sock}

    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
    if machine.off_limits_gpus:
        env[OFF_LIMITS_ENV] = ",".join(str(i) for i in machine.off_limits_gpus)

    def _guard(cmd: list[str]) -> list[str]:
        return wrap_command(cmd, machine.simpler_python, machine.off_limits_gpus)

    learner_cmd = [
        machine.starvla_python,
        "-m",
        "vpvla.services.live_learner",
        "--port",
        str(learner_port),
        "--unix-socket",
        learner_sock,
        "--device",
        "cuda",
        "--backbone",
        cfg.backbone,
        "--in-channels",
        str(6 if cfg.use_visual_prompts else 3),
        "--image-size",
        str(cfg.image_size),
        "--chunk-horizon",
        str(cfg.chunk_horizon),
        "--execute-steps",
        str(cfg.execute_steps),
        "--num-tasks",
        str(len(cfg.tasks)),
        "--batch-size",
        str(cfg.batch_size),
        "--lr",
        str(cfg.lr),
        "--steps-per-block",
        str(cfg.steps_per_block),
        "--update-mode",
        cfg.update_mode,
        "--batch-collect-episodes",
        str(cfg.batch_collect_episodes),
        "--batch-train-steps",
        str(cfg.batch_train_steps),
        "--start-paused",
        "--checkpoint-every-steps",
        "0",
        "--checkpoint-dir",
        str(run_dir / "checkpoints"),
        "--seed",
        str(cfg.seed),
        "--tf32",
    ]
    if cfg.use_bf16:
        learner_cmd.append("--use-bf16")
    if cfg.compile_model:
        learner_cmd.append("--compile")
    if cfg.new_data_ratio is not None:
        learner_cmd += ["--new-data-ratio", str(cfg.new_data_ratio)]
    latest_ckpt = run_dir / "checkpoints" / "latest.pt"
    if cfg.resume and latest_ckpt.is_file():
        learner_cmd += ["--resume-from", str(latest_ckpt)]

    specs: list[tuple[str, int, str, list[str]]] = [("live_learner", learner_port, learner_sock, learner_cmd)]
    if need_sam:
        sam_port = next(port_it)
        sam_sock = str(sock_dir / "sam31.sock")
        endpoints.update(sam_port=sam_port, sam_socket=sam_sock)
        specs.append(
            (
                "sam31",
                sam_port,
                sam_sock,
                [
                    machine.sam31_python,
                    "-m",
                    "vpvla.services.sam31",
                    "--port",
                    str(sam_port),
                    "--unix-socket",
                    sam_sock,
                    "--tf32",
                ],
            )
        )
    if need_vlm:
        vlm_port = next(port_it)
        vlm_sock = str(sock_dir / "vlm.sock")
        endpoints.update(vlm_port=vlm_port, vlm_socket=vlm_sock)
        specs.append(
            (
                "vlm",
                vlm_port,
                vlm_sock,
                [
                    machine.vlm_python,
                    "-m",
                    "vpvla.services.vlm",
                    "--port",
                    str(vlm_port),
                    "--unix-socket",
                    vlm_sock,
                    "--attn",
                    "sdpa",
                    "--tf32",
                ],
            )
        )

    procs: list[tuple[str, subprocess.Popen[Any], Any]] = []
    try:
        for name, _port, _sock, cmd in specs:
            fh = (log_dir / f"{name}.log").open("w", encoding="utf-8")
            proc = subprocess.Popen(_guard(cmd), cwd=str(REPO_ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
            procs.append((name, proc, fh))
        for (_name, port, sock, _cmd), (_, proc, _) in zip(specs, procs, strict=True):
            wait_port(port, proc=proc, unix_socket=sock)

        job_file = log_dir / "worker_job.json"
        job_payload = {
            "config": cfg.to_dict(),
            "machine": asdict(machine),
            "endpoints": endpoints,
            "run_dir": str(run_dir),
        }
        job_file.write_text(json.dumps(job_payload, indent=2) + "\n", encoding="utf-8")
        worker_cmd = _guard(
            [machine.simpler_python, "-m", "experiments.live_imitation.run_live", "--worker-job", str(job_file)]
        )
        res = subprocess.run(worker_cmd, cwd=str(REPO_ROOT), env=env)
        if res.returncode != 0:
            raise RuntimeError(f"Live imitation worker exited with code {res.returncode}; see {log_dir}")
    finally:
        for _, proc, fh in reversed(procs):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            fh.close()
        shutil.rmtree(sock_dir, ignore_errors=True)

    return run_dir


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Human-Free Live Imitation runner")
    p.add_argument("--worker-job", type=Path, default=None, help="Internal worker entry point (SIMPLER_PYTHON)")
    p.add_argument("--machine-config", type=Path, default=None)
    p.add_argument("--name", type=str, default="live_carrot")
    p.add_argument("--suite", default=None, choices=["simpler"])
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--out-root", default=str(REPO_ROOT / "output" / "live_imitation"))
    p.add_argument("--update-mode", default="live", choices=["live", "batch", "offline"])
    p.add_argument("--trigger-mode", default="progress_watchdog", choices=["progress_watchdog", "curriculum_random"])
    p.add_argument("--handback-mode", default="finish", choices=["finish", "after_lift"])
    p.add_argument("--backbone", default="resnet34", choices=["tiny", "resnet18", "resnet34"])
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--execute-steps", type=int, default=2)
    p.add_argument("--use-visual-prompts", action="store_true")
    p.add_argument("--task-source", default="rule", choices=["rule", "vlm"])
    p.add_argument("--target-source", default="camera", choices=["camera", "sim"])
    p.add_argument("--selector", default=None)
    p.add_argument("--minutes", type=float, default=30.0)
    p.add_argument("--max-episodes", type=int, default=500)
    p.add_argument("--eval-every-minutes", type=float, default=5.0)
    p.add_argument("--eval-episodes", type=int, default=24)
    p.add_argument("--train-layout-seed", type=int, default=100)
    p.add_argument("--eval-layout-seed", type=int, default=16)
    p.add_argument("--seed-episodes", type=int, default=2)
    p.add_argument("--rescue-step", type=int, default=55)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--offline-episodes", type=int, default=40)
    p.add_argument("--offline-train-steps", type=int, default=3000)
    p.add_argument("--batch-collect-episodes", type=int, default=10)
    p.add_argument("--batch-train-steps", type=int, default=250)
    p.add_argument("--new-data-ratio", type=float, default=None)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--save-videos", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.worker_job is not None:
        run_worker(json.loads(args.worker_job.read_text(encoding="utf-8")))
        return

    tasks = (
        list(args.tasks)
        if args.tasks
        else (list(suite_tasks(args.suite)) if args.suite else ["PutCarrotOnPlateInScene-v0"])
    )
    cfg = LiveRunConfig(
        name=args.name,
        tasks=tasks,
        out_root=args.out_root,
        update_mode=args.update_mode,
        trigger_mode=args.trigger_mode,
        handback_mode=args.handback_mode,
        backbone=args.backbone,
        image_size=args.image_size,
        execute_steps=args.execute_steps,
        use_visual_prompts=args.use_visual_prompts,
        task_source=args.task_source,
        target_source=args.target_source,
        selector_path=args.selector,
        minutes=args.minutes,
        max_episodes=args.max_episodes,
        eval_every_minutes=args.eval_every_minutes,
        eval_episodes=args.eval_episodes,
        train_layout_seed=args.train_layout_seed,
        eval_layout_seed=args.eval_layout_seed,
        seed_episodes=args.seed_episodes,
        rescue_step=args.rescue_step,
        batch_size=args.batch_size,
        offline_episodes=args.offline_episodes,
        offline_train_steps=args.offline_train_steps,
        batch_collect_episodes=args.batch_collect_episodes,
        batch_train_steps=args.batch_train_steps,
        new_data_ratio=args.new_data_ratio,
        gpu=args.gpu,
        use_bf16=not args.no_bf16,
        compile_model=args.compile,
        save_videos=args.save_videos,
        resume=args.resume,
        seed=args.seed,
    )
    launch_live_run(cfg, MachineConfig.resolve(args.machine_config), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
