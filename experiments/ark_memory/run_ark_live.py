"""Ark-Routed Long-Horizon Memory Live Imitation orchestrator and SimplerEnv worker.

Supports side-by-side comparison of:
- `markov` (1-frame `LiveDiffusionPolicy`)
- `ark` (`learned`, `all_kv`, `all_linear`, `random_budget`, `periodic_budget`)
across memory probes (`cue_flash`, `blackout`, `none`) and real multi-step tasks
(`TwoStepSpoonAndCarrot-v0`, `NovelStackOnPlate-v0`), plus automatic end-of-run
zero-retraining Ark causal keyframe-rerouting diagnostics.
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
    TwoModelASM,
    VlmTaskPlanner,
)
from vpvla.live.vision import ALL_BACKBONES, get_frozen_backbone_spec, is_frozen_backbone
from vpvla.runner.gpu_guard import SETTING as OFF_LIMITS_ENV
from vpvla.runner.gpu_guard import wrap_command
from vpvla.runner.live_runs import fresh_probe, live_run, publish_probe, restore_progress, validate_live
from vpvla.runner.servers import allocate_ports, wait_port
from vpvla.scenes import DepthNoise, MissingDepth, get_task
from vpvla.services.sam31 import SAMClient
from vpvla.services.vlm import VLMClient
from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env
from vpvla.sim.evaluator import evaluate_episode

from .memory_probes import (
    BlackoutTransform,
    CueFlashTransform,
    TwoPlatesRuleTaskPlanner,
    make_routing_override_fn,
)


@dataclass
class ArkLiveRunConfig:
    """Complete declarative configuration for one Ark-memory Live Imitation experiment."""

    name: str
    tasks: list[str] = field(default_factory=lambda: ["CarrotOnNearPlate-v0", "CarrotOnFarPlate-v0"])
    out_root: str = str(REPO_ROOT / "output" / "ark_memory")
    policy_type: str = "ark"  # "markov" | "ark"
    ark_routing_mode: str = "learned"  # "learned" | "all_kv" | "all_linear" | "random_budget" | "periodic_budget"
    ark_target_linear_frac: float = 0.85
    ark_d_model: int = 256
    ark_layers: int = 3
    ark_heads: int = 8
    ark_kv_groups: int = 2
    ark_lora_rank: int = 16
    ark_approx_weight: float = 2.0
    ark_budget_lr: float = 0.05
    ark_async_shift: int = 0
    ark_async_mode: str = "exp_only"
    ark_async_layers: list[int] | None = None
    seq_len: int = 64
    iid_batch_size: int = 128
    iid_loss_weight: float = 0.5
    include_prev_action: bool = False
    ark_include_state: bool = False
    state_noise_std: float = 0.02
    mem_lag_max: int = 32
    mem_lag_prob: float = 0.75
    mem_dropout: float = 0.1
    no_current_vis_skip: bool = False
    grad_checkpoint_vision: bool = False
    probe: str = "none"  # "none" | "cue_flash" | "blackout"
    cue_steps: int = 5
    blackout_start: int = 12
    blackout_end: int = 24
    shared_task_id: bool = False
    update_mode: str = "live"  # "live" | "batch" | "offline"
    trigger_mode: str = "progress_watchdog"
    handback_mode: str = "finish"
    backbone: str = "resnet18"
    vision_model_id: str | None = None
    spatial_keypoint_channels: int = 96
    feat_noise_std: float = 0.02
    patch_dropout: float = 0.05
    feature_cache_device: str = "auto"
    vision_encode_batch_size: int = 32
    buffer_capacity: int = 50_000
    image_size: int = 160
    chunk_horizon: int = 5
    execute_steps: int = 2
    task_source: str = "rule"  # "rule" | "vlm"
    target_source: str = "camera"  # "camera" | "sim"
    selector_path: str | None = None
    minutes: float = 8.0
    max_episodes: int = 400
    eval_every_minutes: float = 4.0
    eval_episodes: int = 8  # per task
    train_layout_seed: int = 100
    eval_layout_seed: int = 16
    seed_episodes: int = 4
    rescue_step: int = 55
    uncertainty_threshold: float = 0.012
    batch_size: int = 16  # sequences for ark; transitions for markov
    lr: float = 3e-4
    weight_decay: float = 1e-2
    steps_per_block: int = 5
    offline_episodes: int = 40
    offline_train_steps: int = 2000
    new_data_ratio: float | None = None
    run_causal_eval: bool = True
    gpu: int = 0
    use_bf16: bool = True
    compile_model: bool = True
    save_videos: bool = False
    resume: bool = False
    seed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ArkLiveRunConfig:
        return cls(**data)


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row) + "\n")


def _make_probe_transform(
    cfg: ArkLiveRunConfig,
    *,
    sam_client: SAMClient | None,
    task_planner: TwoPlatesRuleTaskPlanner | None,
) -> Any | None:
    if cfg.probe == "cue_flash":
        return CueFlashTransform(cue_steps=cfg.cue_steps, sam_client=sam_client, task_planner=task_planner)
    if cfg.probe == "blackout":
        return BlackoutTransform(start_step=cfg.blackout_start, end_step=cfg.blackout_end)
    return None


def _build_planner(
    cfg: ArkLiveRunConfig,
    endpoints: dict[str, Any],
) -> tuple[PickAndPlaceController, SAMClient | None, TwoPlatesRuleTaskPlanner | None]:
    planner = MPlibPlanner(planning_time=2.0, cloud_voxel=0.01, use_screw_precheck=True)
    motion = MotionExecutor(planner=planner, planner_seed=cfg.seed)
    sam = (
        SAMClient(endpoints["host"], endpoints["sam_port"], unix_socket=endpoints.get("sam_socket"))
        if endpoints.get("sam_port") is not None
        else None
    )
    localizer = ObjectLocalizer(
        sam_client=sam if cfg.target_source == "camera" else None,
        target_source=cfg.target_source,
    )
    two_plates_planner: TwoPlatesRuleTaskPlanner | None = None
    if cfg.task_source == "vlm" and endpoints.get("vlm_port") is not None:
        task_planner: Any = VlmTaskPlanner(
            VLMClient(endpoints["host"], endpoints["vlm_port"], unix_socket=endpoints.get("vlm_socket"))
        )
    else:
        two_plates_planner = TwoPlatesRuleTaskPlanner(sam_client=sam)
        task_planner = two_plates_planner
    ctrl = PickAndPlaceController(
        motion=motion,
        localizer=localizer,
        task_planner=task_planner,
        depth_noise=DepthNoise("none", cfg.seed),
        missing_depth=MissingDepth("none", cfg.seed),
    )
    return ctrl, sam, two_plates_planner


def _run_eval_probe(
    cfg: ArkLiveRunConfig,
    adapters: dict[str, SimplerAdapter],
    policy_client: LivePolicyClient,
    sam_client: SAMClient | None,
    run_dir: Path,
    probe_tag: str,
    *,
    causal_mode: str = "learned",
    save_checkpoint: bool = True,
) -> dict[str, Any]:
    """Run frozen-weight pure-autonomous held-out evaluation under `causal_mode`."""
    policy_client.pause()
    t0 = time.perf_counter()
    use_mem = cfg.policy_type == "ark"
    need_temporal_vision = (
        is_frozen_backbone(cfg.backbone) and get_frozen_backbone_spec(cfg.backbone).temporal_stride > 0
    )
    use_ep_sync = use_mem or need_temporal_vision
    keyframe_window = (0, cfg.cue_steps) if cfg.probe == "cue_flash" else (0, max(1, cfg.blackout_start))
    override_fn = make_routing_override_fn(causal_mode, keyframe_steps=keyframe_window) if use_mem else None
    st = policy_client.status()
    per_task: dict[str, float] = {}
    total_ok = 0
    total_eps = 0
    kv_fracs: list[float] = []
    sample_timelines: list[dict[str, Any]] = []
    eval_dir = fresh_probe(run_dir / "eval_probes" / f"{probe_tag}_{causal_mode}")

    for task_idx, task_name in enumerate(cfg.tasks):
        eff_task_id = 0 if cfg.shared_task_id else task_idx
        probe_xform = _make_probe_transform(cfg, sam_client=sam_client, task_planner=None)
        ctrl = LiveImitationController(
            policy_client=policy_client,
            planner=None,
            monitor=InterventionMonitor(InterventionConfig(mode="always_policy")),
            image_size=cfg.image_size,
            execute_steps=cfg.execute_steps,
            task_id=eff_task_id,
            commit_to_learner=False,
            run_first_look=False,
            eval_ddim_eta=0.0,
            eval_seed=cfg.seed,
            use_episode_memory=use_ep_sync,
            session_id=f"eval_{probe_tag}_{causal_mode}_{task_idx}",
            obs_frame_transform=probe_xform,
            routing_override_fn=override_fn,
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
            mean_kv = rec.controller.get("mean_kv_retained_frac")
            if mean_kv is not None:
                kv_fracs.append(float(mean_kv))
            if len(sample_timelines) < 4 and rec.controller.get("router_timeline"):
                sample_timelines.append(
                    {
                        "task": task_name,
                        "episode_id": ep_id,
                        "success": bool(rec.success),
                        "steps": int(rec.steps),
                        "grasp_contact_steps": rec.controller.get("grasp_contact_steps", []),
                        "router_timeline": rec.controller["router_timeline"],
                    }
                )
        per_task[task_name] = ok / max(1, cfg.eval_episodes)
        total_ok += ok
        total_eps += cfg.eval_episodes

    if save_checkpoint:
        ckpt_path = run_dir / "checkpoints" / f"{probe_tag}.pt"
        policy_client.save_checkpoint(str(ckpt_path), include_buffer=False)

    if sample_timelines:
        tl_path = run_dir / f"timelines_{probe_tag}_{causal_mode}.json"
        tl_path.write_text(json.dumps(sample_timelines, indent=2), encoding="utf-8")

    return {
        "probe_tag": probe_tag,
        "causal_mode": causal_mode,
        "eval_success": total_ok / max(1, total_eps),
        "eval_ok": total_ok,
        "eval_total": total_eps,
        "per_task_success": per_task,
        "mean_kv_retained_frac": float(np.mean(kv_fracs)) if kv_fracs else None,
        "eval_seconds": time.perf_counter() - t0,
        "learner_status": st,
    }


def run_worker(job: dict[str, Any]) -> None:
    """SimplerEnv worker loop executed inside SIMPLER_PYTHON."""
    ensure_headless_env()
    cfg = ArkLiveRunConfig.from_dict(job["config"])
    machine = MachineConfig(**job["machine"])
    endpoints = dict(job["endpoints"])
    run_dir = Path(job["run_dir"])
    train_log_path = run_dir / "train_episodes.jsonl"

    policy_client = LivePolicyClient(
        endpoints["host"],
        endpoints["learner_port"],
        unix_socket=endpoints.get("learner_socket"),
    )
    planner, sam_client, two_plates_planner = _build_planner(cfg, endpoints)
    asm = TwoModelASM.load(cfg.selector_path) if cfg.selector_path else None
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
    need_temporal_vision = (
        is_frozen_backbone(cfg.backbone) and get_frozen_backbone_spec(cfg.backbone).temporal_stride > 0
    )
    use_mem = (cfg.policy_type == "ark") or need_temporal_vision

    try:
        active_s = prior_active_s
        next_eval_s = (int(active_s // (cfg.eval_every_minutes * 60.0)) + 1) * (cfg.eval_every_minutes * 60.0)
        budget_s = cfg.minutes * 60.0
        if offline:
            # Collect demonstrations without learning between episodes, then train exactly once.
            monitor = InterventionMonitor(InterventionConfig(seed_episodes=cfg.offline_episodes))
        if not existing_curve or (not offline and active_s < budget_s and ep_counter < cfg.max_episodes):
            policy_client.resume()
        probe_xform = _make_probe_transform(cfg, sam_client=sam_client, task_planner=two_plates_planner)

        def needs_episode() -> bool:
            if offline:
                return ep_counter < cfg.offline_episodes
            return active_s < budget_s and ep_counter < cfg.max_episodes

        while needs_episode():
            task_idx = ep_counter % len(cfg.tasks)
            task_name = cfg.tasks[task_idx]
            eff_task_id = 0 if cfg.shared_task_id else task_idx
            ctrl = LiveImitationController(
                policy_client=policy_client,
                planner=planner,
                monitor=monitor,
                image_size=cfg.image_size,
                execute_steps=cfg.execute_steps,
                task_id=eff_task_id,
                commit_to_learner=True,
                run_first_look=True,
                use_episode_memory=use_mem,
                session_id="train",
                obs_frame_transform=probe_xform,
            )
            t_ep0 = time.perf_counter()
            rec = evaluate_episode(
                adapter=adapters[task_name],
                controller=ctrl,
                task_name=task_name,
                episode_id=ep_counter,
                run_dir=run_dir / ("offline_demos" if offline else "train_rollouts"),
                layout_seed=cfg.train_layout_seed,
                layout_per_episode=True,
                save_video=False,
            )
            ep_dt = time.perf_counter() - t_ep0
            active_s += ep_dt
            ep_counter += 1

            cstats = rec.controller
            row = {
                "episode_idx": ep_counter,
                "task": task_name,
                "active_wall_seconds": active_s,
                "episode_seconds": ep_dt,
                "success": bool(rec.success),
                "steps": int(rec.steps),
                "intervened_steps": int(cstats.get("intervened_steps", 0)),
                "policy_steps": int(cstats.get("policy_steps", 0)),
                "autonomy_frac": float(cstats.get("autonomy_frac", 0.0)),
                "trigger_reasons": cstats.get("trigger_reasons", []),
                "policy_version_start": cstats.get("policy_version_start"),
                "policy_version_end": cstats.get("policy_version_end"),
                "mean_kv_retained_frac": cstats.get("mean_kv_retained_frac"),
                "commit": cstats.get("commit", {}),
            }
            _append_jsonl(train_log_path, row)
            kv_str = (
                f" kv={cstats['mean_kv_retained_frac'] * 100:.0f}%"
                if cstats.get("mean_kv_retained_frac") is not None
                else ""
            )
            print(
                f"[ep {ep_counter:03d} | {active_s / 60.0:4.1f}m] {task_name}: ok={rec.success} "
                f"auton={row['autonomy_frac'] * 100:3.0f}% ver={row['policy_version_end']}{kv_str} "
                f"trig={row['trigger_reasons']}",
                flush=True,
            )

            if offline:
                if needs_episode():
                    continue
                start_training = time.perf_counter()
                result = policy_client.train_steps(cfg.offline_train_steps)
                if result["steps_run"] != cfg.offline_train_steps:
                    raise RuntimeError(f"Offline training stopped early: {result}")
                active_s += time.perf_counter() - start_training

            if active_s >= next_eval_s or not needs_episode():
                tag = f"min_{round(active_s / 60.0):03d}_ep{ep_counter:03d}"
                probe_res = _run_eval_probe(cfg, adapters, policy_client, sam_client, run_dir, tag)
                probe_res["active_wall_seconds"] = active_s
                probe_res["train_episodes"] = ep_counter
                publish_probe(run_dir, policy_client, probe_res)
                if needs_episode():
                    policy_client.resume()
                st = probe_res["learner_status"]
                ark_st = st.get("ark", {})
                ark_str = (
                    f" | lin={ark_st.get('realized_linear_frac', 0.0) * 100:.1f}% "
                    f"lam={ark_st.get('budget_lambda', 0.0):.2f} "
                    f"approx={ark_st.get('approx_loss', 0.0):.3f}"
                    if ark_st
                    else ""
                )
                print(
                    f"=== EVAL [{tag}] active={active_s / 60.0:.1f}m | "
                    f"eval_success={probe_res['eval_success'] * 100:.1f}% "
                    f"({probe_res['eval_ok']}/{probe_res['eval_total']}) | "
                    f"grad_steps={st.get('grad_steps')} | lag={st.get('median_weight_age_ms', 0.0):.1f}ms{ark_str} ===",
                    flush=True,
                )
                while next_eval_s <= active_s:
                    next_eval_s += cfg.eval_every_minutes * 60.0

        # End-of-run zero-retraining Ark causal rerouting diagnostics (Ark Tables 12-13 analog)
        if cfg.run_causal_eval and cfg.policy_type == "ark" and cfg.ark_routing_mode == "learned":
            frozen = policy_client.status()
            if not frozen["paused"]:
                raise RuntimeError("Causal comparisons require a paused learner")
            causal_modes = ["learned", "all_kv", "all_linear"]
            if cfg.probe in ("cue_flash", "blackout"):
                causal_modes.extend(["drop_keyframes", "keep_only_keyframes"])
            causal_results: dict[str, Any] = {}
            print("=== CAUSAL REROUTING DIAGNOSTICS (frozen final weights) ===", flush=True)
            for cmode in causal_modes:
                cres = _run_eval_probe(
                    cfg,
                    adapters,
                    policy_client,
                    sam_client,
                    run_dir,
                    "final",
                    causal_mode=cmode,
                    save_checkpoint=False,
                )
                after = policy_client.status()
                if not after["paused"] or any(after[k] != frozen[k] for k in ("grad_steps", "policy_version")):
                    raise RuntimeError("Policy changed during causal rerouting")
                causal_results[cmode] = {
                    "grad_steps": frozen["grad_steps"],
                    "policy_version": frozen["policy_version"],
                    "eval_seed": cfg.seed,
                    "eval_success": cres["eval_success"],
                    "eval_ok": cres["eval_ok"],
                    "eval_total": cres["eval_total"],
                    "per_task_success": cres["per_task_success"],
                    "mean_kv_retained_frac": cres["mean_kv_retained_frac"],
                }
                kv_s = (
                    f"kv={cres['mean_kv_retained_frac'] * 100:.1f}%"
                    if cres["mean_kv_retained_frac"] is not None
                    else "kv=n/a"
                )
                print(
                    f"  [{cmode:20s}] success={cres['eval_success'] * 100:5.1f}% "
                    f"({cres['eval_ok']}/{cres['eval_total']}) | {kv_s}",
                    flush=True,
                )
            (run_dir / "causal_rerouting.json").write_text(json.dumps(causal_results, indent=2), encoding="utf-8")
    finally:
        for adapter in adapters.values():
            adapter.close()
        policy_client.close()
        if sam_client is not None:
            sam_client.close()


def run_orchestrator(cfg: ArkLiveRunConfig, *, dry_run: bool = False) -> None:
    """Launch learner + SAM 3.1 (+ optional VLM) services and dispatch the SimplerEnv worker."""
    machine = MachineConfig.resolve()
    validate_live(cfg, machine)
    max_task_steps = max(get_task(t).default_steps for t in cfg.tasks)
    if max_task_steps > 120 and cfg.rescue_step == 55:
        cfg.rescue_step = int(max_task_steps * 0.6)
    if cfg.probe == "blackout" and not (0 <= cfg.blackout_start < cfg.blackout_end):
        raise ValueError("Invalid blackout window")
    if cfg.probe == "cue_flash" and (not cfg.shared_task_id or cfg.cue_steps <= 0):
        raise ValueError("Cue-flash requires a shared task ID and positive cue duration")
    if dry_run:
        print(f"DRY RUN ark_memory {cfg.name}: {cfg.policy_type} {cfg.update_mode} {cfg.probe} {cfg.tasks}")
        return
    with live_run(cfg, machine, "ark_memory") as run_dir:
        _launch(cfg, machine, run_dir)


def _launch(cfg: ArkLiveRunConfig, machine: MachineConfig, run_dir: Path) -> None:
    log_dir = run_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
    if machine.off_limits_gpus:
        env[OFF_LIMITS_ENV] = ",".join(str(i) for i in machine.off_limits_gpus)

    def _guard(cmd: list[str]) -> list[str]:
        return wrap_command(cmd, machine.simpler_python, machine.off_limits_gpus)

    need_sam = cfg.target_source == "camera" or cfg.probe == "cue_flash"
    need_vlm = cfg.task_source == "vlm"
    ports = allocate_ports(1 + int(need_sam) + int(need_vlm))
    p_iter = iter(ports)
    learner_port = next(p_iter)

    env_tmp = os.environ.get("TMPDIR")
    if env_tmp and os.path.isdir(env_tmp):
        sock_root = env_tmp
    elif os.path.isdir("/tmp"):
        sock_root = "/tmp"
    else:
        sock_root = tempfile.gettempdir()
    sock_dir = Path(tempfile.mkdtemp(prefix="vpvla_ark_", dir=sock_root))
    learner_sock = str(sock_dir / "learner.sock")
    endpoints: dict[str, Any] = {"host": "127.0.0.1", "learner_port": learner_port, "learner_socket": learner_sock}

    num_tasks = 1 if cfg.shared_task_id else len(cfg.tasks)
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
        "--policy-type",
        cfg.policy_type,
        "--backbone",
        cfg.backbone,
        "--spatial-keypoint-channels",
        str(cfg.spatial_keypoint_channels),
        "--feat-noise-std",
        str(cfg.feat_noise_std),
        "--patch-dropout",
        str(cfg.patch_dropout),
        "--feature-cache-device",
        cfg.feature_cache_device,
        "--vision-encode-batch-size",
        str(cfg.vision_encode_batch_size),
        "--buffer-capacity",
        str(cfg.buffer_capacity),
        "--image-size",
        str(cfg.image_size),
        "--chunk-horizon",
        str(cfg.chunk_horizon),
        "--execute-steps",
        str(cfg.execute_steps),
        "--num-tasks",
        str(num_tasks),
        "--seq-len",
        str(cfg.seq_len),
        "--iid-batch-size",
        str(cfg.iid_batch_size),
        "--iid-loss-weight",
        str(cfg.iid_loss_weight),
        "--ark-d-model",
        str(cfg.ark_d_model),
        "--ark-layers",
        str(cfg.ark_layers),
        "--ark-heads",
        str(cfg.ark_heads),
        "--ark-kv-groups",
        str(cfg.ark_kv_groups),
        "--ark-lora-rank",
        str(cfg.ark_lora_rank),
        "--ark-routing-mode",
        cfg.ark_routing_mode,
        "--ark-target-linear-frac",
        str(cfg.ark_target_linear_frac),
        "--ark-approx-weight",
        str(cfg.ark_approx_weight),
        "--ark-budget-lr",
        str(cfg.ark_budget_lr),
        "--ark-async-shift",
        str(cfg.ark_async_shift),
        "--ark-async-mode",
        cfg.ark_async_mode,
        "--state-noise-std",
        str(cfg.state_noise_std),
        "--mem-lag-max",
        str(cfg.mem_lag_max),
        "--mem-lag-prob",
        str(cfg.mem_lag_prob),
        "--mem-dropout",
        str(cfg.mem_dropout),
        "--batch-size",
        str(cfg.batch_size),
        "--lr",
        str(cfg.lr),
        "--weight-decay",
        str(cfg.weight_decay),
        "--steps-per-block",
        str(cfg.steps_per_block),
        "--update-mode",
        cfg.update_mode,
        "--start-paused",
        "--checkpoint-every-steps",
        "0",
        "--checkpoint-dir",
        str(run_dir / "checkpoints"),
        "--seed",
        str(cfg.seed),
        "--tf32",
    ]
    if cfg.vision_model_id is not None:
        learner_cmd.extend(["--vision-model-id", cfg.vision_model_id])
    if cfg.ark_async_layers is not None:
        learner_cmd.append("--ark-async-layers")
        learner_cmd.extend(str(i) for i in cfg.ark_async_layers)
    if cfg.use_bf16:
        learner_cmd.append("--use-bf16")
    if cfg.compile_model:
        learner_cmd.append("--compile")
    if cfg.include_prev_action:
        learner_cmd.append("--include-prev-action")
    if cfg.ark_include_state:
        learner_cmd.append("--ark-include-state")
    if cfg.no_current_vis_skip:
        learner_cmd.append("--no-current-vis-skip")
    if cfg.grad_checkpoint_vision:
        learner_cmd.append("--grad-checkpoint-vision")
    if cfg.new_data_ratio is not None:
        learner_cmd.extend(["--new-data-ratio", str(cfg.new_data_ratio)])
    latest_ckpt = run_dir / "checkpoints" / "latest.pt"
    if cfg.resume and latest_ckpt.is_file():
        learner_cmd.extend(["--resume-from", str(latest_ckpt)])

    specs: list[tuple[str, int, str, list[str]]] = [("live_learner", learner_port, learner_sock, learner_cmd)]
    if need_sam:
        sam_port = next(p_iter)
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
        vlm_port = next(p_iter)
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

        job = {
            "config": cfg.to_dict(),
            "machine": asdict(machine),
            "run_dir": str(run_dir),
            "endpoints": endpoints,
        }
        job_path = log_dir / "worker_job.json"
        job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")

        worker_cmd = _guard(
            [
                machine.simpler_python,
                "-m",
                "experiments.ark_memory.run_ark_live",
                "--worker-job",
                str(job_path),
            ]
        )
        res = subprocess.run(worker_cmd, cwd=str(REPO_ROOT), env=env)
        if res.returncode != 0:
            raise RuntimeError(f"Ark live worker exited with code {res.returncode}; see {log_dir}")
    finally:
        for _, proc, fh in reversed(procs):
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            fh.close()
        shutil.rmtree(sock_dir, ignore_errors=True)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ark-Routed Long-Horizon Memory Live Imitation runner")
    p.add_argument("--worker-job", default=None, help="Internal JSON job path executed inside SIMPLER_PYTHON")
    p.add_argument("--name", default="ark_cue_flash")
    p.add_argument("--tasks", nargs="+", default=["CarrotOnNearPlate-v0", "CarrotOnFarPlate-v0"])
    p.add_argument("--out-root", default=str(REPO_ROOT / "output" / "ark_memory"))
    p.add_argument("--policy-type", default="ark", choices=["markov", "ark"])
    p.add_argument(
        "--ark-routing-mode",
        default="learned",
        choices=["learned", "all_kv", "all_linear", "random_budget", "periodic_budget"],
    )
    p.add_argument("--ark-target-linear-frac", type=float, default=0.85)
    p.add_argument("--ark-d-model", type=int, default=256)
    p.add_argument("--ark-layers", type=int, default=3)
    p.add_argument("--ark-heads", type=int, default=8)
    p.add_argument("--ark-kv-groups", type=int, default=2)
    p.add_argument("--ark-lora-rank", type=int, default=16)
    p.add_argument("--ark-approx-weight", type=float, default=2.0)
    p.add_argument("--ark-budget-lr", type=float, default=0.05)
    p.add_argument("--ark-async-shift", type=int, default=0)
    p.add_argument("--ark-async-mode", default="exp_only", choices=["exp_only", "full_mixer"])
    p.add_argument("--ark-async-layers", type=int, nargs="*", default=None)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--iid-batch-size", type=int, default=128)
    p.add_argument("--iid-loss-weight", type=float, default=0.5)
    p.add_argument("--include-prev-action", action="store_true")
    p.add_argument("--ark-include-state", action="store_true")
    p.add_argument("--state-noise-std", type=float, default=0.02)
    p.add_argument("--mem-lag-max", type=int, default=32)
    p.add_argument("--mem-lag-prob", type=float, default=0.75)
    p.add_argument("--mem-dropout", type=float, default=0.1)
    p.add_argument("--no-current-vis-skip", action="store_true")
    p.add_argument("--grad-checkpoint-vision", action="store_true")
    p.add_argument("--probe", default="none", choices=["none", "cue_flash", "blackout"])
    p.add_argument("--cue-steps", type=int, default=5)
    p.add_argument("--blackout-start", type=int, default=12)
    p.add_argument("--blackout-end", type=int, default=24)
    p.add_argument("--shared-task-id", action="store_true")
    p.add_argument("--update-mode", default="live", choices=["live", "batch", "offline"])
    p.add_argument("--trigger-mode", default="progress_watchdog", choices=["progress_watchdog", "curriculum_random"])
    p.add_argument("--handback-mode", default="finish", choices=["finish", "after_lift"])
    p.add_argument("--backbone", default="resnet18", choices=list(ALL_BACKBONES))
    p.add_argument("--vision-model-id", default=None)
    p.add_argument("--spatial-keypoint-channels", type=int, default=96)
    p.add_argument("--feat-noise-std", type=float, default=0.02)
    p.add_argument("--patch-dropout", type=float, default=0.05)
    p.add_argument("--feature-cache-device", default="auto")
    p.add_argument("--vision-encode-batch-size", type=int, default=32)
    p.add_argument("--buffer-capacity", type=int, default=50_000)
    p.add_argument("--image-size", type=int, default=160)
    p.add_argument("--chunk-horizon", type=int, default=5)
    p.add_argument("--execute-steps", type=int, default=2)
    p.add_argument("--task-source", default="rule", choices=["rule", "vlm"])
    p.add_argument("--target-source", default="camera", choices=["camera", "sim"])
    p.add_argument("--minutes", type=float, default=8.0)
    p.add_argument("--max-episodes", type=int, default=400)
    p.add_argument("--eval-every-minutes", type=float, default=4.0)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--train-layout-seed", type=int, default=100)
    p.add_argument("--eval-layout-seed", type=int, default=16)
    p.add_argument("--seed-episodes", type=int, default=4)
    p.add_argument("--rescue-step", type=int, default=55)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--steps-per-block", type=int, default=5)
    p.add_argument("--offline-episodes", type=int, default=40)
    p.add_argument("--offline-train-steps", type=int, default=2000)
    p.add_argument("--selector", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-causal-eval", action="store_true")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--no-bf16", action="store_true")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--save-videos", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    if args.worker_job:
        job = json.loads(Path(args.worker_job).read_text(encoding="utf-8"))
        run_worker(job)
        return

    cfg = ArkLiveRunConfig(
        name=args.name,
        tasks=list(args.tasks),
        out_root=args.out_root,
        policy_type=args.policy_type,
        ark_routing_mode=args.ark_routing_mode,
        ark_target_linear_frac=args.ark_target_linear_frac,
        ark_d_model=args.ark_d_model,
        ark_layers=args.ark_layers,
        ark_heads=args.ark_heads,
        ark_kv_groups=args.ark_kv_groups,
        ark_lora_rank=args.ark_lora_rank,
        ark_approx_weight=args.ark_approx_weight,
        ark_budget_lr=args.ark_budget_lr,
        ark_async_shift=args.ark_async_shift,
        ark_async_mode=args.ark_async_mode,
        ark_async_layers=list(args.ark_async_layers) if args.ark_async_layers is not None else None,
        seq_len=args.seq_len,
        iid_batch_size=args.iid_batch_size,
        iid_loss_weight=args.iid_loss_weight,
        include_prev_action=args.include_prev_action,
        ark_include_state=args.ark_include_state,
        state_noise_std=args.state_noise_std,
        mem_lag_max=args.mem_lag_max,
        mem_lag_prob=args.mem_lag_prob,
        mem_dropout=args.mem_dropout,
        no_current_vis_skip=args.no_current_vis_skip,
        grad_checkpoint_vision=args.grad_checkpoint_vision,
        probe=args.probe,
        cue_steps=args.cue_steps,
        blackout_start=args.blackout_start,
        blackout_end=args.blackout_end,
        shared_task_id=args.shared_task_id or (args.probe == "cue_flash"),
        update_mode=args.update_mode,
        trigger_mode=args.trigger_mode,
        handback_mode=args.handback_mode,
        backbone=args.backbone,
        vision_model_id=args.vision_model_id,
        spatial_keypoint_channels=args.spatial_keypoint_channels,
        feat_noise_std=args.feat_noise_std,
        patch_dropout=args.patch_dropout,
        feature_cache_device=args.feature_cache_device,
        vision_encode_batch_size=args.vision_encode_batch_size,
        buffer_capacity=args.buffer_capacity,
        image_size=args.image_size,
        chunk_horizon=args.chunk_horizon,
        execute_steps=args.execute_steps,
        task_source=args.task_source,
        target_source=args.target_source,
        minutes=args.minutes,
        max_episodes=args.max_episodes,
        eval_every_minutes=args.eval_every_minutes,
        eval_episodes=args.eval_episodes,
        train_layout_seed=args.train_layout_seed,
        eval_layout_seed=args.eval_layout_seed,
        seed_episodes=args.seed_episodes,
        rescue_step=args.rescue_step,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        steps_per_block=args.steps_per_block,
        offline_episodes=args.offline_episodes,
        offline_train_steps=args.offline_train_steps,
        selector_path=args.selector,
        run_causal_eval=not args.no_causal_eval,
        gpu=args.gpu,
        use_bf16=not args.no_bf16,
        compile_model=not args.no_compile,
        save_videos=args.save_videos,
        resume=args.resume,
        seed=args.seed,
    )
    run_orchestrator(cfg, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
