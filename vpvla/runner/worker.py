"""Sim worker entry point launched inside `SIMPLER_PYTHON` by `EvalOrchestrator`.

Reads a single JSON job specification (EvalConfig + ServerEndpoints + assigned (task, episode_id)
work items), builds the typed Controller, and evaluates each episode through `SimplerAdapter`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from vpvla.config import EvalConfig, MachineConfig
from vpvla.controllers import (
    Controller,
    MimicPolicyController,
    MotionExecutor,
    MPlibPlanner,
    ObjectLocalizer,
    PickAndPlaceController,
    RuleTaskPlanner,
    SelectorController,
    TakeoverController,
    TwoModelASM,
    VlmTaskPlanner,
    VpMarksTaskPlanner,
    VpvlaPolicyController,
)
from vpvla.scenes import DepthNoise, MissingDepth, RGBNoise
from vpvla.services.depth import DepthClient
from vpvla.services.sam31 import SAMClient
from vpvla.services.vlm import VLMClient
from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env
from vpvla.sim.energy import NullController, energy_from_env
from vpvla.sim.evaluator import evaluate_episode

from .servers import ServerEndpoints


def build_controller(
    cfg: EvalConfig,
    endpoints: ServerEndpoints,
    run_dir: Path,
    machine: MachineConfig | None = None,
) -> Controller:
    """Instantiate the configured Controller wired to `endpoints`."""
    host = endpoints.host

    def make_policy() -> Controller:
        if cfg.policy.kind == "mimic":
            assert endpoints.policy_port is not None
            sam = (
                SAMClient(
                    host,
                    endpoints.vp_sam_port,
                    unix_socket=endpoints.vp_sam_socket,
                    use_shm=cfg.use_shm,
                )
                if cfg.policy.mimic_visual_prompts and endpoints.vp_sam_port is not None
                else None
            )
            vlm = (
                VLMClient(
                    host,
                    endpoints.vp_vlm_port,
                    unix_socket=endpoints.vp_vlm_socket,
                    use_shm=cfg.use_shm,
                )
                if cfg.policy.mimic_visual_prompts and endpoints.vp_vlm_port is not None
                else None
            )
            return MimicPolicyController(
                host=host,
                port=endpoints.policy_port,
                unix_socket=endpoints.policy_socket,
                use_shm=cfg.use_shm,
                sam_client=sam,
                vlm_client=vlm,
                sam_refresh_every=cfg.policy.sam_refresh_every,
                sam_batch_prompts=cfg.policy.fast,
            )
        assert endpoints.policy_port is not None
        ckpt = cfg.policy.ckpt_path or (machine.default_ckpt if machine else "")
        return VpvlaPolicyController(
            policy_ckpt_path=ckpt,
            host=host,
            port=endpoints.policy_port,
            sam_port=endpoints.vp_sam_port,
            vlm_port=endpoints.vp_vlm_port,
            unix_socket=endpoints.policy_socket,
            sam_unix_socket=endpoints.vp_sam_socket,
            vlm_unix_socket=endpoints.vp_vlm_socket,
            use_shm=cfg.use_shm,
            action_stride=cfg.policy.action_stride,
            action_aggregation=cfg.policy.action_aggregation,
            sam_refresh_every=cfg.policy.sam_refresh_every,
            sam_batch_prompts=cfg.policy.fast,
            action_instruction=cfg.policy.action_instruction,
        )

    def make_planner() -> PickAndPlaceController:
        planner = MPlibPlanner(
            planning_time=cfg.planner.planning_time,
            cloud_voxel=cfg.planner.cloud_voxel,
            use_screw_precheck=cfg.planner.use_screw_precheck,
        )
        motion = MotionExecutor(planner=planner, planner_seed=cfg.planner.planner_seed)
        sam = (
            SAMClient(
                host,
                endpoints.planner_sam_port,
                unix_socket=endpoints.planner_sam_socket,
                use_shm=cfg.use_shm,
            )
            if cfg.planner.target_source == "camera" and endpoints.planner_sam_port is not None
            else None
        )
        depth_client = (
            DepthClient(
                host,
                endpoints.depth_port,
                unix_socket=endpoints.depth_socket,
                use_shm=cfg.use_shm,
            )
            if cfg.planner.depth_completion == "monocular" and endpoints.depth_port is not None
            else None
        )
        localizer = ObjectLocalizer(
            sam_client=sam,
            target_source=cfg.planner.target_source,
            min_score=cfg.planner.vlm_plan_min_score,
            depth_client=depth_client,
            target_plane=cfg.planner.depth_completion == "target_plane",
            measure_shift=cfg.noise.missing_depth == "target_mixed_80",
            depth_completion_threshold=cfg.planner.depth_completion_threshold,
        )
        if cfg.planner.task_source == "rule":
            task_planner: Any = RuleTaskPlanner()
        elif cfg.planner.task_source == "vlm":
            assert endpoints.planner_vlm_port is not None
            task_planner = VlmTaskPlanner(
                VLMClient(
                    host,
                    endpoints.planner_vlm_port,
                    unix_socket=endpoints.planner_vlm_socket,
                    use_shm=cfg.use_shm,
                )
            )
        else:
            assert endpoints.planner_vlm_port is not None
            task_planner = VpMarksTaskPlanner(
                VLMClient(
                    host,
                    endpoints.planner_vlm_port,
                    unix_socket=endpoints.planner_vlm_socket,
                    use_shm=cfg.use_shm,
                )
            )

        return PickAndPlaceController(
            motion=motion,
            localizer=localizer,
            task_planner=task_planner,
            depth_noise=DepthNoise(cfg.noise.depth, cfg.noise.seed),
            missing_depth=MissingDepth(cfg.noise.missing_depth, cfg.noise.seed),
            second_view=cfg.planner.depth_completion if cfg.planner.depth_completion.startswith("second_") else "none",
            pregrasp_height=cfg.planner.pregrasp_height,
            place_height=cfg.planner.place_height,
            retry_perturb_m=cfg.planner.retry_perturb_m,
            retry_lower_z_m=cfg.planner.retry_lower_z_m,
        )

    if cfg.controller == "vla":
        return make_policy()
    if cfg.controller == "planner":
        return make_planner()
    if cfg.controller == "null":
        return NullController()
    if cfg.controller == "selector":
        assert cfg.selector_path is not None
        return SelectorController(
            make_planner(),
            make_policy(),
            TwoModelASM.load(cfg.selector_path),
            handoff_first_look=cfg.policy.handoff_first_look,
            energy_lambda=cfg.energy_lambda,
            escalate_on_failure=cfg.escalate_on_failure,
            escalate_margin=cfg.escalate_margin,
            per_subtask_routing=cfg.per_subtask_routing,
            subtask_prompt=cfg.subtask_prompt,
            subtask_vla_max_steps=cfg.subtask_vla_max_steps,
            vla_confidence_probe=cfg.vla_confidence_probe,
        )
    if cfg.controller == "takeover":
        assert cfg.takeover_steps is not None
        return TakeoverController(make_policy(), make_planner(), cfg.takeover_steps, seed=cfg.planner.planner_seed)
    raise ValueError(f"Unsupported controller {cfg.controller!r}")


def run_worker_job(job: dict[str, Any]) -> list[bool]:
    """Run all (task, episode_id) work items in one worker job payload."""
    ensure_headless_env()
    cfg = EvalConfig.from_dict(job["config"])
    endpoints = ServerEndpoints.from_dict(job["endpoints"])
    machine = MachineConfig(**job["machine"])
    run_dir = Path(job["run_dir"])
    items: list[list[Any]] = job["items"]

    controller = build_controller(cfg, endpoints, run_dir, machine)
    rgb_noise = RGBNoise(cfg.noise.resolved_rgb, cfg.noise.seed)
    demo_recorder = None
    if cfg.record_demos:
        from vpvla.training.demos import DemoRecorder

        demo_recorder = DemoRecorder(run_dir / "demos")

    # Group by task so each ManiSkill2 env is constructed once per task
    by_task: dict[str, list[int]] = defaultdict(list)
    for task_name, ep_id in items:
        by_task[str(task_name)].append(int(ep_id))

    gpu_energy = energy_from_env() if cfg.measure_energy else None
    outcomes: list[bool] = []
    for task_name, ep_ids in by_task.items():
        adapter = SimplerAdapter(task_name, machine.simplerenv_path, max_episode_steps=cfg.episode_steps)
        try:
            for ep_id in ep_ids:
                rec = evaluate_episode(
                    adapter=adapter,
                    controller=controller,
                    task_name=task_name,
                    episode_id=ep_id,
                    run_dir=run_dir,
                    layout_seed=cfg.layouts.seed,
                    layout_per_episode=cfg.layouts.per_episode,
                    instruction_set=cfg.instruction_set,
                    rgb_noise=rgb_noise,
                    save_video=cfg.save_videos,
                    demo_recorder=demo_recorder,
                    gpu_energy=gpu_energy,
                )
                outcomes.append(rec.success)
                print(
                    f"[{task_name} ep {ep_id}] success={rec.success} steps={rec.steps} ({rec.wall_seconds:.1f}s)",
                    flush=True,
                )
        finally:
            adapter.close()
    return outcomes


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="vpvla simulation worker")
    parser.add_argument("--job", type=Path, required=True, help="Path to worker job JSON file")
    args = parser.parse_args(argv)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    run_worker_job(job)


if __name__ == "__main__":
    main()
