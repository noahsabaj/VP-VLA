"""Sim worker entry point launched inside `SIMPLER_PYTHON` by `run_eval`.

Reads a single JSON job specification (EvalConfig + folder of the servers' sockets + assigned (task, episode_id)
work items), builds the typed Controller, and evaluates each episode through `SimplerAdapter`.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from vpvla.config import EvalConfig, MachineConfig
from vpvla.controllers.base import Controller
from vpvla.controllers.mimic_policy import MimicPolicyController
from vpvla.controllers.motion import MPlibPlanner, RobotSpheres
from vpvla.controllers.perception import ObjectLocalizer
from vpvla.controllers.planner import PickAndPlaceController
from vpvla.controllers.selector import SelectorController, TwoModelASM
from vpvla.controllers.task_planners import RuleTaskPlanner, VlmTaskPlanner
from vpvla.controllers.vpvla_policy import VpvlaPolicyController
from vpvla.policy_io import STATISTICS_FILE, ActionRange, run_file
from vpvla.processes import exit_with_launcher
from vpvla.scenes import measured_depth
from vpvla.services.depth import DepthClient
from vpvla.services.mimic_video import MimicClient
from vpvla.services.policy import PolicyClient
from vpvla.services.sam31 import SAMClient
from vpvla.services.vlm import VLMClient
from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env
from vpvla.sim.energy import GPUEnergy, NullController
from vpvla.sim.evaluator import evaluate_episode
from vpvla.training.demos import DemoRecorder


def build_controller(cfg: EvalConfig, sockets: Path, machine: MachineConfig) -> Controller:
    """Connect to the model servers in the folder `sockets` and build the configured Controller."""

    def policy() -> VpvlaPolicyController | MimicPolicyController:
        if cfg.policy.kind == "mimic":
            return MimicPolicyController(MimicClient(sockets / "policy.sock"), cfg.policy)
        return VpvlaPolicyController(
            PolicyClient(sockets / "policy.sock"),
            SAMClient(sockets / "sam.sock"),
            VLMClient(sockets / "vlm.sock"),
            ActionRange.load(run_file(cfg.checkpoint(machine), STATISTICS_FILE)),
            cfg.policy,
        )

    def planner() -> PickAndPlaceController:
        mplib = MPlibPlanner(cfg.planner)
        depth = DepthClient(sockets / "depth.sock") if cfg.needs_depth_server() else None
        localizer = ObjectLocalizer(SAMClient(sockets / "sam.sock"), depth, cfg)
        by_vlm = cfg.planner.task_source == "vlm"
        task_planner = VlmTaskPlanner(VLMClient(sockets / "vlm.sock")) if by_vlm else RuleTaskPlanner()
        return PickAndPlaceController(mplib, RobotSpheres(mplib.planner), localizer, task_planner, cfg.planner)

    if cfg.controller == "vla":
        return policy()
    if cfg.controller == "planner":
        return planner()
    if cfg.controller == "null":
        return NullController()
    if cfg.controller == "selector":
        return SelectorController(planner(), policy(), TwoModelASM.load(cfg.selector_path), cfg)
    raise ValueError(f"Unsupported controller {cfg.controller!r}")


def run_worker_job(job: dict[str, Any]) -> list[bool]:
    """Run all (task, episode_id) work items in one worker job payload."""
    ensure_headless_env()
    cfg = EvalConfig.from_dict(job["config"])
    machine = MachineConfig(**job["machine"])
    run_dir = Path(job["run_dir"])

    controller = build_controller(cfg, Path(job["sockets"]), machine)
    recorder = DemoRecorder(run_dir / "demos") if cfg.record_demos else None
    energy = GPUEnergy(cfg.gpu) if cfg.measure_energy else None
    bank = measured_depth.bank_path() if cfg.noise.missing_depth in measured_depth.MODES else None

    # Group by task so each ManiSkill2 env is constructed once per task
    by_task: dict[str, list[int]] = defaultdict(list)
    for task, episode_id in job["items"]:
        by_task[task].append(episode_id)

    outcomes: list[bool] = []
    for task, episode_ids in by_task.items():
        adapter = SimplerAdapter(task, Path(machine.simplerenv_path), cfg.episode_steps)
        try:
            for episode_id in episode_ids:
                rec = evaluate_episode(
                    adapter, controller, cfg, episode_id, run_dir, bank=bank, recorder=recorder, energy=energy
                )
                outcomes.append(rec.success)
                print(
                    f"[{task} ep {episode_id}] success={rec.success} steps={rec.steps} ({rec.wall_seconds:.1f}s)",
                    flush=True,
                )
        finally:
            adapter.close()
    return outcomes


def main() -> None:
    parser = argparse.ArgumentParser(description="vpvla simulation worker")
    parser.add_argument("--job", type=Path, required=True, help="Path to worker job JSON file")
    args = parser.parse_args()
    job = json.loads(args.job.read_text(encoding="utf-8"))
    run_worker_job(job)


if __name__ == "__main__":
    exit_with_launcher()
    main()
