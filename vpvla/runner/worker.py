"""Runs some episodes of an evaluation in the simulator's environment. The launcher starts one or more workers."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from vpvla.codec import load
from vpvla.controllers.base import Controller
from vpvla.controllers.mimic_policy import MimicPolicyController
from vpvla.controllers.motion import MPlibPlanner, RobotSpheres
from vpvla.controllers.perception import ObjectLocalizer
from vpvla.controllers.planner import PickAndPlaceController
from vpvla.controllers.selector import SelectorController, TwoModelASM
from vpvla.controllers.task_planners import RuleTaskPlanner, VlmTaskPlanner
from vpvla.controllers.vpvla_policy import VpvlaPolicyController
from vpvla.policy_io import ActionRange
from vpvla.processes import exit_with_launcher
from vpvla.services.depth import DepthClient
from vpvla.services.mimic_video import MimicClient
from vpvla.services.policy import PolicyClient
from vpvla.services.sam31 import SAMClient
from vpvla.services.vlm import VLMClient
from vpvla.sim.adapter import SimplerAdapter
from vpvla.sim.energy import GPUEnergy, NullController
from vpvla.sim.evaluator import evaluate_episode
from vpvla.spec import Idle, Manifest, MeasureEnergy, MimicVideo, Planner, VpVla
from vpvla.training.demos import DemoRecorder


def build_controller(run: Manifest, sockets: Path) -> Controller:
    """Connect to the model servers of a run and build its controller."""

    def planner(settings: Planner) -> PickAndPlaceController:
        mplib = MPlibPlanner(settings, run.simulator)
        depth = DepthClient(sockets / "depth.sock") if settings.completion == "monocular" else None
        localizer = ObjectLocalizer(SAMClient(sockets / "sam.sock"), depth, settings)
        by_vlm = settings.plan == "vlm"
        task_planner = VlmTaskPlanner(VLMClient(sockets / "vlm.sock")) if by_vlm else RuleTaskPlanner()
        return PickAndPlaceController(mplib, RobotSpheres(mplib.planner), localizer, task_planner, settings)

    def policy(settings: VpVla | MimicVideo) -> VpvlaPolicyController | MimicPolicyController:
        if isinstance(settings, MimicVideo):
            return MimicPolicyController(MimicClient(sockets / "policy.sock"), settings)
        return VpvlaPolicyController(
            PolicyClient(sockets / "policy.sock"),
            SAMClient(sockets / "sam.sock"),
            VLMClient(sockets / "vlm.sock"),
            ActionRange.load(run.inputs["policy_stats"].path),
            settings,
        )

    chosen = run.spec.controller
    if isinstance(chosen, Planner):
        return planner(chosen)
    if isinstance(chosen, VpVla | MimicVideo):
        return policy(chosen)
    if isinstance(chosen, Idle):
        return NullController()
    asm = TwoModelASM.load(run.inputs["selector"].path)
    return SelectorController(planner(chosen.planner), policy(chosen.policy), asm, chosen)


def run_episodes(run: Manifest, sockets: Path, items: list[tuple[str, int]], out: Path) -> None:
    controller = build_controller(run, sockets)
    recorder = DemoRecorder(out / "demos") if run.spec.record_demos else None
    energy = GPUEnergy(run.gpu) if isinstance(run.spec.execution, MeasureEnergy) else None
    bank = run.inputs["depth_bank"].path if "depth_bank" in run.inputs else None
    by_task: dict[str, list[int]] = defaultdict(list)  # the simulator starts once for each task
    for task, episode_id in items:
        by_task[task].append(episode_id)
    for task, episode_ids in by_task.items():
        adapter = SimplerAdapter(task, run.simulator, run.spec.episode_steps)
        try:
            for episode_id in episode_ids:
                rec = evaluate_episode(
                    adapter, controller, run.spec, episode_id, out, bank=bank, recorder=recorder, energy=energy
                )
                seconds = f"{rec.wall_seconds:.1f}s"
                print(f"[{task} ep {episode_id}] success={rec.success} steps={rec.steps} ({seconds})", flush=True)
        finally:
            adapter.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="run.json of this attempt")
    parser.add_argument("--sockets", type=Path, required=True, help="Folder of the model servers' sockets")
    parser.add_argument("--items", type=Path, required=True, help="JSON list of [task, episode]")
    parser.add_argument("--out", type=Path, required=True, help="Run folder")
    args = parser.parse_args()
    items = [(task, episode_id) for task, episode_id in json.loads(args.items.read_text())]
    run_episodes(load(Manifest, args.run), args.sockets, items, args.out)


if __name__ == "__main__":
    exit_with_launcher()
    main()
