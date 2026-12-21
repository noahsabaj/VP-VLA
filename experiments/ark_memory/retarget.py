"""Simulator-only positive control for matched pickup states with two achievable destinations."""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from vpvla.config import MachineConfig
from vpvla.provenance import check_identity, provenance, run_lock
from vpvla.schema import RunManifest, load_episodes, read_manifest, write_manifest
from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env
from vpvla.sim.evaluator import evaluate_episode
from vpvla.training.demos import action_from_label, scene_object_xyz

from .placement import TASK, Prefix, examples, read_prefix

GOALS = ("far", "near")


def commands(prefix: Prefix, goal: str):
    if goal not in GOALS:
        raise ValueError("Unknown plate")
    actions = [action_from_label(v) for v in prefix.actions]
    start = prefix.handoff
    if not 0 < start < len(actions) or actions[start].gripper > 0:
        raise ValueError("Expected a recorded closed pickup")
    if goal == "near":
        end = next((i for i in range(start, len(actions)) if actions[i].gripper > 0), None)
        if end is None:
            raise ValueError("No recorded release")
        carry = actions[start:end]
        net = sum((a.world_vector[:2] for a in carry), start=np.zeros(2))
        # Convert world (near minus far) to robot base coordinates.
        desired = net + prefix.initial[1, :2] - prefix.initial[2, :2]
        if min(np.linalg.norm(net), np.linalg.norm(desired)) < 0.01:
            raise ValueError("Degenerate horizontal carry")
        scale = complex(*desired) / complex(*net)
        matrix = np.array([[scale.real, -scale.imag], [scale.imag, scale.real]])
        changed = []
        for action in carry:
            v = action.world_vector.copy()
            v[:2] = matrix @ v[:2]
            n = max(1, math.ceil(np.linalg.norm(v) / 0.020))
            changed.extend(replace(action, world_vector=v / n, rot_axangle=action.rot_axangle / n) for _ in range(n))
        actions = actions[:start] + changed + actions[end:]
    if len(actions) > 120:
        raise ValueError("Path exceeds the simulator budget")
    actions[-1].terminate = True
    return actions


class Replay:
    def __init__(self, prefix: Prefix, goal: str, positions):
        self.prefix = prefix
        self.goal = goal
        self.positions = positions
        self.actions = commands(prefix, goal)

    def reset(self, episode_key, instruction):
        self.i = 0
        self.rise = None
        self.initial = self.positions().copy()
        self.error = float(np.max(np.abs(self.initial - self.prefix.initial)))

    def step(self, obs):
        if self.i == self.prefix.handoff:
            self.rise = 1000 * float(self.positions()[0, 2] - self.initial[0, 2])
        action = self.actions[self.i]
        self.i += 1
        return action

    def finish_episode(self, success, info):
        if self.rise is None:
            raise ValueError("Trial ended before pickup")
        return dict(
            mode="retarget_control",
            goal=self.goal,
            initial_error_m=self.error,
            rise_mm=self.rise,
            handoff=self.prefix.handoff,
            planned_steps=len(self.actions),
        )


def history_examples(data: Path, *, test: bool):
    begin, end, n = (600, 700, 32) if test else (410, 600, 96)
    root = data / "selector_dev/demos_vp_harder_iid100" / TASK / "demos" / TASK / "e100"
    items = []
    for i in range(begin, end):
        path = root / str(i)
        if not json.loads((path / "meta.json").read_text())["success"]:
            continue
        p = read_prefix(path, i)
        if p is None or p.handoff < 5:
            continue
        try:
            commands(p, "near")
        except ValueError:
            continue
        items.append(p)
        if len(items) == n:
            return items
    raise ValueError(f"Expected {n} successful matched prefixes, found {len(items)}")


def run(data: Path, out: Path, *, history=False):
    machine = MachineConfig.resolve()
    if 0 in machine.off_limits_gpus or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise ValueError("Use the guarded simulator launcher")
    ensure_headless_env()
    cohort = history_examples(data, test=True) if history else examples(data)
    config = {
        "experiment": "history_control" if history else "retarget_control",
        "indices": [p.index for p in cohort],
        "goals": list(GOALS),
    }
    meta = provenance(
        machine, extra_packages=["experiments/ark_memory"], files={f"prefix_{p.index}": p.path for p in cohort}
    )
    if meta["dirty"] or meta["simulator"]["dirty"]:
        raise ValueError("Use a clean worktree")
    if (out / "run.json").exists():
        manifest = read_manifest(out)
        if manifest.config != config or manifest.run_name != "retarget":
            raise ValueError("Changed control")
        check_identity(manifest.provenance, meta)
    elif any(out.iterdir()):
        raise ValueError("Existing unversioned results")
    else:
        write_manifest(out, RunManifest("retarget", config, provenance=meta))
    adapter = SimplerAdapter(TASK, machine.simplerenv_path)
    try:
        for goal in GOALS:
            done = {r.episode_id for r in load_episodes(out / goal, allow_missing=True)}
            for prefix in cohort:
                if prefix.index in done:
                    continue
                ctrl = Replay(prefix, goal, lambda: scene_object_xyz(adapter.env))
                r = evaluate_episode(
                    adapter,
                    ctrl,
                    TASK,
                    prefix.index,
                    out / goal,
                    layout_seed=100,
                    layout_per_episode=True,
                    save_video=False,
                )
                print(
                    goal,
                    prefix.index,
                    r.episode_stats["carrot_on_plate"],
                    r.episode_stats["carrot_on_other_plate"],
                    flush=True,
                )
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--history", action="store_true", help="Use the 32 reserved single-history layouts")
    args = parser.parse_args()
    with run_lock(args.out):
        run(args.data, args.out, history=args.history)


if __name__ == "__main__":
    main()
