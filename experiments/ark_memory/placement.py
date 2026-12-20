"""Measure whether a cue refresh changes actual placement after an identical recorded pickup."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from vpvla.analysis import compare_arms
from vpvla.config import MachineConfig
from vpvla.controllers.live_imitation import LiveImitationController
from vpvla.provenance import check_identity, provenance, run_lock
from vpvla.schema import RunManifest, load_episodes, matched_keys, read_manifest, write_manifest
from vpvla.services.live_learner import LiveLearnerEngine
from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env
from vpvla.sim.evaluator import evaluate_episode
from vpvla.training.demos import action_from_label, scene_object_xyz

from .memory_probes import _draw_cue_marker_chw

TASK = "CarrotOnFarPlate-v0"
COUNT = 16
ARMS = ("markov", "ark")
GOALS = ("near", "far")
TIMINGS = ("early", "refresh")


@dataclass
class Prefix:
    index: int
    initial: np.ndarray
    actions: np.ndarray
    handoff: int
    centers: dict[str, tuple[float, float]]
    path: Path


def examples(data: Path):
    """Fix the paired layouts without reading learned-policy outcomes."""
    manifest = data / "marriage/data/planner_demos_reworded/meta/sources.jsonl"
    available = {}
    for item in map(json.loads, manifest.read_text().splitlines()):
        task, seed, num = item["episode_key"].split("/")
        if task == TASK and seed == "e100" and 160 <= int(num) < 300 and item["rewording"] is None and item["success"]:
            path = Path(item["source"]).resolve()
            if not path.is_relative_to((data / "selector_dev").resolve()) or int(num) in available:
                raise ValueError("Unexpected or repeated training source")
            available[int(num)] = path
    result = []
    for index, path in sorted(available.items()):
        meta = json.loads((path / "meta.json").read_text())
        if meta["episode_key"] != f"{TASK}/e100/{index}" or meta["goals"] != [[0, 1]]:
            raise ValueError("Wrong layout metadata")
        with np.load(path / "episode.npz", allow_pickle=False) as z:
            actions, xyz, mask = z["actions"], z["object_xyz"], z["object_map"][0]
        lift = np.flatnonzero(xyz[:, 0, 2] - xyz[0, 0, 2] > 0.04)
        centers = {}
        for goal, label in (("near", 3), ("far", 2)):
            ys, xs = np.where(mask == label)
            if len(xs) >= 15:
                centers[goal] = (float(xs.mean() / (mask.shape[1] - 1)), float(ys.mean() / (mask.shape[0] - 1)))
        if len(centers) == 2 and len(lift):
            result.append(Prefix(index, xyz[0], actions, int(lift[0]), centers, path / "episode.npz"))
        if len(result) == COUNT:
            break
    if len(result) != COUNT:
        raise ValueError("Insufficient recorded pickups")
    return result


def marked_frame(frame, center, step, handoff, refresh):
    if step < 5 or (refresh and handoff <= step < handoff + 5):
        return _draw_cue_marker_chw(frame, *center)
    return frame


class Playback:
    """Full planner replay used to check the original action labels against this simulator."""

    def __init__(self, prefix):
        self.prefix = prefix

    def reset(self, episode_key, instruction):
        self.index = 0

    def step(self, obs):
        action = action_from_label(self.prefix.actions[self.index])
        self.index += 1
        action.terminate = self.index == len(self.prefix.actions)
        return action

    def finish_episode(self, success, info):
        return {"mode": "recorded_reference"}


class AfterPickup(LiveImitationController):
    def __init__(self, engine, prefix, goal, timing, read_xyz):
        self.prefix = prefix
        self.goal = goal
        self.timing = timing
        self.read_xyz = read_xyz
        self.lift = None
        self.initial_error = None
        self.start_z = None

        def transform(obs, frame, step):
            if step == 0:
                initial = read_xyz()
                self.initial_error = float(np.max(np.abs(initial - prefix.initial)))
                self.start_z = float(initial[0, 2])
            if step == prefix.handoff:
                self.lift = 1000 * (float(read_xyz()[0, 2]) - self.start_z)
            return marked_frame(frame, prefix.centers[goal], step, prefix.handoff, timing == "refresh")

        super().__init__(
            engine,
            image_size=160,
            execute_steps=2,
            task_id=0,
            commit_to_learner=False,
            run_first_look=False,
            eval_ddim_eta=0.0,
            eval_seed=0,
            use_episode_memory=engine.cfg.policy_type == "ark",
            session_id="placement",
            obs_frame_transform=transform,
        )

    def _query_live_policy(self, frame_chw, state_8d, prev_action, step_idx):
        if step_idx < self.prefix.handoff:
            if self.use_episode_memory:
                self.policy.observe_step(
                    frame_chw, state_8d, session_id=self.session_id, task_id=0, prev_action=prev_action
                )
            return self.prefix.actions[step_idx], 0.0
        return super()._query_live_policy(frame_chw, state_8d, prev_action, step_idx)

    def finish_episode(self, success, info):
        if self.lift is None:
            raise ValueError("Episode ended before handoff")
        out = super().finish_episode(success, info)
        count = self.prefix.handoff
        out.update(
            mode="assisted_placement",
            trigger_mode="recorded_pickup",
            policy_steps=info["steps"] - count,
            intervened_steps=count,
            autonomy_frac=1 - count / info["steps"],
            goal=self.goal,
            timing=self.timing,
            lift_mm=self.lift,
            initial_error_m=self.initial_error,
        )
        return out


def checkpoints(data: Path, items):
    selected = {r.index for r in items}
    files = {f"prefix_{p.index}": p.path for p in items}
    for name in ARMS:
        folder = data / "ark_memory_runs" / f"p1_cue_{name}_12m"
        training = load_episodes(folder / "train_rollouts")
        indices = {r.episode_id for r in training if r.layout_seed == 100}
        if selected & indices or not indices:
            raise ValueError("Overlapping or unknown training indices")
        last = json.loads((folder / "live_curve.jsonl").read_text().splitlines()[-1])
        if last["train_episodes"] != len(training):
            raise ValueError("Incomplete training journal")
        files[name] = folder / "checkpoints" / (last["probe_tag"] + ".pt")
    return files


def run(data: Path, out: Path):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or not torch.cuda.is_available():
        raise RuntimeError("Use scripts/gpu0.sh placement")
    ensure_headless_env()
    items = examples(data)
    files = checkpoints(data, items)
    machine = MachineConfig.resolve()
    if 0 in machine.off_limits_gpus:
        raise RuntimeError("GPU 0 is off limits")
    meta = provenance(machine, extra_packages=["experiments/ark_memory"], files=files)
    if meta["dirty"] or meta["simulator"]["dirty"]:
        raise ValueError("Expected immutable source")
    config = {"experiment": "assisted_placement", "indices": [p.index for p in items], "noise_seed": 0}
    if (out / "run.json").exists():
        old = read_manifest(out)
        if old.config != config:
            raise ValueError("Configuration changed")
        check_identity(old.provenance, meta)
    else:
        if any(out.iterdir()):
            raise FileExistsError("Refusing unversioned results")
        write_manifest(out, RunManifest("placement", config, provenance=meta))
    adapter = SimplerAdapter(TASK, machine.simplerenv_path)
    try:
        for name in ("reference", *ARMS):
            engine = None if name == "reference" else LiveLearnerEngine.frozen_checkpoint(files[name], device="cuda")
            variants = [("reference", "far")] if engine is None else [(t, g) for t in TIMINGS for g in GOALS]
            for timing, goal in variants:
                path = out / name / timing / goal
                done = {r.episode_id for r in load_episodes(path, allow_missing=True)}
                for prefix in items:
                    if prefix.index in done:
                        continue
                    controller = (
                        Playback(prefix)
                        if engine is None
                        else AfterPickup(engine, prefix, goal, timing, lambda: scene_object_xyz(adapter.env))
                    )
                    evaluate_episode(
                        adapter,
                        controller,
                        TASK,
                        prefix.index,
                        path,
                        layout_seed=100,
                        layout_per_episode=True,
                        save_video=False,
                    )
                print(name, timing, goal, len(load_episodes(path)), flush=True)
    finally:
        adapter.close()


def results(root: Path):
    run = read_manifest(root)
    selected = run.config["indices"]
    if len(selected) != COUNT or len(set(selected)) != COUNT or not all(160 <= v < 300 for v in selected):
        raise ValueError("Unexpected placement trials")

    def load(name, timing, goal):
        group = load_episodes(root / name / timing / goal)
        if {r.episode_id for r in group} != set(selected) or any(
            r.task != TASK
            or r.layout_seed != 100
            or not r.layout_per_episode
            or r.success != r.episode_stats["carrot_on_plate"]
            for r in group
        ):
            raise ValueError("Missing or invalid placement trials")
        return {(r.task, r.episode_id): r for r in group}

    reference = load("reference", "reference", "far")
    report = {"layout_count": COUNT, "reference_successes": sum(r.success for r in reference.values())}
    rows = []
    for name in ARMS:
        cells = {}
        versions = set()
        for timing in TIMINGS:
            scores = {}
            wrong = lift = 0
            for goal in GOALS:
                current = load(name, timing, goal)
                for key in matched_keys(reference, current, same_instruction=True):
                    r = current[key]
                    c = r.controller
                    versions.update([c["policy_version_start"], c["policy_version_end"]])
                    if (
                        c["goal"] != goal
                        or c["timing"] != timing
                        or c["policy_steps"] <= 0
                        or c["intervened_steps"] <= 0
                    ):
                        raise ValueError("Invalid handoff")
                    far, near = (int(r.episode_stats[k]) for k in ("carrot_on_plate", "carrot_on_other_plate"))
                    if far and near:
                        raise ValueError("Ambiguous plate predicates")
                    scores[goal, r.episode_id] = far if goal == "far" else near
                    wrong += near if goal == "far" else far
                    lift += c["lift_mm"] >= 30
                    rows.append(
                        {
                            "arm": name,
                            "timing": timing,
                            "goal": goal,
                            "index": r.episode_id,
                            "handoff": c["intervened_steps"],
                            "rise_mm": round(c["lift_mm"], 3),
                            "initial_error_m": c["initial_error_m"],
                            "on_far": far,
                            "on_near": near,
                        }
                    )
            cells[timing] = scores
            report[f"{name}_{timing}"] = {
                "correct": sum(scores.values()),
                "other": wrong,
                "neither": len(scores) - sum(scores.values()) - wrong,
                "lift_at_least_30mm": lift,
                "both_goals": sum(scores["near", k] * scores["far", k] for k in selected),
            }
        if len(versions) != 1 or None in versions:
            raise ValueError("Changing model weights")
        comp = compare_arms(cells["refresh"], cells["early"], unit_mode="index")
        report[f"{name}_change"] = {"diff_pp": 100 * comp.diff, "ci_pp": [100 * comp.ci_low, 100 * comp.ci_high]}
    report["max_initial_error_m"] = max(r["initial_error_m"] for r in rows)
    return report, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with run_lock(args.out):
        run(args.data.resolve(), args.out)
        report, _ = results(args.out)
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
