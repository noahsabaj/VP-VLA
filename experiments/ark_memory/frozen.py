"""Repeat archived blackout and two-step probes under one fixed policy per checkpoint."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from experiments.ark_memory.run_ark_live import ArkLiveRunConfig, run_eval_probe
from experiments.learning_audit import probe
from vpvla.config import MachineConfig
from vpvla.files import atomic_write
from vpvla.provenance import open_run, provenance, require_clean, run_lock
from vpvla.schema import matched_keys
from vpvla.services.live_learner import LiveLearnerEngine
from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env

from .common import BLACKOUT, FRESH_SEED, TWO_STEP, final_checkpoint, require_gpu0


def settings(source: Path):
    config = ArkLiveRunConfig.from_dict(json.loads((source / "config.json").read_text()))
    if (
        source.name != config.name
        or config.name not in BLACKOUT + TWO_STEP
        or config.seed != 0
        or config.eval_layout_seed != 16
        or config.train_layout_seed != 100
        or config.execute_steps != 2
    ):
        raise ValueError(f"{source}: not an original comparison arm")
    if config.name in BLACKOUT:
        if (config.probe, config.blackout_start, config.blackout_end, config.eval_episodes) != ("blackout", 6, 26, 16):
            raise ValueError("Unexpected blackout schedule")
    elif config.probe != "none" or config.eval_episodes != 8:
        raise ValueError("Unexpected two-step evaluation")
    _, checkpoint = final_checkpoint(source)
    return config, checkpoint


def variants(cfg: ArkLiveRunConfig, seed: int):
    modes = ["learned"]  # Inherits the checkpoint's trained routing mode, also for non-learned baselines.
    if seed == FRESH_SEED and cfg.policy_type == "ark" and cfg.ark_routing_mode == "learned":
        modes.extend(["all_linear", "all_kv"])
        if cfg.probe == "blackout":
            modes.extend(["drop_keyframes", "keep_only_keyframes"])
    return modes


def verify_freeze(root, settings, summary, tag, mode, version, steps):
    st = summary["learner_status"]
    if (
        summary["probe_tag"] != tag
        or summary["causal_mode"] != mode
        or not st["paused"]
        or (st["policy_version"], st["grad_steps"]) != (version, steps)
    ):
        raise ValueError("Evaluation summary changed checkpoint or condition")
    records, stable = probe(root / "eval_probes" / f"{tag}_{mode}", settings.to_dict(), summary, version)
    if not stable:
        raise ValueError("Policy changed during evaluation")
    return records


def run(source: Path, root: Path):
    cfg, checkpoint = settings(source)
    machine = MachineConfig.resolve()
    require_gpu0(machine)
    ensure_headless_env()
    if not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable")
    meta = provenance(
        machine,
        extra_packages=["experiments/ark_memory"],
        files={"policy": checkpoint, "config": source / "config.json"},
    )
    require_clean(meta)
    engine = LiveLearnerEngine.frozen_checkpoint(checkpoint, device="cuda")
    state = engine.status()
    version, steps = state["policy_version"], state["grad_steps"]
    if engine.cfg.policy_type != cfg.policy_type or (
        cfg.policy_type == "ark" and cfg.ark_routing_mode != engine.cfg.ark.routing_mode
    ):
        raise ValueError("Checkpoint/configuration mismatch")
    public = {
        "experiment": "frozen_recheck",
        "policy_version": version,
        "grad_steps": steps,
        "seeds": [cfg.eval_layout_seed, FRESH_SEED],
        "seed": cfg.seed,
        "tasks": cfg.tasks,
        "episodes_per_task": cfg.eval_episodes,
    }
    open_run(root, source.name, public, meta)
    results = root / "results_summary.json"
    summaries = json.loads(results.read_text()) if results.exists() else {}
    adapters = {task: SimplerAdapter(task, machine.simplerenv_path) for task in cfg.tasks}
    try:
        for seed in public["seeds"]:
            reference = None
            tag = f"iid{seed}"
            current = replace(cfg, eval_layout_seed=seed, save_videos=False)
            for mode in variants(cfg, seed):
                label = f"{tag}_{mode}"
                if label not in summaries:
                    summary = run_eval_probe(
                        current, adapters, engine, None, root, tag, causal_mode=mode, save_checkpoint=False
                    )
                else:
                    summary = summaries[label]
                records = verify_freeze(root, current, summary, tag, mode, version, steps)
                if reference is not None:
                    matched_keys(reference, records, same_instruction=True)
                reference = records
                last = engine.status()
                if not last["paused"] or (last["policy_version"], last["grad_steps"]) != (version, steps):
                    raise ValueError("Learner changed during recheck")
                summaries[label] = summary
                atomic_write(results, json.dumps(summaries, sort_keys=True, indent=2, allow_nan=False) + "\n")
                print(source.name, label, summary["eval_ok"], "/", summary["eval_total"], flush=True)
    finally:
        for adapter in adapters.values():
            adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=BLACKOUT + TWO_STEP)
    parser.add_argument("--from-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    target = args.out / args.arm
    with run_lock(target):
        run(args.from_root / args.arm, target)


if __name__ == "__main__":
    main()
