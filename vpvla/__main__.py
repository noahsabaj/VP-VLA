"""Unified CLI entry point (`python -m vpvla <command>` or `vpvla <command>`)."""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import fields
from pathlib import Path
from typing import Any

from vpvla.analysis import Run, compare_runs, import_legacy_run, offline_asm_eval
from vpvla.config import REPO_ROOT, EvalConfig, LayoutConfig, MachineConfig
from vpvla.controllers.selector import TrainingPair, TwoModelASM, train_two_model_from_runs
from vpvla.runner import run_eval
from vpvla.scenes import MissingDepth
from vpvla.training import (
    FinetuneConfig,
    discover_demos,
    export_lerobot_from_roots,
    export_mimic_from_roots,
    launch_finetune,
    summarize_demos,
)

_SERVICE_MODULES = {"sam31": "sam31", "vlm": "vlm", "mimic": "mimic_video", "policy": "policy", "depth": "depth"}


def _add_args(parser: argparse.ArgumentParser, specs: list[tuple[Any, ...]]) -> None:
    for item in specs:
        flags, kw = item[0], item[1]
        parser.add_argument(*(flags if isinstance(flags, tuple) else (flags,)), **kw)


def _repo_path(path: str | None) -> str | None:
    """Read a command-line path from the current folder. A file in this checkout stays relative to its root."""
    if not path:
        return path
    full = Path(path).absolute()
    return str(full.relative_to(REPO_ROOT) if full.is_relative_to(REPO_ROOT) else full)


def _eval_config(args: argparse.Namespace) -> EvalConfig:
    """Apply only explicitly supplied CLI options to the file or dataclass defaults."""
    if args.config:
        cfg = EvalConfig.load(args.config)
    elif args.name:
        cfg = EvalConfig(name=args.name)
    else:
        raise SystemExit("Pass either --config FILE or --name RUN_NAME")
    for obj, options in (
        (
            cfg,
            "name controller suite tasks instruction_set gpu workers mps episode_steps",
        ),
        (cfg, "record_demos measure_energy resume spread_tasks"),
        (cfg.planner, "task_source target_source planner_seed vlm_plan_min_score"),
        (cfg.policy, "action_instruction vlm_seed_offset action_stride sam_refresh_every action_aggregation"),
        (cfg.noise, "missing_depth"),
    ):
        for field in options.split():
            if (value := getattr(args, field)) is not None:
                setattr(obj, field, value)
    # Tasks and a suite are alternatives, so a new one replaces the other from the file.
    if args.suite is not None and args.tasks is None:
        cfg.tasks = None
    elif args.tasks is not None and args.suite is None:
        cfg.suite = EvalConfig.suite
    if args.layouts is not None:
        episodes = args.episodes if args.episodes is not None else cfg.layouts.episodes
        cfg.layouts = LayoutConfig.parse(args.layouts, episodes=episodes)
    elif args.episodes is not None:
        cfg.layouts.episodes = args.episodes
    for key in ("episode_range", "takeover_steps"):
        if (value := getattr(args, key)) is not None:
            setattr(cfg, key, tuple(value))
    for obj, field, value in (
        (cfg.noise, "depth", args.depth_noise),
        (cfg.noise, "rgb", args.rgb_noise),
        (cfg.noise, "seed", args.noise_seed),
        (cfg.policy, "kind", args.policy),
        (cfg.policy, "ckpt_path", _repo_path(args.ckpt)),
        (cfg, "selector_path", _repo_path(args.selector)),
    ):
        if value is not None:
            setattr(obj, field, value)
    if args.no_videos:
        cfg.save_videos = False
    if args.no_fast:
        # One flag for two settings. A part that this run does not use keeps its default, because validate() rejects
        # ignored settings. A run without model servers fails there.
        cfg.policy.fast = False
        cfg.planner.fast = not cfg.reads("planner.fast")
        if not cfg.reads("policy.fast") and not cfg.planner.fast:
            cfg.policy.fast = True
    return cfg


def _cmd_eval(args: argparse.Namespace) -> None:
    cfg = _eval_config(args)
    cfg.validate()
    cfg.reject_ignored_settings()
    run_eval(cfg, MachineConfig.resolve(args.machine_config), dry_run=args.dry_run)


def _cmd_energy_idle(args: argparse.Namespace) -> None:
    from vpvla.sim.energy import GPUEnergy, measure_idle_power

    text = json.dumps(measure_idle_power(GPUEnergy(args.gpu), seconds=args.seconds, settle=args.settle), indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text, end="")


def _cmd_serve(args: argparse.Namespace) -> None:
    importlib.import_module(f"vpvla.services.{_SERVICE_MODULES[args.service]}").main(args.service_args)


def _cmd_summarize(args: argparse.Namespace) -> None:
    for path in args.runs:
        print("\n".join(Run.load(path).summary_lines()) + "\n")


def _cmd_compare(args: argparse.Namespace) -> None:
    cmp = compare_runs(
        Run.load(args.new_run),
        Run.load(args.base_run),
        unit_mode=args.unit,
        allow_partial=args.allow_partial,
        exploratory=args.exploratory,
    )
    print(cmp.format_line(significant=cmp.p_value < args.alpha))


def _cmd_import_legacy(args: argparse.Namespace) -> None:
    count = import_legacy_run(args.legacy_dir, args.out_dir, run_name=args.name)
    print(f"Imported {count} episodes into {args.out_dir}")


def _cmd_selector(args: argparse.Namespace) -> None:
    if args.selector_cmd == "train":
        pairs = []
        for spec in args.pair:
            parts = spec.split(":")
            if len(parts) < 2:
                raise SystemExit(f"--pair must be PLANNER_DIR:POLICY_DIR[:POLICY_DIR...], got {spec!r}")
            pairs.append(TrainingPair(parts[0], tuple(parts[1:])))
        candidates = [c.split(",") for c in args.candidates] if args.candidates else None
        asm = train_two_model_from_runs(
            pairs, planner_candidates=candidates, task_columns=[] if args.no_task_columns else None
        )
        print("\n".join(asm.describe()))
        asm.save(args.out)
        print(f"Saved TwoModelASM to {args.out}")
    elif args.selector_cmd == "eval":
        res = offline_asm_eval(Run.load(args.planner_run), Run.load(args.policy_run), TwoModelASM.load(args.model))
        print(
            f"Offline ASM ({res['n_episodes']} eps): planner={100 * res['planner_rate']:.1f}%, "
            f"policy={100 * res['policy_rate']:.1f}%, ASM={100 * res['asm_rate']:.1f}% "
            f"(planner share {100 * res['planner_share']:.1f}%), oracle={100 * res['oracle_rate']:.1f}%"
        )


def _cmd_demos(args: argparse.Namespace) -> None:
    if args.demos_cmd == "inspect":
        print("\n".join(summarize_demos(discover_demos(args.roots))))
    elif args.demos_cmd == "export-lerobot":
        summary = export_lerobot_from_roots(
            args.roots,
            args.out,
            stats=args.stats,
            visual_prompts_dir=args.visual_prompts,
            reword=args.reword,
            include_failures=args.all,
            per_task_limit=args.per_task_limit,
        )
        print(json.dumps(summary, indent=2))
    elif args.demos_cmd == "export-mimic":
        summary = export_mimic_from_roots(
            args.roots,
            args.out,
            args.embeddings,
            checkpoints=args.checkpoints,
            t5_device=args.t5_device,
            limit=args.limit,
            visual_prompts=args.visual_prompts,
        )
        summary.pop("files", None)
        print(json.dumps(summary, indent=2))


def _cmd_finetune(args: argparse.Namespace) -> None:
    kw = {
        f.name: (getattr(args, f.name) or "") if f.name in ("ckpt", "config_yaml", "run_root") else getattr(args, f.name)
        for f in fields(FinetuneConfig)
    }
    launch_finetune(FinetuneConfig(**kw), MachineConfig.resolve(args.machine_config), dry_run=args.dry_run)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vpvla", description="VP-VLA unified evaluation, analysis, and training CLI")
    sub = p.add_subparsers(dest="command", required=True)

    pe = sub.add_parser("eval", help="Run an evaluation from YAML/TOML/JSON config or CLI flags")
    _add_args(
        pe,
        [
            ("--config", {"type": Path, "default": None}),
            ("--machine-config", {"type": Path, "default": None}),
            ("--name", {"type": str, "default": None}),
            ("--controller", {"default": None, "choices": ["vla", "planner", "selector", "takeover", "null"]}),
            ("--suite", {"default": None, "choices": ["simpler", "harder", "novel", "choice"]}),
            ("--tasks", {"nargs": "+", "default": None}),
            ("--layouts", {"default": None}),
            ("--episodes", {"type": int, "default": None}),
            ("--episode-range", {"type": int, "nargs": 2, "default": None, "metavar": ("START", "END")}),
            ("--action-stride", {"type": int, "default": None}),
            ("--sam-refresh-every", {"type": int, "default": None}),
            ("--action-aggregation", {"choices": ["legacy", "direct", "aligned", "gripper"], "default": None}),
            ("--instruction-set", {"default": None}),
            ("--depth-noise", {"default": None}),
            ("--rgb-noise", {"default": None}),
            ("--missing-depth", {"default": None, "choices": MissingDepth.MODES}),
            ("--noise-seed", {"type": int, "default": None}),
            ("--task-source", {"default": None, "choices": ["rule", "vlm", "vp"]}),
            ("--target-source", {"default": None, "choices": ["camera", "sim"]}),
            ("--planner-seed", {"type": int, "default": None}),
            ("--vlm-plan-min-score", {"type": float, "default": None}),
            ("--policy", {"default": None, "choices": ["vpvla", "mimic"]}),
            ("--ckpt", {"default": None}),
            ("--action-instruction", {"default": None, "choices": ["task", "subtask"]}),
            ("--no-fast", {"action": "store_true", "default": None}),
            ("--vlm-seed-offset", {"type": int, "default": None}),
            ("--selector", {"default": None}),
            ("--takeover-steps", {"type": int, "nargs": 2, "default": None, "metavar": ("LO", "HI")}),
            ("--gpu", {"type": int, "default": None}),
            ("--workers", {"type": int, "default": None}),
            (
                "--spread-tasks",
                {"action": "store_true", "default": None, "help": "Share long tasks across evaluation workers"},
            ),
            ("--mps", {"action": argparse.BooleanOptionalAction, "default": None}),
            ("--episode-steps", {"type": int, "default": None}),
            ("--no-videos", {"action": "store_true", "default": None}),
            ("--record-demos", {"action": "store_true", "default": None}),
            ("--measure-energy", {"action": "store_true", "default": None}),
            ("--resume", {"action": "store_true", "default": None}),
            ("--dry-run", {"action": "store_true"}),
        ],
    )
    pe.set_defaults(func=_cmd_eval)

    ps = sub.add_parser("serve", help="Run a single model RPC server (sam31 | vlm | mimic | policy | depth)")
    _add_args(ps, [("service", {"choices": list(_SERVICE_MODULES)}), ("service_args", {"nargs": argparse.REMAINDER})])
    ps.set_defaults(func=_cmd_serve)

    psum = sub.add_parser("summarize", help="Summarize one or more v2 run directories")
    psum.add_argument("runs", nargs="+")
    psum.set_defaults(func=_cmd_summarize)

    pcmp = sub.add_parser("compare", help="Exact paired comparison between two runs (new - base)")
    _add_args(
        pcmp,
        [
            ("new_run", {}),
            ("base_run", {}),
            ("--unit", {"default": "episode", "choices": ["episode", "index"]}),
            ("--allow-partial", {"action": "store_true", "help": "Compare only the intersection of episode IDs"}),
            ("--alpha", {"type": float, "default": 0.05}),
            (
                "--exploratory",
                {
                    "action": "store_true",
                    "help": "Compare runs of different or modified code, simulators, model files or instructions, "
                    "or without provenance. The result says why and claims no significance",
                },
            ),
        ],
    )
    pcmp.set_defaults(func=_cmd_compare)

    pimp = sub.add_parser("import-legacy", help="Convert a legacy $RUNS_DIR folder to v2 schema")
    _add_args(pimp, [("legacy_dir", {}), ("out_dir", {}), ("--name", {"default": None})])
    pimp.set_defaults(func=_cmd_import_legacy)

    psel = sub.add_parser("selector", help="Train or offline-evaluate a TwoModelASM selector")
    sel_sub = psel.add_subparsers(dest="selector_cmd", required=True)
    pst = sel_sub.add_parser("train", help="Train TwoModelASM from paired runs")
    _add_args(
        pst,
        [
            ("--pair", {"action": "append", "required": True}),
            ("--out", {"required": True}),
            ("--candidates", {"nargs": "+", "default": None}),
            ("--no-task-columns", {"action": "store_true"}),
        ],
    )
    pst.set_defaults(func=_cmd_selector)
    pse = sel_sub.add_parser("eval", help="Offline-score a TwoModelASM on paired runs")
    _add_args(
        pse,
        [("--model", {"required": True}), ("--planner-run", {"required": True}), ("--policy-run", {"required": True})],
    )
    pse.set_defaults(func=_cmd_selector)

    pd = sub.add_parser("demos", help="Inspect or export recorded demonstrations")
    d_sub = pd.add_subparsers(dest="demos_cmd", required=True)
    pdi = d_sub.add_parser("inspect", help="Count recorded demos by task")
    pdi.add_argument("roots", nargs="+")
    pdi.set_defaults(func=_cmd_demos)
    pdl = d_sub.add_parser("export-lerobot", help="Export demos to LeRobot v2.0 + visual prompts")
    _add_args(
        pdl,
        [
            ("roots", {"nargs": "+"}),
            ("--out", {"required": True}),
            ("--stats", {"default": "data"}),
            ("--visual-prompts", {"default": None}),
            ("--reword", {"action": "store_true"}),
            ("--all", {"action": "store_true"}),
            ("--per-task-limit", {"type": int, "default": None}),
        ],
    )
    pdl.set_defaults(func=_cmd_demos)
    pdm = d_sub.add_parser("export-mimic", help="Export demos to mimic-video .safetensors + T5 embeddings")
    _add_args(
        pdm,
        [
            ("roots", {"nargs": "+"}),
            ("--out", {"required": True}),
            ("--embeddings", {"required": True}),
            ("--checkpoints", {"default": None}),
            ("--t5-device", {"default": "cpu"}),
            ("--limit", {"type": int, "default": None}),
            ("--visual-prompts", {"action": "store_true"}),
        ],
    )
    pdm.set_defaults(func=_cmd_demos)

    pft = sub.add_parser("finetune", help="Launch 1-GPU VP-VLA fine-tuning via accelerate/DeepSpeed")
    _add_args(
        pft,
        [
            ("run_id", {}),
            ("data_mix", {}),
            ("--data-root", {"required": True}),
            ("--vp-dir", {"required": True}),
            ("--machine-config", {"type": Path, "default": None}),
            ("--ckpt", {"default": None}),
            ("--config-yaml", {"default": None}),
            ("--run-root", {"default": None}),
            ("--base-vlm", {"default": None, "help": "Hub id or absolute path of the Qwen3-VL base model"}),
            ("--gpu", {"type": int, "default": 0}),
            ("--batch-size", {"type": int, "default": 16}),
            ("--frozen-layers", {"type": int, "default": 24}),
            ("--max-steps", {"type": int, "default": 20000}),
            ("--warmup-steps", {"type": int, "default": 1000}),
            ("--save-interval", {"type": int, "default": None}),
            ("--eval-interval", {"type": int, "default": None}),
            ("--validation-root", {"help": "LeRobot root for a layout-disjoint validation probe"}),
            ("--validation-vp-dir", {"help": "Matching validation visual prompt root"}),
            ("--workers", {"type": int, "default": 4}),
            ("--port", {"type": int, "default": 29517}),
            ("--lr-action", {"type": float, "default": None}),
            ("--lr-vlm", {"type": float, "default": None}),
            ("--allow-busy-gpu", {"action": "store_true"}),
            ("--dry-run", {"action": "store_true"}),
        ],
    )
    pft.set_defaults(func=_cmd_finetune)

    pgg = sub.add_parser("gpu-guard", help="Check or run a command under Landlock off-limits GPU guard")
    pgg.add_argument("--check", action="store_true", help="Show which GPUs the guard blocks")
    pgg.add_argument("guard_args", nargs=argparse.REMAINDER)
    pgg.set_defaults(func=lambda a: _run_gpu_guard(["--check"] if a.check else a.guard_args))

    pei = sub.add_parser("energy-idle", help="Measure idle GPU power via NVML (for energy baseline subtraction)")
    _add_args(
        pei,
        [
            ("--gpu", {"type": int, "default": 0}),
            ("--seconds", {"type": float, "default": 60.0}),
            ("--settle", {"type": float, "default": 10.0}),
            ("--out", {"default": None}),
        ],
    )
    pei.set_defaults(func=_cmd_energy_idle)

    return p


def _run_gpu_guard(argv: list[str]) -> None:
    from vpvla.runner.gpu_guard import main as guard_main

    guard_main(argv)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
