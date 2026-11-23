"""Unified CLI entry point (`python -m vpvla <command>` or `vpvla <command>`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from vpvla.analysis import Run, compare_runs, import_legacy_run, offline_asm_eval
from vpvla.config import (
    DEFAULT_FRONTIER_EFFORT,
    DEFAULT_FRONTIER_MODEL,
    AgentConfig,
    EvalConfig,
    LayoutConfig,
    MachineConfig,
    NoiseConfig,
    PlannerConfig,
    PolicyConfig,
)
from vpvla.controllers.frontier import (
    DEFAULT_RELAY_PORT,
    DEFAULT_RETRIES,
    FrontierRelay,
    collect_answers,
    make_relay_server,
    read_answers,
    read_frames,
    usage_cost,
)
from vpvla.controllers.selector import TrainingPair, TwoModelASM, train_two_model_from_runs
from vpvla.runner import run_eval
from vpvla.training import (
    FinetuneConfig,
    discover_demos,
    export_lerobot_from_roots,
    export_mimic_from_roots,
    launch_finetune,
    summarize_demos,
)


def _cmd_eval(args: argparse.Namespace) -> None:
    machine = MachineConfig.resolve(args.machine_config)
    if args.config:
        cfg = EvalConfig.load(args.config)
        if args.name:
            cfg.name = args.name
        if args.gpu is not None:
            cfg.gpu = args.gpu
        if args.workers is not None:
            cfg.workers = args.workers
        if args.resume:
            cfg.resume = True
    else:
        if not args.name:
            raise SystemExit("Pass either --config FILE or --name RUN_NAME")
        takeover = tuple(args.takeover_steps) if args.takeover_steps else None
        ep_range = tuple(args.episode_range) if args.episode_range else None
        cfg = EvalConfig(
            name=args.name,
            controller=args.controller,
            suite=args.suite,
            tasks=args.tasks,
            layouts=LayoutConfig.parse(args.layouts, episodes=args.episodes),
            instruction_set=args.instruction_set,
            noise=NoiseConfig(
                depth=args.depth_noise,
                rgb=args.rgb_noise,
                missing_depth=args.missing_depth,
                seed=args.noise_seed,
            ),
            planner=PlannerConfig(
                task_source=args.task_source,
                target_source=args.target_source,
                planner_seed=args.planner_seed,
                vlm_plan_min_score=args.vlm_plan_min_score,
                vlm_plan_answers=args.vlm_plan_answers,
            ),
            policy=PolicyConfig(
                kind=args.policy,
                ckpt_path=args.ckpt,
                action_instruction=args.action_instruction,
                fast=not args.no_fast,
                vlm_seed_offset=args.vlm_seed_offset,
            ),
            agent=AgentConfig(
                model_mode=args.agent_model,
                relay=args.agent_relay,
                model=args.frontier_model,
                effort=args.frontier_effort,
            ),
            selector_path=args.selector,
            takeover_steps=takeover,  # type: ignore[arg-type]
            gpu=0 if args.gpu is None else args.gpu,
            workers=4 if args.workers is None else args.workers,
            mps=args.mps,
            episode_steps=args.episode_steps,
            save_videos=not args.no_videos,
            record_demos=args.record_demos,
            measure_energy=args.measure_energy,
            resume=args.resume,
            episode_range=ep_range,  # type: ignore[arg-type]
        )
    run_eval(cfg, machine, dry_run=args.dry_run)


def _cmd_energy_idle(args: argparse.Namespace) -> None:
    from vpvla.sim.energy import GPUEnergy, measure_idle_power

    res = measure_idle_power(GPUEnergy(args.gpu), seconds=args.seconds, settle=args.settle)
    text = json.dumps(res, indent=2) + "\n"
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
    print(text, end="")


def _cmd_serve(args: argparse.Namespace) -> None:
    if args.service == "sam31":
        from vpvla.services.sam31 import main as run_srv
    elif args.service == "vlm":
        from vpvla.services.vlm import main as run_srv
    elif args.service == "mimic":
        from vpvla.services.mimic_video import main as run_srv
    else:
        raise SystemExit(f"Unknown service {args.service!r}")
    run_srv(args.service_args)


def _cmd_summarize(args: argparse.Namespace) -> None:
    for path in args.runs:
        print("\n".join(Run.load(path).summary_lines()))
        print()


def _cmd_compare(args: argparse.Namespace) -> None:
    new_run, base_run = Run.load(args.new_run), Run.load(args.base_run)
    cmp = compare_runs(new_run, base_run, unit_mode=args.unit)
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
        task_cols = [] if args.no_task_columns else None
        asm = train_two_model_from_runs(pairs, planner_candidates=candidates, task_columns=task_cols)
        print("\n".join(asm.describe()))
        asm.save(args.out)
        print(f"Saved TwoModelASM to {args.out}")
    elif args.selector_cmd == "eval":
        asm = TwoModelASM.load(args.model)
        res = offline_asm_eval(Run.load(args.planner_run), Run.load(args.policy_run), asm)
        print(
            f"Offline ASM ({res['n_episodes']} eps): planner={100 * res['planner_rate']:.1f}%, "
            f"policy={100 * res['policy_rate']:.1f}%, ASM={100 * res['asm_rate']:.1f}% "
            f"(planner share {100 * res['planner_share']:.1f}%), oracle={100 * res['oracle_rate']:.1f}%"
        )


def _cmd_frontier(args: argparse.Namespace) -> None:
    if args.frontier_cmd == "answers":
        frames = read_frames(args.frames)
        done = read_answers(args.answers) if Path(args.answers).exists() else {}
        left = [f for f in frames if (f["key"], f["instruction"]) not in done]
        print(f"{len(frames)} frames: {len(frames) - len(left)} answered, {len(left)} remaining")
        if args.dry_run or not left:
            return
        import anthropic

        client = anthropic.Anthropic(max_retries=DEFAULT_RETRIES)
        errors = (anthropic.APIStatusError, anthropic.APIConnectionError, anthropic.APITimeoutError)

        def send(kw: dict[str, Any]):
            with client.messages.stream(**kw) as stream:
                return stream.get_final_message()

        check = send(
            {
                "model": args.model,
                "max_tokens": 1024,
                "output_config": {"effort": args.effort},
                "messages": [{"role": "user", "content": "Reply with the one word: ready"}],
            }
        )
        print(f"API check OK: {check.model} ({check.stop_reason})")
        counts = collect_answers(
            frames, args.answers, send, errors, model=args.model, effort=args.effort, limit=args.limit
        )
        rows = list(read_answers(args.answers).values())
        total_cost = sum(usage_cost(r.get("usage") or {}, args.model) or 0.0 for r in rows)
        print(f"Done: {counts}; total saved={len(rows)}/{len(frames)} (~${total_cost:.2f})")
        if counts["errors"]:
            sys.exit(2)
    elif args.frontier_cmd == "relay":
        import anthropic

        client = anthropic.Anthropic(max_retries=DEFAULT_RETRIES)
        errors = (anthropic.APIStatusError, anthropic.APIConnectionError, anthropic.APITimeoutError)

        def ask(req: dict[str, Any]) -> dict[str, Any]:
            with client.messages.stream(**req) as stream:
                return stream.get_final_message().to_dict()

        relay = FrontierRelay(
            ask,
            errors,
            args.log,
            allowed_model=args.model,
            allowed_effort=args.effort,
            limit_usd=args.limit_usd,
        )
        server = make_relay_server(relay, port=args.port)
        print(f"Frontier relay on 127.0.0.1:{args.port} ({args.model}, effort={args.effort}, spent=${relay.spent:.2f})")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print(f"Relay stopped (total spent=${relay.spent:.2f})")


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
        )
        summary.pop("files", None)
        print(json.dumps(summary, indent=2))


def _cmd_finetune(args: argparse.Namespace) -> None:
    machine = MachineConfig.resolve(args.machine_config)
    cfg = FinetuneConfig(
        run_id=args.run_id,
        data_mix=args.data_mix,
        data_root=args.data_root,
        vp_dir=args.vp_dir,
        ckpt=args.ckpt or "",
        config_yaml=args.config_yaml or "",
        run_root=args.run_root or "",
        base_vlm=args.base_vlm,
        gpu=args.gpu,
        batch_size=args.batch_size,
        frozen_layers=args.frozen_layers,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        save_interval=args.save_interval,
        workers=args.workers,
        port=args.port,
        lr_action=args.lr_action,
        lr_vlm=args.lr_vlm,
        allow_busy_gpu=args.allow_busy_gpu,
    )
    launch_finetune(cfg, machine, dry_run=args.dry_run)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vpvla", description="VP-VLA unified evaluation, analysis, and training CLI")
    sub = p.add_subparsers(dest="command", required=True)

    # eval
    pe = sub.add_parser("eval", help="Run an evaluation from YAML/TOML/JSON config or CLI flags")
    pe.add_argument("--config", type=Path, default=None, help="Path to EvalConfig (.yaml/.toml/.json)")
    pe.add_argument("--machine-config", type=Path, default=None, help="Optional host paths config file")
    pe.add_argument("--name", type=str, default=None, help="Run directory name (or absolute path)")
    pe.add_argument(
        "--controller",
        default="planner",
        choices=["vla", "planner", "selector", "takeover", "agent", "frames", "null"],
    )
    pe.add_argument("--suite", default="simpler", choices=["simpler", "harder", "novel", "choice"])
    pe.add_argument("--tasks", nargs="+", default=None)
    pe.add_argument("--layouts", default="paper", help="paper | heldout | seedN | iidN")
    pe.add_argument("--episodes", type=int, default=None, help="Episodes per task override")
    pe.add_argument("--episode-range", type=int, nargs=2, default=None, metavar=("START", "END"))
    pe.add_argument("--instruction-set", default="default")
    pe.add_argument("--depth-noise", default="none")
    pe.add_argument("--rgb-noise", default="none")
    pe.add_argument("--missing-depth", default="none", choices=["none", "target"])
    pe.add_argument("--noise-seed", type=int, default=0)
    pe.add_argument("--task-source", default="rule", choices=["rule", "vlm", "vp"])
    pe.add_argument("--target-source", default="camera", choices=["camera", "sim"])
    pe.add_argument("--planner-seed", type=int, default=0)
    pe.add_argument("--vlm-plan-min-score", type=float, default=0.0)
    pe.add_argument("--vlm-plan-answers", default=None)
    pe.add_argument("--policy", default="vpvla", choices=["vpvla", "mimic"])
    pe.add_argument("--ckpt", default=None)
    pe.add_argument("--action-instruction", default="task", choices=["task", "subtask"])
    pe.add_argument("--no-fast", action="store_true")
    pe.add_argument("--vlm-seed-offset", type=int, default=0)
    pe.add_argument("--selector", default=None)
    pe.add_argument("--takeover-steps", type=int, nargs=2, default=None, metavar=("LO", "HI"))
    pe.add_argument("--agent-model", default="relay", choices=["relay", "scripted"])
    pe.add_argument("--agent-relay", default=None)
    pe.add_argument("--frontier-model", default=DEFAULT_FRONTIER_MODEL)
    pe.add_argument("--frontier-effort", default=DEFAULT_FRONTIER_EFFORT)
    pe.add_argument("--gpu", type=int, default=None)
    pe.add_argument("--workers", type=int, default=None)
    pe.add_argument("--mps", action=argparse.BooleanOptionalAction, default=None)
    pe.add_argument("--episode-steps", type=int, default=None)
    pe.add_argument("--no-videos", action="store_true")
    pe.add_argument("--record-demos", action="store_true")
    pe.add_argument("--measure-energy", action="store_true")
    pe.add_argument("--resume", action="store_true")
    pe.add_argument("--dry-run", action="store_true")
    pe.set_defaults(func=_cmd_eval)

    # serve
    ps = sub.add_parser("serve", help="Run a single model RPC server (sam31 | vlm | mimic)")
    ps.add_argument("service", choices=["sam31", "vlm", "mimic"])
    ps.add_argument("service_args", nargs=argparse.REMAINDER)
    ps.set_defaults(func=_cmd_serve)

    # summarize
    psum = sub.add_parser("summarize", help="Summarize one or more v2 run directories")
    psum.add_argument("runs", nargs="+")
    psum.set_defaults(func=_cmd_summarize)

    # compare
    pcmp = sub.add_parser("compare", help="Exact paired comparison between two runs (new - base)")
    pcmp.add_argument("new_run")
    pcmp.add_argument("base_run")
    pcmp.add_argument("--unit", default="episode", choices=["episode", "index"])
    pcmp.add_argument("--alpha", type=float, default=0.05)
    pcmp.set_defaults(func=_cmd_compare)

    # import-legacy
    pimp = sub.add_parser("import-legacy", help="Convert a legacy $RUNS_DIR folder to v2 schema")
    pimp.add_argument("legacy_dir")
    pimp.add_argument("out_dir")
    pimp.add_argument("--name", default=None)
    pimp.set_defaults(func=_cmd_import_legacy)

    # selector
    psel = sub.add_parser("selector", help="Train or offline-evaluate a TwoModelASM selector")
    sel_sub = psel.add_subparsers(dest="selector_cmd", required=True)
    pst = sel_sub.add_parser("train", help="Train TwoModelASM from paired runs")
    pst.add_argument("--pair", action="append", required=True, help="PLANNER_DIR:POLICY_DIR[:POLICY_DIR...]")
    pst.add_argument("--out", required=True)
    pst.add_argument("--candidates", nargs="+", default=None)
    pst.add_argument(
        "--no-task-columns",
        action="store_true",
        help="Train a task-agnostic TwoModelASM (required for evaluating on unseen novel tasks)",
    )
    pst.set_defaults(func=_cmd_selector)
    pse = sel_sub.add_parser("eval", help="Offline-score a TwoModelASM on paired runs")
    pse.add_argument("--model", required=True)
    pse.add_argument("--planner-run", required=True)
    pse.add_argument("--policy-run", required=True)
    pse.set_defaults(func=_cmd_selector)

    # frontier
    pfr = sub.add_parser("frontier", help="Frontier-model batch answers collector and agent relay")
    fr_sub = pfr.add_subparsers(dest="frontier_cmd", required=True)
    pfa = fr_sub.add_parser("answers", help="Collect offline VLM-plan answers from exported frames")
    pfa.add_argument("frames")
    pfa.add_argument("answers")
    pfa.add_argument("--model", default=DEFAULT_FRONTIER_MODEL)
    pfa.add_argument("--effort", default=DEFAULT_FRONTIER_EFFORT)
    pfa.add_argument("--limit", type=int, default=None)
    pfa.add_argument("--dry-run", action="store_true")
    pfa.set_defaults(func=_cmd_frontier)
    pfr_rel = fr_sub.add_parser("relay", help="Serve SSH-tunneled HTTP API relay for AgentController")
    pfr_rel.add_argument("log")
    pfr_rel.add_argument("--port", type=int, default=DEFAULT_RELAY_PORT)
    pfr_rel.add_argument("--model", default=DEFAULT_FRONTIER_MODEL)
    pfr_rel.add_argument("--effort", default=DEFAULT_FRONTIER_EFFORT)
    pfr_rel.add_argument("--limit-usd", type=float, default=None)
    pfr_rel.set_defaults(func=_cmd_frontier)

    # demos
    pd = sub.add_parser("demos", help="Inspect or export recorded demonstrations")
    d_sub = pd.add_subparsers(dest="demos_cmd", required=True)
    pdi = d_sub.add_parser("inspect", help="Count recorded demos by task")
    pdi.add_argument("roots", nargs="+")
    pdi.set_defaults(func=_cmd_demos)
    pdl = d_sub.add_parser("export-lerobot", help="Export demos to LeRobot v2.0 + visual prompts")
    pdl.add_argument("roots", nargs="+")
    pdl.add_argument("--out", required=True)
    pdl.add_argument("--stats", default="data")
    pdl.add_argument("--visual-prompts", default=None)
    pdl.add_argument("--reword", action="store_true")
    pdl.add_argument("--all", action="store_true")
    pdl.add_argument("--per-task-limit", type=int, default=None)
    pdl.set_defaults(func=_cmd_demos)
    pdm = d_sub.add_parser("export-mimic", help="Export demos to mimic-video .safetensors + T5 embeddings")
    pdm.add_argument("roots", nargs="+")
    pdm.add_argument("--out", required=True)
    pdm.add_argument("--embeddings", required=True)
    pdm.add_argument("--checkpoints", default=None)
    pdm.add_argument("--t5-device", default="cpu")
    pdm.add_argument("--limit", type=int, default=None)
    pdm.set_defaults(func=_cmd_demos)

    # finetune
    pft = sub.add_parser("finetune", help="Launch 1-GPU VP-VLA fine-tuning via accelerate/DeepSpeed")
    pft.add_argument("run_id")
    pft.add_argument("data_mix")
    pft.add_argument("--data-root", required=True)
    pft.add_argument("--vp-dir", required=True)
    pft.add_argument("--machine-config", type=Path, default=None)
    pft.add_argument("--ckpt", default=None)
    pft.add_argument("--config-yaml", default=None)
    pft.add_argument("--run-root", default=None)
    pft.add_argument("--base-vlm", default=None)
    pft.add_argument("--gpu", type=int, default=0)
    pft.add_argument("--batch-size", type=int, default=16)
    pft.add_argument("--frozen-layers", type=int, default=24)
    pft.add_argument("--max-steps", type=int, default=20000)
    pft.add_argument("--warmup-steps", type=int, default=1000)
    pft.add_argument("--save-interval", type=int, default=None)
    pft.add_argument("--workers", type=int, default=4)
    pft.add_argument("--port", type=int, default=29517)
    pft.add_argument("--lr-action", type=float, default=None)
    pft.add_argument("--lr-vlm", type=float, default=None)
    pft.add_argument("--allow-busy-gpu", action="store_true")
    pft.add_argument("--dry-run", action="store_true")
    pft.set_defaults(func=_cmd_finetune)

    # gpu-guard
    pgg = sub.add_parser("gpu-guard", help="Check or run a command under Landlock off-limits GPU guard")
    pgg.add_argument("guard_args", nargs=argparse.REMAINDER)
    pgg.set_defaults(func=lambda a: _run_gpu_guard(a.guard_args))

    # energy-idle
    pei = sub.add_parser("energy-idle", help="Measure idle GPU power via NVML (for energy baseline subtraction)")
    pei.add_argument("--gpu", type=int, default=0)
    pei.add_argument("--seconds", type=float, default=60.0)
    pei.add_argument("--settle", type=float, default=10.0)
    pei.add_argument("--out", default=None)
    pei.set_defaults(func=_cmd_energy_idle)

    return p


def _run_gpu_guard(argv: list[str]) -> None:
    from vpvla.runner.gpu_guard import main as guard_main

    guard_main(argv)


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
