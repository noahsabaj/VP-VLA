"""Automated 64-episode Pareto sweep for VP-VLA + MPlib + mimic-video optimizations."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vpvla.config import EvalConfig, LayoutConfig, MachineConfig, NoiseConfig, PlannerConfig, PolicyConfig
from vpvla.provenance import check_config, require_clean
from vpvla.runner import run_eval
from vpvla.schema import load_episodes, matched_keys, read_manifest


@dataclass(frozen=True)
class CandidateResult:
    name: str
    params: dict[str, Any]
    episodes: int
    success_rate: float
    mean_wall_seconds: float
    total_wall_seconds: float


def summarize_run(run_dir: Path, name: str, params: dict[str, Any]) -> CandidateResult:
    records = load_episodes(run_dir)
    expected = {(task, i) for task in EvalConfig(name=name).resolved_tasks() for i in range(16)}
    if {(r.task, r.episode_id) for r in records} != expected or any(
        r.layout_seed != 16 or not r.layout_per_episode or not (0.0 < r.wall_seconds < float("inf")) for r in records
    ):
        raise ValueError(f"Expected 64 timed iid16 trials in {run_dir}")
    n = len(records)
    walls = [float(r.wall_seconds) for r in records]
    return CandidateResult(
        name, dict(params), n, 100.0 * sum(r.success for r in records) / n, sum(walls) / n, sum(walls)
    )


def select_winner(
    baseline: CandidateResult, candidates: list[CandidateResult], *, max_drop_pp: float = 1.0
) -> CandidateResult:
    """Return the fastest candidate whose success rate stays within `max_drop_pp` of `baseline`."""
    floor = baseline.success_rate - float(max_drop_pp)
    eligible = [c for c in [baseline, *candidates] if c.success_rate >= floor - 1e-9]
    return min(eligible, key=lambda c: (c.mean_wall_seconds, -c.success_rate))


def _sweep_eval(
    name: str,
    controller: str,
    machine: MachineConfig,
    workers: int,
    params: dict[str, Any],
    *,
    score_only: bool = False,
    **kw: Any,
) -> CandidateResult:
    cfg = EvalConfig(
        name=name,
        controller=controller,
        suite="simpler",
        layouts=LayoutConfig.parse("iid16"),
        episode_range=(0, 16),
        gpu=0,
        workers=workers,
        save_videos=False,
        resume=True,
        **kw,
    )
    if score_only:
        run_dir = machine.run_dir(name)
        manifest = read_manifest(run_dir)
        if manifest.run_name != name or manifest.git_commit == "unknown" or not manifest.provenance:
            raise ValueError(f"Unversioned sweep result {run_dir}")
        recorded = EvalConfig.from_dict(manifest.config)
        check_config(recorded.to_dict(), cfg.to_dict(), ignore={"resume"})
    else:
        run_dir = run_eval(cfg, machine)
    return summarize_run(run_dir, name, params)


def _pack_sweep(results: list[CandidateResult], max_drop_pp: float) -> dict[str, Any]:
    winner = select_winner(results[0], results[1:], max_drop_pp=max_drop_pp)
    return {"baseline": asdict(results[0]), "candidates": [asdict(r) for r in results], "winner": asdict(winner)}


def run_vlapl_sweep(
    machine: MachineConfig, *, vlapl_ckpt: str, workers: int, max_drop_pp: float, score_only: bool = False
) -> dict[str, Any]:
    grid = [
        ("sweep_vlapl_s1_sam1", 1, 1),
        ("sweep_vlapl_s1_sam2", 1, 2),
        ("sweep_vlapl_s1_sam4", 1, 4),
        ("sweep_vlapl_s2_sam2", 2, 2),
        ("sweep_vlapl_s2_sam4", 2, 4),
        ("sweep_vlapl_s3_sam3", 3, 3),
        ("sweep_vlapl_s4_sam4", 4, 4),
    ]
    results = [
        _sweep_eval(
            name,
            "vla",
            machine,
            workers,
            {"action_stride": stride, "sam_refresh_every": sam_every},
            score_only=score_only,
            policy=PolicyConfig(
                kind="vpvla", ckpt_path=vlapl_ckpt, fast=True, action_stride=stride, sam_refresh_every=sam_every
            ),
        )
        for name, stride, sam_every in grid
    ]
    return _pack_sweep(results, max_drop_pp)


def run_planner_sweep(
    machine: MachineConfig, *, workers: int, max_drop_pp: float, score_only: bool = False
) -> dict[str, Any]:
    grid = [
        ("sweep_plan_t200_noscrew", 2.0, False),
        ("sweep_plan_t200_screw", 2.0, True),
        ("sweep_plan_t075_screw", 0.75, True),
        ("sweep_plan_t050_screw", 0.50, True),
    ]
    combined: list[CandidateResult] = []
    details: list[dict[str, Any]] = []
    for name, ptime, screw in grid:
        params = {"planning_time": ptime, "use_screw_precheck": screw}
        pln = PlannerConfig(
            task_source="vlm",
            target_source="camera",
            planner_seed=0,
            planning_time=ptime,
            use_screw_precheck=screw,
            fast=True,
        )
        r_clean = _sweep_eval(
            f"{name}_clean",
            "planner",
            machine,
            workers,
            params,
            score_only=score_only,
            noise=NoiseConfig(depth="none"),
            planner=pln,
        )
        r_harsh = _sweep_eval(
            f"{name}_harsh",
            "planner",
            machine,
            workers,
            params,
            score_only=score_only,
            noise=NoiseConfig(depth="harsh"),
            planner=pln,
        )
        combined.append(
            CandidateResult(
                name,
                params,
                r_clean.episodes + r_harsh.episodes,
                0.5 * (r_clean.success_rate + r_harsh.success_rate),
                0.5 * (r_clean.mean_wall_seconds + r_harsh.mean_wall_seconds),
                r_clean.total_wall_seconds + r_harsh.total_wall_seconds,
            )
        )
        details.append({"name": name, "params": params, "clean": asdict(r_clean), "harsh": asdict(r_harsh)})

    base_clean, base_joint = details[0]["clean"]["success_rate"], combined[0]
    eligible = [
        cand
        for cand, det in zip(combined, details, strict=True)
        if det["clean"]["success_rate"] >= base_clean - max_drop_pp - 1e-9
        and cand.success_rate >= base_joint.success_rate - max_drop_pp - 1e-9
    ]
    winner = min(eligible, key=lambda c: (c.mean_wall_seconds, -c.success_rate))
    return {"baseline": asdict(base_joint), "candidates": details, "winner": asdict(winner)}


def run_handoff_ab(
    machine: MachineConfig,
    *,
    vlapl_ckpt: str,
    selector_path: str,
    vlapl_win: dict[str, Any],
    planner_win: dict[str, Any],
    workers: int,
    max_drop_pp: float,
    score_only: bool = False,
) -> dict[str, Any]:
    pln = PlannerConfig(
        task_source="vlm",
        target_source="camera",
        planner_seed=0,
        planning_time=float(planner_win["planning_time"]),
        use_screw_precheck=bool(planner_win["use_screw_precheck"]),
        fast=True,
    )
    results = [
        _sweep_eval(
            f"sweep_handoff_{'on' if handoff else 'off'}",
            "selector",
            machine,
            workers,
            {"handoff_first_look": handoff},
            score_only=score_only,
            noise=NoiseConfig(depth="harsh"),
            planner=pln,
            selector_path=selector_path,
            policy=PolicyConfig(
                kind="vpvla",
                ckpt_path=vlapl_ckpt,
                fast=True,
                action_stride=int(vlapl_win["action_stride"]),
                sam_refresh_every=int(vlapl_win["sam_refresh_every"]),
                handoff_first_look=handoff,
            ),
        )
        for handoff in (False, True)
    ]
    return _pack_sweep(results, max_drop_pp)


def run_mimic_sweep(
    machine: MachineConfig, *, workers: int, max_drop_pp: float, score_only: bool = False
) -> dict[str, Any]:
    grid = [
        ("sweep_mimic_e5_st10", 5, 10),
        ("sweep_mimic_e8_st10", 8, 10),
        ("sweep_mimic_e10_st10", 10, 10),
        ("sweep_mimic_e5_st5", 5, 5),
        ("sweep_mimic_e8_st5", 8, 5),
    ]
    results = [
        _sweep_eval(
            name,
            "vla",
            machine,
            workers,
            {"mimic_execute": ex, "mimic_action_steps": st},
            score_only=score_only,
            policy=PolicyConfig(kind="mimic", fast=True, mimic_execute=ex, mimic_action_steps=st),
        )
        for name, ex, st in grid
    ]
    return _pack_sweep(results, max_drop_pp)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Run the 64-episode Pareto sweep and save the winning settings")
    p.add_argument("--out-profile", type=Path, required=True)
    p.add_argument(
        "--vlapl-ckpt", type=str, default="/data2/noah/marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt"
    )
    p.add_argument("--selector-path", type=str, default="/data2/noah/paper_runs/models/asm_unified_seen.json")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--mimic-workers", type=int, default=1)
    p.add_argument(
        "--score-only",
        action="store_true",
        help="Use only complete, matching, versioned trials. Never launch GPU workers.",
    )
    p.add_argument("--runs-dir", type=Path, help="Sweep input/output folder (defaults to RUNS_DIR)")
    p.add_argument("--max-drop-pp", type=float, default=1.0)
    args = p.parse_args(argv)

    machine = MachineConfig.resolve()
    if args.runs_dir is not None:
        machine.runs_dir = str(args.runs_dir)
    vlapl = run_vlapl_sweep(
        machine,
        vlapl_ckpt=args.vlapl_ckpt,
        workers=args.workers,
        score_only=args.score_only,
        max_drop_pp=args.max_drop_pp,
    )
    planner = run_planner_sweep(machine, workers=args.workers, score_only=args.score_only, max_drop_pp=args.max_drop_pp)
    handoff = run_handoff_ab(
        machine,
        vlapl_ckpt=args.vlapl_ckpt,
        selector_path=args.selector_path,
        vlapl_win=vlapl["winner"]["params"],
        planner_win=planner["winner"]["params"],
        workers=args.workers,
        score_only=args.score_only,
        max_drop_pp=args.max_drop_pp,
    )
    mimic = run_mimic_sweep(
        machine, workers=args.mimic_workers, score_only=args.score_only, max_drop_pp=args.max_drop_pp
    )

    profile = {"max_drop_pp": args.max_drop_pp, "vlapl": vlapl, "planner": planner, "handoff": handoff, "mimic": mimic}
    # Compare each series under a single runtime, including the same model content.
    provenance = {}
    for series in ("vlapl", "planner", "handoff", "mimic"):
        rows = profile[series]["candidates"]
        if series == "planner":
            rows = [row[key] for row in rows for key in ("clean", "harsh")]
        seen = None
        reference = None
        for row in rows:
            root = machine.run_dir(row["name"])
            manifest = read_manifest(root)
            stamp = manifest.provenance
            identity = {
                key: stamp.get(key)
                for key in ("source_sha256", "inputs", "mimic_checkpoints", "simulator", "environment")
            }
            require_clean(stamp, manifest.git_commit, row["name"])
            if not identity["source_sha256"] or (seen is not None and seen != identity):
                raise ValueError(f"Incompatible source or model in {series} sweep")
            current = {(r.task, r.episode_id): r for r in load_episodes(root)}
            if not all(r.instruction and r.layout_truth for r in current.values()):
                raise ValueError(f"Incomplete layout or prompt in {root}")
            if reference is None:
                reference = current
            else:
                matched_keys(reference, current, same_instruction=True)
            seen = identity
        provenance[series] = seen["source_sha256"]
    profile["runtime_sha256"] = provenance
    args.out_profile.parent.mkdir(parents=True, exist_ok=True)
    args.out_profile.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    print(f"Saved winning profile -> {args.out_profile}")
    print(json.dumps({k: profile[k]["winner"] for k in ("vlapl", "planner", "handoff", "mimic")}, indent=2))


if __name__ == "__main__":
    main()
