"""Automated 64-episode Pareto sweep for VP-VLA + MPlib + mimic-video optimizations.

Evaluates candidate algorithmic knobs on `iid16[0:16]` (64 episodes across the 4 Bridge tasks),
enforces a strict accuracy budget (default: within 1.0 pp of baseline), records latency/accuracy
tables into `winning_profile.json`, and materializes full Gap #1 + mimic-video benchmark configs
using the winning settings.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from vpvla.config import EvalConfig, LayoutConfig, MachineConfig, NoiseConfig, PlannerConfig, PolicyConfig
from vpvla.runner import run_eval
from vpvla.schema import load_episodes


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
    if not records:
        raise RuntimeError(f"No episodes recorded in {run_dir}")
    n = len(records)
    sr = 100.0 * sum(r.success for r in records) / n
    walls = [float(r.wall_seconds) for r in records]
    return CandidateResult(
        name=name,
        params=dict(params),
        episodes=n,
        success_rate=sr,
        mean_wall_seconds=sum(walls) / n,
        total_wall_seconds=sum(walls),
    )


def select_winner(
    baseline: CandidateResult,
    candidates: list[CandidateResult],
    *,
    max_drop_pp: float = 1.0,
) -> CandidateResult:
    """Return the fastest candidate whose success rate stays within `max_drop_pp` of `baseline`."""
    floor = baseline.success_rate - float(max_drop_pp)
    eligible = [c for c in [baseline, *candidates] if c.success_rate >= floor - 1e-9]
    return min(eligible, key=lambda c: (c.mean_wall_seconds, -c.success_rate))


def _eval_and_summarize(cfg: EvalConfig, machine: MachineConfig, params: dict[str, Any]) -> CandidateResult:
    run_dir = run_eval(cfg, machine)
    return summarize_run(run_dir, cfg.name, params)


def run_vlapl_sweep(
    machine: MachineConfig,
    *,
    vlapl_ckpt: str,
    workers: int,
    max_drop_pp: float,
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
    results: list[CandidateResult] = []
    for name, stride, sam_every in grid:
        cfg = EvalConfig(
            name=name,
            controller="vla",
            suite="simpler",
            layouts=LayoutConfig.parse("iid16"),
            episode_range=(0, 16),
            policy=PolicyConfig(
                kind="vpvla",
                ckpt_path=vlapl_ckpt,
                fast=True,
                action_stride=stride,
                sam_refresh_every=sam_every,
            ),
            gpu=0,
            workers=workers,
            save_videos=False,
            resume=True,
        )
        results.append(_eval_and_summarize(cfg, machine, {"action_stride": stride, "sam_refresh_every": sam_every}))
    winner = select_winner(results[0], results[1:], max_drop_pp=max_drop_pp)
    return {
        "baseline": asdict(results[0]),
        "candidates": [asdict(r) for r in results],
        "winner": asdict(winner),
    }


def run_planner_sweep(
    machine: MachineConfig,
    *,
    workers: int,
    max_drop_pp: float,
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
        clean_cfg = EvalConfig(
            name=f"{name}_clean",
            controller="planner",
            suite="simpler",
            layouts=LayoutConfig.parse("iid16"),
            episode_range=(0, 16),
            noise=NoiseConfig(depth="none", rgb="none", missing_depth="none", seed=0),
            planner=PlannerConfig(
                task_source="vlm",
                target_source="camera",
                planner_seed=0,
                planning_time=ptime,
                use_screw_precheck=screw,
                fast=True,
            ),
            gpu=0,
            workers=workers,
            save_videos=False,
            resume=True,
        )
        harsh_cfg = EvalConfig(
            name=f"{name}_harsh",
            controller="planner",
            suite="simpler",
            layouts=LayoutConfig.parse("iid16"),
            episode_range=(0, 16),
            noise=NoiseConfig(depth="harsh", rgb="none", missing_depth="none", seed=0),
            planner=PlannerConfig(
                task_source="vlm",
                target_source="camera",
                planner_seed=0,
                planning_time=ptime,
                use_screw_precheck=screw,
                fast=True,
            ),
            gpu=0,
            workers=workers,
            save_videos=False,
            resume=True,
        )
        params = {"planning_time": ptime, "use_screw_precheck": screw}
        r_clean = _eval_and_summarize(clean_cfg, machine, params)
        r_harsh = _eval_and_summarize(harsh_cfg, machine, params)
        # Joint score: require clean within budget AND average clean+harsh accuracy within budget
        joint = CandidateResult(
            name=name,
            params=params,
            episodes=r_clean.episodes + r_harsh.episodes,
            success_rate=0.5 * (r_clean.success_rate + r_harsh.success_rate),
            mean_wall_seconds=0.5 * (r_clean.mean_wall_seconds + r_harsh.mean_wall_seconds),
            total_wall_seconds=r_clean.total_wall_seconds + r_harsh.total_wall_seconds,
        )
        combined.append(joint)
        details.append({"name": name, "params": params, "clean": asdict(r_clean), "harsh": asdict(r_harsh)})

    base_clean = details[0]["clean"]["success_rate"]
    base_joint = combined[0]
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
) -> dict[str, Any]:
    results: list[CandidateResult] = []
    for handoff in (False, True):
        name = f"sweep_handoff_{'on' if handoff else 'off'}"
        cfg = EvalConfig(
            name=name,
            controller="selector",
            suite="simpler",
            layouts=LayoutConfig.parse("iid16"),
            episode_range=(0, 16),
            noise=NoiseConfig(depth="harsh", rgb="none", missing_depth="none", seed=0),
            planner=PlannerConfig(
                task_source="vlm",
                target_source="camera",
                planner_seed=0,
                planning_time=float(planner_win["planning_time"]),
                use_screw_precheck=bool(planner_win["use_screw_precheck"]),
                fast=True,
            ),
            policy=PolicyConfig(
                kind="vpvla",
                ckpt_path=vlapl_ckpt,
                fast=True,
                action_stride=int(vlapl_win["action_stride"]),
                sam_refresh_every=int(vlapl_win["sam_refresh_every"]),
                handoff_first_look=handoff,
            ),
            selector_path=selector_path,
            gpu=0,
            workers=workers,
            save_videos=False,
            resume=True,
        )
        results.append(_eval_and_summarize(cfg, machine, {"handoff_first_look": handoff}))
    winner = select_winner(results[0], results[1:], max_drop_pp=max_drop_pp)
    return {"baseline": asdict(results[0]), "candidates": [asdict(r) for r in results], "winner": asdict(winner)}


def run_mimic_sweep(
    machine: MachineConfig,
    *,
    workers: int,
    max_drop_pp: float,
) -> dict[str, Any]:
    grid = [
        ("sweep_mimic_e5_st10", 5, 10),
        ("sweep_mimic_e8_st10", 8, 10),
        ("sweep_mimic_e10_st10", 10, 10),
        ("sweep_mimic_e5_st5", 5, 5),
        ("sweep_mimic_e8_st5", 8, 5),
    ]
    results: list[CandidateResult] = []
    for name, execute, steps in grid:
        cfg = EvalConfig(
            name=name,
            controller="vla",
            suite="simpler",
            layouts=LayoutConfig.parse("iid16"),
            episode_range=(0, 16),
            policy=PolicyConfig(
                kind="mimic",
                fast=True,
                mimic_execute=execute,
                mimic_action_steps=steps,
            ),
            gpu=0,
            workers=workers,
            save_videos=False,
            resume=True,
        )
        results.append(_eval_and_summarize(cfg, machine, {"mimic_execute": execute, "mimic_action_steps": steps}))
    winner = select_winner(results[0], results[1:], max_drop_pp=max_drop_pp)
    return {"baseline": asdict(results[0]), "candidates": [asdict(r) for r in results], "winner": asdict(winner)}


def generate_optimized_configs(
    base_configs_dir: Path,
    out_configs_dir: Path,
    profile: dict[str, Any],
    *,
    models_dir: Path,
    vlapl_ckpt: str = "/data2/noah/marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt",
    workers: int = 4,
    mimic_workers: int = 4,
) -> list[Path]:
    """Stamp winning sweep knobs onto ALL full Gap #1 (train + T1/T2/T3/T5 + energy) + mimic configs."""
    out_configs_dir.mkdir(parents=True, exist_ok=True)
    vlapl_win = profile["vlapl"]["winner"]["params"]
    plan_win = profile["planner"]["winner"]["params"]
    handoff_win = profile["handoff"]["winner"]["params"]
    mimic_win = profile["mimic"]["winner"]["params"]

    opt_planner = {
        "task_source": "vlm",
        "target_source": "camera",
        "planner_seed": 0,
        "planning_time": float(plan_win["planning_time"]),
        "use_screw_precheck": bool(plan_win["use_screw_precheck"]),
        "fast": True,
    }
    opt_vlapl = {
        "kind": "vpvla",
        "ckpt_path": vlapl_ckpt,
        "fast": True,
        "action_stride": int(vlapl_win["action_stride"]),
        "sam_refresh_every": int(vlapl_win["sam_refresh_every"]),
        "handoff_first_look": bool(handoff_win["handoff_first_look"]),
    }

    written: list[Path] = []

    def write_cfg(filename: str, data: dict[str, Any]) -> None:
        dst = out_configs_dir / filename
        dst.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        written.append(dst)

    # 1. Stamp all existing base configs in experiments/paper/configs/
    for src in sorted(base_configs_dir.glob("*.json")):
        data = json.loads(src.read_text(encoding="utf-8"))
        ctrl = data.get("controller", "planner")
        pol = data.setdefault("policy", {}) if ctrl in ("vla", "selector", "takeover") else None
        pln = data.setdefault("planner", {}) if ctrl in ("planner", "selector", "takeover") else None

        if pln is not None:
            pln["planning_time"] = float(plan_win["planning_time"])
            pln["use_screw_precheck"] = bool(plan_win["use_screw_precheck"])
            pln["fast"] = True

        if pol is not None:
            kind = pol.get("kind", "vpvla")
            if kind == "vpvla":
                pol["fast"] = True
                pol["action_stride"] = int(vlapl_win["action_stride"])
                pol["sam_refresh_every"] = int(vlapl_win["sam_refresh_every"])
                pol["handoff_first_look"] = bool(handoff_win["handoff_first_look"])
            elif kind == "mimic":
                pol["fast"] = True
                pol["mimic_execute"] = int(mimic_win["mimic_execute"])
                pol["mimic_action_steps"] = int(mimic_win["mimic_action_steps"])
                if not data.get("measure_energy", False):
                    data["workers"] = int(mimic_workers)

        if data.get("selector_path"):
            sel_name = Path(data["selector_path"]).name
            data["selector_path"] = str(models_dir / sel_name)

        data["save_videos"] = False
        data["resume"] = True
        write_cfg(src.name, data)

    # 2. Emit full Gap #1 ASM-training & held-out regime configs (matching score_paper.py names)
    def planner_cfg(
        name: str,
        suite: str,
        layouts: Any,
        *,
        depth: str = "none",
        missing_depth: str = "none",
        instruction_set: str = "default",
    ) -> dict[str, Any]:
        return {
            "name": name,
            "controller": "planner",
            "suite": suite,
            "layouts": layouts,
            "instruction_set": instruction_set,
            "noise": {"depth": depth, "rgb": "none", "missing_depth": missing_depth, "seed": 0},
            "planner": dict(opt_planner),
            "gpu": 0,
            "workers": workers,
            "save_videos": False,
            "resume": True,
        }

    def vla_cfg(
        name: str,
        suite: str,
        layouts: Any,
        *,
        instruction_set: str = "default",
    ) -> dict[str, Any]:
        return {
            "name": name,
            "controller": "vla",
            "suite": suite,
            "layouts": layouts,
            "instruction_set": instruction_set,
            "policy": dict(opt_vlapl),
            "gpu": 0,
            "workers": workers,
            "save_videos": False,
            "resume": True,
        }

    extra_specs: list[dict[str, Any]] = [
        # ASM training splits (strictly disjoint from iid16 / iid17 / iid18 test sets)
        planner_cfg("vlmplan_iid11_none", "simpler", "iid11"),
        planner_cfg("vlmplan_iid11_harsh", "simpler", "iid11", depth="harsh"),
        planner_cfg("miss_iid11_none", "simpler", "iid11", missing_depth="target"),
        vla_cfg("vlapl_iid11", "simpler", "iid11"),
        planner_cfg("vlmplan_harder_paper_harsh", "harder", "paper", depth="harsh"),
        vla_cfg("vlapl_harder_paper", "harder", "paper"),
        # T1 held-out clean + VLA-PL (g1_vlmplan_t1_harsh & g1_vlmplan_t1_miss already stamped above)
        planner_cfg("vlmplan_iid16_none", "simpler", "iid16"),
        vla_cfg("vlapl_iid16", "simpler", "iid16"),
        # T3 held-out harder clean + VLA-PL (g1_vlmplan_t3_harsh already stamped above)
        planner_cfg("vlmplan_harder_iid17_none", "harder", {"mode": "iid", "seed": 17, "episodes": 48}),
        vla_cfg("vlapl_harder_iid17", "harder", {"mode": "iid", "seed": 17, "episodes": 48}),
        # T5 held-out unseen novel suite
        planner_cfg("vlmplan_novel_iid18_none", "novel", {"mode": "iid", "seed": 18, "episodes": 48}),
        vla_cfg("vlapl_novel_iid18", "novel", {"mode": "iid", "seed": 18, "episodes": 48}),
    ]
    for word_set in ("synonyms", "attributes", "order", "reasoning"):
        extra_specs.append(
            planner_cfg(f"vlmplan_words_{word_set}_paper_none", "simpler", "paper", instruction_set=word_set)
        )
        extra_specs.append(vla_cfg(f"vlapl_words_{word_set}_paper", "simpler", "paper", instruction_set=word_set))

    # 3. Reviewer-defense & follow-up ablations (#7 monocular depth completion, #8 mimic-P controls & mimic-VP)
    monodepth_cfg = planner_cfg("ablation_t1_miss_monodepth", "simpler", "iid16", missing_depth="target")
    monodepth_cfg["planner"]["depth_completion"] = "monocular"
    monodepth_cfg["planner"]["depth_completion_threshold"] = 0.3
    extra_specs.append(monodepth_cfg)

    mimicp_extra: list[str] = []
    mimicp_src = base_configs_dir / "g2_mimicp_t1.json"
    if mimicp_src.is_file():
        mimicp_extra = list(
            json.loads(mimicp_src.read_text(encoding="utf-8")).get("policy", {}).get("policy_extra_args", [])
        )

    for ctrl_name, iset in (("own", "default"), ("blank", "blank"), ("wrong", "wrong")):
        extra_specs.append(
            {
                "name": f"ablation_mimicp_ctrl_{ctrl_name}",
                "controller": "vla",
                "suite": "simpler",
                "layouts": "paper",
                "instruction_set": iset,
                "policy": {
                    "kind": "mimic",
                    "fast": True,
                    "mimic_execute": int(mimic_win["mimic_execute"]),
                    "mimic_action_steps": int(mimic_win["mimic_action_steps"]),
                    "policy_extra_args": list(mimicp_extra),
                },
                "gpu": 0,
                "workers": mimic_workers,
                "save_videos": False,
                "resume": True,
            }
        )

    extra_specs.append(
        {
            "name": "ablation_mimicp_vp_choice",
            "controller": "vla",
            "suite": "choice",
            "layouts": {"mode": "iid", "seed": 19, "episodes": 48},
            "policy": {
                "kind": "mimic",
                "fast": True,
                "sam_refresh_every": int(vlapl_win["sam_refresh_every"]),
                "mimic_execute": int(mimic_win["mimic_execute"]),
                "mimic_action_steps": int(mimic_win["mimic_action_steps"]),
                "mimic_visual_prompts": True,
                "policy_extra_args": list(mimicp_extra),
            },
            "gpu": 0,
            "workers": mimic_workers,
            "save_videos": False,
            "resume": True,
        }
    )

    # 4. Major research ablations (#1 online Planner->VLA escalation, #2 per-subtask T5, #3 rich ASM harsh_x2)
    def selector_cfg(
        name: str,
        suite: str,
        layouts: Any,
        *,
        depth: str = "none",
        missing_depth: str = "none",
        selector_file: str = "asm_rich_seen.json",
        escalate: bool = False,
        per_subtask: bool = False,
        vla_probe: bool = False,
        energy_lambda: float = 0.0,
        measure_energy: bool = False,
        ep_range: list[int] | None = None,
    ) -> dict[str, Any]:
        cfg_d: dict[str, Any] = {
            "name": name,
            "controller": "selector",
            "suite": suite,
            "layouts": layouts,
            "noise": {"depth": depth, "rgb": "none", "missing_depth": missing_depth, "seed": 0},
            "planner": dict(opt_planner),
            "policy": dict(opt_vlapl),
            "selector_path": str(models_dir / selector_file),
            "energy_lambda": float(energy_lambda),
            "escalate_on_failure": bool(escalate),
            "escalate_margin": 0.25,
            "per_subtask_routing": bool(per_subtask),
            "vla_confidence_probe": bool(vla_probe),
            "gpu": 0,
            "workers": 1 if measure_energy else workers,
            "save_videos": False,
            "measure_energy": bool(measure_energy),
            "resume": True,
        }
        if ep_range is not None:
            cfg_d["episode_range"] = ep_range
        return cfg_d

    extra_specs.extend(
        [
            selector_cfg("ablation_escalate_t1_harsh", "simpler", "iid16", depth="harsh", escalate=True),
            selector_cfg(
                "ablation_escalate_t3_harsh",
                "harder",
                {"mode": "iid", "seed": 17, "episodes": 48},
                depth="harsh",
                escalate=True,
            ),
            selector_cfg(
                "ablation_energy_escalate_t1_harsh",
                "simpler",
                "iid16",
                depth="harsh",
                escalate=True,
                measure_energy=True,
                ep_range=[0, 16],
            ),
            selector_cfg(
                "ablation_per_subtask_t5_harsh",
                "novel",
                {"mode": "iid", "seed": 18, "episodes": 48},
                depth="harsh",
                selector_file="asm_rich_t5.json",
                escalate=True,
                per_subtask=True,
            ),
            selector_cfg(
                "ablation_per_subtask_t5_miss",
                "novel",
                {"mode": "iid", "seed": 18, "episodes": 48},
                missing_depth="target",
                selector_file="asm_rich_t5.json",
                escalate=True,
                per_subtask=True,
            ),
            planner_cfg("ablation_vlmplan_t1_harsh_x2", "simpler", "iid16", depth="harsh_x2"),
        ]
    )

    for spec in extra_specs:
        write_cfg(f"{spec['name']}.json", spec)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run 64-ep Pareto optimization sweep and emit winning configs")
    parser.add_argument("--out-profile", type=Path, required=True)
    parser.add_argument("--out-configs-dir", type=Path, required=True)
    parser.add_argument("--base-configs-dir", type=Path, default=Path("experiments/paper/configs"))
    parser.add_argument("--models-dir", type=Path, default=Path("/data2/noah/paper_runs_fast/models"))
    parser.add_argument(
        "--vlapl-ckpt",
        type=str,
        default="/data2/noah/marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt",
    )
    parser.add_argument(
        "--selector-path",
        type=str,
        default="/data2/noah/paper_runs/models/asm_unified_seen.json",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mimic-workers", type=int, default=4)
    parser.add_argument("--max-drop-pp", type=float, default=1.0)
    args = parser.parse_args(argv)

    machine = MachineConfig.resolve()
    vlapl = run_vlapl_sweep(machine, vlapl_ckpt=args.vlapl_ckpt, workers=args.workers, max_drop_pp=args.max_drop_pp)
    planner = run_planner_sweep(machine, workers=args.workers, max_drop_pp=args.max_drop_pp)
    handoff = run_handoff_ab(
        machine,
        vlapl_ckpt=args.vlapl_ckpt,
        selector_path=args.selector_path,
        vlapl_win=vlapl["winner"]["params"],
        planner_win=planner["winner"]["params"],
        workers=args.workers,
        max_drop_pp=args.max_drop_pp,
    )
    mimic = run_mimic_sweep(machine, workers=args.mimic_workers, max_drop_pp=args.max_drop_pp)

    profile = {
        "max_drop_pp": args.max_drop_pp,
        "vlapl": vlapl,
        "planner": planner,
        "handoff": handoff,
        "mimic": mimic,
    }
    args.out_profile.parent.mkdir(parents=True, exist_ok=True)
    args.out_profile.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
    generate_optimized_configs(
        args.base_configs_dir,
        args.out_configs_dir,
        profile,
        models_dir=args.models_dir,
        vlapl_ckpt=args.vlapl_ckpt,
        workers=args.workers,
        mimic_workers=args.mimic_workers,
    )
    print(f"Saved winning profile -> {args.out_profile}")
    print(json.dumps({k: profile[k]["winner"] for k in ("vlapl", "planner", "handoff", "mimic")}, indent=2))


if __name__ == "__main__":
    main()
