"""Pre-registered scorer for Gap #1 (Unified Married System) and Gap #2 (mimic-video).

Can also validate `paper/data/verified_results.json` offline via `--check-verified`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VERIFIED_JSON = REPO_ROOT / "paper" / "data" / "verified_results.json"

T2_SETS = ("synonyms", "attributes", "order", "reasoning")


def _vpvla_analysis():
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from vpvla.analysis import (
        Run,
        bootstrap_interval,
        compare_arms,
        compare_runs,
        holm_report,
        offline_asm_eval,
    )
    from vpvla.controllers.selector import TwoModelASM

    return Run, bootstrap_interval, compare_arms, compare_runs, holm_report, offline_asm_eval, TwoModelASM


def _try_load(runs_dir: Path, name: str) -> Any | None:
    Run, *_ = _vpvla_analysis()
    p = runs_dir / name
    return Run.load(p) if (p / "episodes.jsonl").is_file() else None


def _score_energy_run(run: Any, null_run: Any | None, idle_watts: float | None) -> dict[str, Any]:
    _, bootstrap_interval, *_ = _vpvla_analysis()
    energies = [r.gpu_energy_joules for r in run.records if r.gpu_energy_joules is not None]
    if not energies:
        return {"episodes": len(run.records), "missing_energy": True}
    arr = np.array(energies, dtype=np.float64)
    sim_per_step: dict[str, float] = {}
    if null_run is not None:
        by_task: dict[str, list[float]] = {}
        for r in null_run.records:
            if r.gpu_energy_joules is not None and r.steps > 0:
                by_task.setdefault(r.task, []).append(r.gpu_energy_joules / r.steps)
        sim_per_step = {t: float(np.mean(v)) for t, v in by_task.items()}

    ctrl_arr = np.array(
        [
            (r.gpu_energy_joules or 0.0) - sim_per_step.get(r.task, 0.0) * r.steps
            for r in run.records
            if r.gpu_energy_joules is not None
        ],
        dtype=np.float64,
    )
    strata = np.array([r.task for r in run.records if r.gpu_energy_joules is not None])
    lo, hi = bootstrap_interval(ctrl_arr / 1000.0, strata, draws=2000, seed=0)
    return {
        "episodes": len(ctrl_arr),
        "success_pct": round(100.0 * run.success_rate(), 1),
        "total_gpu_kj": round(float(arr.mean()) / 1000.0, 2),
        "controller_gpu_kj": round(float(ctrl_arr.mean()) / 1000.0, 2),
        "controller_gpu_kj_ci": [round(lo, 2), round(hi, 2)],
        "mean_seconds": round(float(np.mean([r.wall_seconds for r in run.records])), 1),
        "idle_watts": round(float(idle_watts), 1) if idle_watts is not None else None,
    }


def score_gap1(runs_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Score Gap #1 (Unified Qwen3-VL vlmplan + VLA-PL + depth-aware ASM + NVML energy)."""
    _, _, compare_arms, _, holm_report, offline_asm_eval, TwoModelASM = _vpvla_analysis()
    out: dict[str, Any] = {"status": "incomplete", "cells": {}, "tests": {}, "energy": {}}
    seen_asm_path = models_dir / "asm_unified_seen.json"
    t5_asm_path = models_dir / "asm_unified_t5.json"
    if not seen_asm_path.is_file() or not t5_asm_path.is_file():
        out["missing"] = [p.name for p in (seen_asm_path, t5_asm_path) if not p.is_file()]
        return out

    asm_seen = TwoModelASM.load(seen_asm_path)
    asm_t5 = TwoModelASM.load(t5_asm_path)

    cells: list[tuple[str, str, str, Any, str]] = [
        ("T1_clean", "vlmplan_iid16_none", "vlapl_iid16", asm_seen, "index"),
        ("T1_harsh", "g1_vlmplan_t1_harsh", "vlapl_iid16", asm_seen, "index"),
        ("T1_miss", "g1_vlmplan_t1_miss", "vlapl_iid16", asm_seen, "index"),
        ("T3_clean", "vlmplan_harder_iid17_none", "vlapl_harder_iid17", asm_seen, "index"),
        ("T3_harsh", "g1_vlmplan_t3_harsh", "vlapl_harder_iid17", asm_seen, "index"),
        ("T5_clean", "vlmplan_novel_iid18_none", "vlapl_novel_iid18", asm_t5, "episode"),
    ]
    for s_name in T2_SETS:
        cells.append(
            (f"T2_{s_name}", f"vlmplan_words_{s_name}_paper_none", f"vlapl_words_{s_name}_paper", asm_seen, "episode")
        )

    scored_evals: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for label, p_name, v_name, asm, _unit in cells:
        pr, vr = _try_load(runs_dir, p_name), _try_load(runs_dir, v_name)
        if pr is None or vr is None:
            if pr is None:
                missing.append(p_name)
            if vr is None:
                missing.append(v_name)
            continue
        scored_evals[label] = offline_asm_eval(pr, vr, asm)
        out["cells"][label] = {
            "n": scored_evals[label]["n_episodes"],
            "vlmplan_pct": round(100.0 * scored_evals[label]["planner_rate"], 1),
            "vlapl_pct": round(100.0 * scored_evals[label]["policy_rate"], 1),
            "married_asm_pct": round(100.0 * scored_evals[label]["asm_rate"], 1),
            "oracle_pct": round(100.0 * scored_evals[label]["oracle_rate"], 1),
            "planner_share_pct": round(100.0 * scored_evals[label]["planner_share"], 1),
        }

    planned = []
    if "T1_harsh" in scored_evals and "T1_miss" in scored_evals:
        asm_u1 = {
            **{(f"h:{k[0]}", k[1]): v for k, v in scored_evals["T1_harsh"]["outcomes"]["asm"].items()},
            **{(f"m:{k[0]}", k[1]): v for k, v in scored_evals["T1_miss"]["outcomes"]["asm"].items()},
        }
        plan_u1 = {
            **{(f"h:{k[0]}", k[1]): v for k, v in scored_evals["T1_harsh"]["outcomes"]["planner"].items()},
            **{(f"m:{k[0]}", k[1]): v for k, v in scored_evals["T1_miss"]["outcomes"]["planner"].items()},
        }
        planned.append(compare_arms(asm_u1, plan_u1, label="U1_married_vs_vlmplan_degraded", unit_mode="index"))

    if "T5_clean" in scored_evals:
        planned.append(
            compare_arms(
                scored_evals["T5_clean"]["outcomes"]["asm"],
                scored_evals["T5_clean"]["outcomes"]["policy"],
                label="U2_married_vs_vlapl_T5",
                unit_mode="episode",
            )
        )

    if all(k in scored_evals for k in ("T1_harsh", "T1_miss", "T5_clean")):
        asm_u3 = {
            **{(f"h:{k[0]}", k[1]): v for k, v in scored_evals["T1_harsh"]["outcomes"]["asm"].items()},
            **{(f"m:{k[0]}", k[1]): v for k, v in scored_evals["T1_miss"]["outcomes"]["asm"].items()},
            **{(f"t5:{k[0]}", k[1]): v for k, v in scored_evals["T5_clean"]["outcomes"]["asm"].items()},
        }
        vla_u3 = {
            **{(f"h:{k[0]}", k[1]): v for k, v in scored_evals["T1_harsh"]["outcomes"]["policy"].items()},
            **{(f"m:{k[0]}", k[1]): v for k, v in scored_evals["T1_miss"]["outcomes"]["policy"].items()},
            **{(f"t5:{k[0]}", k[1]): v for k, v in scored_evals["T5_clean"]["outcomes"]["policy"].items()},
        }
        planned.append(compare_arms(asm_u3, vla_u3, label="U3_married_vs_vlapl_degraded_plus_T5", unit_mode="episode"))

    if planned:
        flags, lines = holm_report(planned, alpha=0.05)
        for cmp_obj, sig, text in zip(planned, flags, lines, strict=True):
            out["tests"][cmp_obj.label] = {
                "diff_pp": round(100.0 * cmp_obj.diff, 1),
                "ci_pp": [round(100.0 * cmp_obj.ci_low, 1), round(100.0 * cmp_obj.ci_high, 1)],
                "p_value": cmp_obj.p_value,
                "significant": sig,
                "summary": text,
            }

    cl = _try_load(runs_dir, "g1_closed_loop_married_t1_harsh")
    if cl is not None:
        out["closed_loop_t1_harsh_pct"] = round(100.0 * cl.success_rate(), 1)

    idle_path = runs_dir / "idle_power.json"
    idle_w = json.loads(idle_path.read_text(encoding="utf-8")).get("watts") if idle_path.is_file() else None
    null_r = _try_load(runs_dir, "g1_energy_null_t1")
    for ename in (
        "g1_energy_vlmplan_t1_clean",
        "g1_energy_vlapl_t1_clean",
        "g1_energy_married_t1_clean",
        "g1_energy_married_t1_harsh",
    ):
        er = _try_load(runs_dir, ename)
        if er is not None:
            out["energy"][ename] = _score_energy_run(er, null_r, idle_w)

    out["missing"] = missing
    out["status"] = "complete" if not missing else "partial"
    return out


def score_gap2(runs_dir: Path) -> dict[str, Any]:
    """Score Gap #2 (mimic-video baseline vs fine-tuned mimic-P + choice_scenes + ASM)."""
    _, _, _, compare_runs, holm_report, *_ = _vpvla_analysis()
    out: dict[str, Any] = {"status": "incomplete", "runs": {}, "tests": {}, "missing": []}
    names = ("g2_mimic0_t1", "g2_mimic0_choice", "g2_mimicp_t1", "g2_mimicp_choice", "g2_closed_loop_mimic_asm_t1_harsh")
    loaded: dict[str, Any] = {}
    for n in names:
        r = _try_load(runs_dir, n)
        if r is None:
            out["missing"].append(n)
        else:
            loaded[n] = r
            out["runs"][n] = {
                "episodes": len(r.records),
                "success_pct": round(100.0 * r.success_rate(), 1),
                "per_task": {t: round(100.0 * rate, 1) for t, (_, _, rate) in r.per_task_rates().items()},
            }

    planned = []
    if "g2_mimicp_t1" in loaded and "g2_mimic0_t1" in loaded:
        planned.append(compare_runs(loaded["g2_mimicp_t1"], loaded["g2_mimic0_t1"], label="M1_mimicp_vs_mimic0_T1"))
    if "g2_closed_loop_mimic_asm_t1_harsh" in loaded and "g2_mimicp_t1" in loaded:
        planned.append(
            compare_runs(
                loaded["g2_closed_loop_mimic_asm_t1_harsh"],
                loaded["g2_mimicp_t1"],
                label="M2_mimic_asm_vs_mimicp_T1_harsh",
                unit_mode="index",
            )
        )
    if planned:
        flags, lines = holm_report(planned, alpha=0.05)
        for c, sig, line in zip(planned, flags, lines, strict=True):
            out["tests"][c.label] = {
                "diff_pp": round(100.0 * c.diff, 1),
                "p_value": c.p_value,
                "significant": sig,
                "summary": line,
            }
    out["status"] = "complete" if not out["missing"] else ("partial" if loaded else "incomplete")
    return out


def validate_verified_json(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    required_sections = (
        "marriage_study",
        "instruction_study",
        "vlm_plan_study",
        "depth_sweep",
        "missing_depth",
        "camera_noise",
        "vlm_router",
        "harder_system",
        "energy_study",
        "vlmplan_clean_t1_t5",
        "mimic_video_baseline",
        "pending_gap1",
        "pending_gap2",
    )
    missing = [k for k in required_sections if k not in data]
    if missing:
        raise SystemExit(f"verified_results.json missing keys: {', '.join(missing)}")
    m = data["marriage_study"]["table"]["VLA-PL"]
    assert m["T1"] == 81.0 and m["T2"] == 82.0 and m["T3"] == 58.8 and m["T5"] == 27.9
    inst = data["instruction_study"]["rates"]["VLA-PL"]
    assert inst["trained"] == 87.5 and inst["new"] == 89.6 and inst["all"] == 88.5
    en = data["energy_study"]
    assert en["clean"]["asm"]["saving_vs_vla_pct"] == 89.9
    print(f"OK: verified_results.json validated ({len(required_sections)} sections, zero inconsistencies)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Score Gap #1 and Gap #2 paper runs or validate verified_results.json")
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--merge-into", type=Path, default=None)
    p.add_argument("--check-verified", action="store_true")
    p.add_argument("--verified-json", type=Path, default=DEFAULT_VERIFIED_JSON)
    args = p.parse_args(argv)

    if args.check_verified:
        validate_verified_json(args.verified_json)
        return

    if args.runs_dir is None:
        p.print_help()
        sys.exit(2)

    models_dir = args.models_dir or (args.runs_dir / "models")
    report = {"pending_gap1": score_gap1(args.runs_dir, models_dir), "pending_gap2": score_gap2(args.runs_dir)}
    print(json.dumps(report, indent=2))
    if args.merge_into is not None:
        base = json.loads(args.merge_into.read_text(encoding="utf-8"))
        base.update(report)
        args.merge_into.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
