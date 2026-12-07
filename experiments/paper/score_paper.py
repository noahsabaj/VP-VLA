"""Pre-registered scorer for Gap #1 (Unified Married System) and Gap #2 (mimic-video), and the scorer of the
final tests of 2026-11-27/28 (`--final-runs-dir`), which are exploratory: they came after the scope freeze.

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
        cluster_bootstrap_interval,
        compare_arms,
        compare_runs,
        holm_report,
        offline_asm_eval,
    )
    from vpvla.controllers.selector import TwoModelASM

    return (
        Run,
        bootstrap_interval,
        cluster_bootstrap_interval,
        compare_arms,
        compare_runs,
        holm_report,
        offline_asm_eval,
        TwoModelASM,
    )


def _try_load(runs_dir: Path, name: str) -> Any | None:
    Run, *_ = _vpvla_analysis()
    p = runs_dir / name
    return Run.load(p) if (p / "episodes.jsonl").is_file() else None


def _sim_joules_per_step(null_run: Any | None) -> dict[str, float]:
    """The simulator's own GPU energy for one step of each task, from the run with no controller."""
    by_task: dict[str, list[float]] = {}
    if null_run is not None:
        for r in null_run.records:
            if r.gpu_energy_joules is not None and r.steps > 0:
                by_task.setdefault(r.task, []).append(r.gpu_energy_joules / r.steps)
    return {t: float(np.mean(v)) for t, v in by_task.items()}


def _controller_joules(run: Any, sim_per_step: dict[str, float]) -> dict[tuple[str, int], float]:
    """Each episode's GPU energy without the simulator's part, for the episodes that have a measurement."""
    return {
        (r.task, r.episode_id): r.gpu_energy_joules - sim_per_step.get(r.task, 0.0) * r.steps
        for r in run.records
        if r.gpu_energy_joules is not None
    }


def _selector_choices(run: Any) -> list[str]:
    """The selector's first choice in each episode ("planner" or "vla"); empty for a run with no selector."""
    picks = [r.controller.get("selector") for r in run.records]
    return [str(p["choice"]) for p in picks if isinstance(p, dict) and "choice" in p]


def _planner_share_pct(run: Any) -> float | None:
    choices = _selector_choices(run)
    return round(100.0 * float(np.mean([c == "planner" for c in choices])), 1) if choices else None


def _score_energy_run(run: Any, null_run: Any | None, idle_watts: float | None) -> dict[str, Any]:
    _, _, cluster_bootstrap_interval, *_ = _vpvla_analysis()
    energies = [r.gpu_energy_joules for r in run.records if r.gpu_energy_joules is not None]
    if not energies:
        return {"episodes": len(run.records), "missing_energy": True}
    arr = np.array(energies, dtype=np.float64)
    ctrl_arr = np.array(list(_controller_joules(run, _sim_joules_per_step(null_run)).values()), dtype=np.float64)
    units = np.array([str(r.episode_id) for r in run.records if r.gpu_energy_joules is not None])
    lo, hi = cluster_bootstrap_interval(ctrl_arr / 1000.0, units, draws=10000, seed=0)
    out = {
        "episodes": len(ctrl_arr),
        "success_pct": round(100.0 * run.success_rate(), 1),
        "total_gpu_kj": round(float(arr.mean()) / 1000.0, 2),
        "controller_gpu_kj": round(float(ctrl_arr.mean()) / 1000.0, 2),
        "controller_gpu_kj_ci": [round(lo, 2), round(hi, 2)],
        "mean_seconds": round(float(np.mean([r.wall_seconds for r in run.records])), 1),
        "idle_watts": round(float(idle_watts), 1) if idle_watts is not None else None,
    }
    share = _planner_share_pct(run)
    if share is not None:
        out["planner_share_pct"] = share
    audit = run.path / "solo_audit.json"
    if audit.is_file():
        out["solo_verified"] = bool(json.loads(audit.read_text(encoding="utf-8")).get("solo"))
    return out


def _energy_test(new_run: Any, base_run: Any, sim_per_step: dict[str, float], label: str) -> dict[str, Any]:
    """Paired difference of the controller's GPU energy (new - base) by episode index, exact on whole joules."""
    _, _, _, compare_arms, *_ = _vpvla_analysis()
    new_j = {k: float(round(v)) for k, v in _controller_joules(new_run, sim_per_step).items()}
    base_j = {k: float(round(v)) for k, v in _controller_joules(base_run, sim_per_step).items()}
    c = compare_arms(new_j, base_j, label=label, unit_mode="index")
    return {
        "new_kj": round(c.new_rate / 1000.0, 2),
        "base_kj": round(c.base_rate / 1000.0, 2),
        "diff_kj": round(c.diff / 1000.0, 2),
        "ci_kj": [round(c.ci_low / 1000.0, 2), round(c.ci_high / 1000.0, 2)],
        "episodes": c.n_episodes,
        "units": c.n_units,
        "lower": c.units_down,
        "higher": c.units_up,
        "p_value": c.p_value,
    }


def score_gap1(runs_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Score Gap #1 (Unified Qwen3-VL vlmplan + VLA-PL + depth-aware ASM + NVML energy)."""
    _, _, cluster_bootstrap_interval, compare_arms, _, _, offline_asm_eval, TwoModelASM = _vpvla_analysis()
    out: dict[str, Any] = {"status": "incomplete", "cells": {}, "tests": {}, "secondary": {}, "energy": {}}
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
        # Sensitivity check: cluster T1 harsh + T1 miss by episode index (100 units) + T5 by episode (384 units)
        from vpvla.analysis.stats import sign_flip, unit_sums

        u3_keys = sorted(set(asm_u3) & set(vla_u3))
        u3_d = np.array([asm_u3[k] - vla_u3[k] for k in u3_keys], dtype=np.float64)
        u3_units = np.array([f"t1:{k[1]}" if not k[0].startswith("t5:") else f"t5:{k[0]}:{k[1]}" for k in u3_keys])
        u3_lo, u3_hi = cluster_bootstrap_interval(u3_d, u3_units, draws=10000, seed=0)
        u3_per = unit_sums(u3_d, u3_units)
        out["secondary"]["U3_clustered_484_units"] = {
            "diff_pp": round(100.0 * float(u3_d.mean()), 1),
            "ci_pp": [round(100.0 * u3_lo, 1), round(100.0 * u3_hi, 1)],
            "episodes": len(u3_keys),
            "units": len(u3_per),
            "up": int((u3_per > 0).sum()),
            "down": int((u3_per < 0).sum()),
            "p_value": sign_flip(u3_per, scale=1),
        }

    t2_cells = [scored_evals.get(f"T2_{s_name}") for s_name in T2_SETS]
    if all(c is not None for c in t2_cells):
        n_t2 = sum(c["n_episodes"] for c in t2_cells)
        out["cells"]["T2"] = {"n": n_t2} | {
            name: round(100.0 * sum(c[key] * c["n_episodes"] for c in t2_cells) / n_t2, 1)
            for name, key in (
                ("vlmplan_pct", "planner_rate"),
                ("vlapl_pct", "policy_rate"),
                ("married_asm_pct", "asm_rate"),
                ("oracle_pct", "oracle_rate"),
                ("planner_share_pct", "planner_share"),
            )
        }

    cl = _try_load(runs_dir, "g1_closed_loop_married_t1_harsh")
    if cl is not None:
        out["closed_loop_t1_harsh_pct"] = round(100.0 * cl.success_rate(), 1)
        out["closed_loop_t1_harsh_planner_share_pct"] = _planner_share_pct(cl)

    idle_path = runs_dir / "idle_power.json"
    idle_w = json.loads(idle_path.read_text(encoding="utf-8")).get("watts") if idle_path.is_file() else None
    null_r = _try_load(runs_dir, "g1_energy_null_t1")
    energy_runs: dict[str, Any] = {}
    for ename in (
        "g1_energy_vlmplan_t1_clean",
        "g1_energy_vlapl_t1_clean",
        "g1_energy_married_t1_clean",
        "g1_energy_married_t1_harsh",
    ):
        er = _try_load(runs_dir, ename)
        if er is not None:
            energy_runs[ename] = er
            out["energy"][ename] = _score_energy_run(er, null_r, idle_w)

    # U4: the married system uses less controller energy than VLA-PL alone, with clean depth and with harsh depth.
    # VLA-PL has no depth input, so its one run (clean) is the base of the two parts; U4's p is the larger of the two.
    u4_parts: dict[str, dict[str, Any]] = {}
    vlapl_energy = energy_runs.get("g1_energy_vlapl_t1_clean")
    for depth in ("clean", "harsh"):
        married = energy_runs.get(f"g1_energy_married_t1_{depth}")
        if married is not None and vlapl_energy is not None:
            u4_parts[depth] = _energy_test(
                married, vlapl_energy, _sim_joules_per_step(null_r), f"U4_married_{depth}_vs_vlapl_energy"
            )

    p_values = [c.p_value for c in planned]
    if len(u4_parts) == 2:
        p_values.append(max(part["p_value"] for part in u4_parts.values()))
    if p_values:
        from vpvla.analysis.stats import holm

        flags = holm(p_values, alpha=0.05)
        for cmp_obj, sig in zip(planned, flags, strict=False):
            out["tests"][cmp_obj.label] = {
                "diff_pp": round(100.0 * cmp_obj.diff, 1),
                "ci_pp": [round(100.0 * cmp_obj.ci_low, 1), round(100.0 * cmp_obj.ci_high, 1)],
                "up": cmp_obj.units_up,
                "down": cmp_obj.units_down,
                "p_value": cmp_obj.p_value,
                "significant": sig,
            }
        if len(u4_parts) == 2:
            out["tests"]["U4_married_vs_vlapl_energy"] = {
                **u4_parts,
                "p_value": p_values[-1],
                "significant": flags[-1],
            }

    out["missing"] = missing
    out["status"] = "complete" if not missing else "partial"
    return out


def _choice_metrics(run: Any) -> dict[str, Any]:
    """Trained/new pairing rates, following score, and wrong-target rate on choice_scenes."""
    by_task: dict[str, dict[int, Any]] = {}
    for r in run.records:
        by_task.setdefault(r.task, {})[r.episode_id] = r
    trained_tasks = ("ChoiceSpoonOnTowel-v0", "ChoiceCarrotOnPlate-v0")
    new_tasks = ("ChoiceSpoonOnPlate-v0", "ChoiceCarrotOnTowel-v0")
    if not all(t in by_task for t in (*trained_tasks, *new_tasks)):
        return {}
    tr_recs = [r for t in trained_tasks for r in by_task[t].values()]
    nw_recs = [r for t in new_tasks for r in by_task[t].values()]
    spoon_ids = sorted(set(by_task["ChoiceSpoonOnTowel-v0"]) & set(by_task["ChoiceSpoonOnPlate-v0"]))
    carrot_ids = sorted(set(by_task["ChoiceCarrotOnPlate-v0"]) & set(by_task["ChoiceCarrotOnTowel-v0"]))
    follow_ok = sum(
        int(by_task["ChoiceSpoonOnTowel-v0"][e].success and by_task["ChoiceSpoonOnPlate-v0"][e].success)
        for e in spoon_ids
    ) + sum(
        int(by_task["ChoiceCarrotOnPlate-v0"][e].success and by_task["ChoiceCarrotOnTowel-v0"][e].success)
        for e in carrot_ids
    )
    follow_n = len(spoon_ids) + len(carrot_ids)
    wrong_new = sum(
        int(bool((r.episode_stats or {}).get("spoon_on_towel"))) for r in by_task["ChoiceSpoonOnPlate-v0"].values()
    ) + sum(
        int(bool((r.episode_stats or {}).get("carrot_on_plate"))) for r in by_task["ChoiceCarrotOnTowel-v0"].values()
    )
    return {
        "trained_pct": round(100.0 * float(np.mean([r.success for r in tr_recs])), 1),
        "unseen_pct": round(100.0 * float(np.mean([r.success for r in nw_recs])), 1),
        "following_score": round(100.0 * follow_ok / follow_n, 1) if follow_n else None,
        "wrong_target_pct": round(100.0 * wrong_new / len(nw_recs), 1) if nw_recs else None,
        "wrong_target_count": wrong_new,
    }


def score_gap2(runs_dir: Path) -> dict[str, Any]:
    """Score Gap #2 (mimic-video baseline vs fine-tuned mimic-P + choice_scenes + ASM)."""
    _, _, _, _, compare_runs, holm_report, *_ = _vpvla_analysis()
    out: dict[str, Any] = {"status": "incomplete", "runs": {}, "tests": {}, "missing": []}
    names = ("g2_mimic0_t1", "g2_mimic0_choice", "g2_mimicp_t1", "g2_mimicp_choice", "g2_closed_loop_mimic_asm_t1_harsh")
    loaded: dict[str, Any] = {}
    for n in names:
        r = _try_load(runs_dir, n)
        if r is None:
            out["missing"].append(n)
        else:
            loaded[n] = r
            entry: dict[str, Any] = {
                "episodes": len(r.records),
                "success_pct": round(100.0 * r.success_rate(), 1),
                "per_task": {t: round(100.0 * rate, 1) for t, (_, _, rate) in r.per_task_rates().items()},
            }
            if n.endswith("_choice"):
                entry.update(_choice_metrics(r))
            out["runs"][n] = entry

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
    # mimic-P, the planner-taught mimic-video: what its two training attempts gave (neither reached a full eval).
    halted = sorted(p for p in runs_dir.glob("g2_mimicp_iid11_BROKEN*") if (p / "episodes.jsonl").is_file())
    if halted:
        Run, *_ = _vpvla_analysis()
        v1 = Run.load(halted[0])
        out["mimicp_v1_halted"] = {
            "run": halted[0].name,
            "episodes": len(v1.records),
            "successes": sum(1 for r in v1.records if r.success),
            "success_pct": round(100.0 * v1.success_rate(), 1),
        }
    smoke_path = runs_dir / "mimic_p_v2_smoke" / "smoke_report.json"
    if smoke_path.is_file():
        smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
        out["mimicp_v2_smoke_gate"] = {
            "episodes": smoke["mimic0_ref"]["episodes"],
            "mimic0_pct": round(100.0 * smoke["mimic0_ref"]["overall_sr"], 1),
            "threshold_pct": round(100.0 * smoke["decision"]["threshold_sr"], 1),
            "checkpoints_pct": {c["name"]: round(100.0 * c["overall_sr"], 1) for c in smoke["candidates"]},
            "passed": bool(smoke["decision"]["passed"]),
        }

    out["status"] = "complete" if not out["missing"] else ("partial" if loaded else "incomplete")
    return out


FINAL_RUNS = (
    "ablation_t1_miss_monodepth",
    "ablation_vlmplan_t1_harsh_x2",
    "ablation_escalate_t1_harsh",
    "ablation_escalate_t3_harsh",
    "ablation_per_subtask_t5_harsh",
    "ablation_per_subtask_t5_miss",
    "g2_mimic0_iid11",
    "g2_closed_loop_mimic0_asm_t1_harsh",
)
# The planner alone on T5, ablation_vlmplan_t5_harsh and ablation_vlmplan_t5_miss: scored when their runs are there.
T5_DEPTHS = ("harsh", "miss")


def _run_summary(run: Any) -> dict[str, Any]:
    _, bootstrap_interval, *_ = _vpvla_analysis()
    y = np.array([float(r.success) for r in run.records], dtype=np.float64)
    lo, hi = bootstrap_interval(y, np.array([r.task for r in run.records]), draws=10000, seed=0)
    out: dict[str, Any] = {
        "episodes": len(run.records),
        "success_pct": round(100.0 * float(y.mean()), 1),
        "ci_pct": [round(100.0 * lo, 1), round(100.0 * hi, 1)],
        "mean_seconds": round(float(np.mean([r.wall_seconds for r in run.records])), 1),
    }
    share = _planner_share_pct(run)
    if share is not None:
        out["planner_share_pct"] = share
        out["escalated_episodes"] = sum(1 for r in run.records if r.controller.get("escalated"))
    return out


def _comparison(c: Any) -> dict[str, Any]:
    return {
        "new_pct": round(100.0 * c.new_rate, 1),
        "base_pct": round(100.0 * c.base_rate, 1),
        "diff_pp": round(100.0 * c.diff, 1),
        "ci_pp": [round(100.0 * c.ci_low, 1), round(100.0 * c.ci_high, 1)],
        "episodes": c.n_episodes,
        "units": c.n_units,
        "up": c.units_up,
        "down": c.units_down,
        "p_value": c.p_value,
    }


def score_final_tests(final_dir: Path, base_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Score the final tests (exploratory: not pre-registered, run after the scope freeze of 2026-11-22).

    `final_dir` has the runs of FINAL_RUNS, `base_dir` the Gap #1 and Gap #2 runs that they are compared with, and
    `models_dir` the ASMs (unified, rich and mimic-0). The tests are exact paired sign-flip tests with no correction
    for their number.
    """
    _, _, _, compare_arms, _, _, offline_asm_eval, TwoModelASM = _vpvla_analysis()
    out: dict[str, Any] = {"status": "incomplete", "runs": {}, "offline": {}, "tests": {}, "missing": []}

    def load(root: Path, name: str) -> Any | None:
        run = _try_load(root, name)
        if run is None:
            out["missing"].append(name)
        return run

    def outcomes(run: Any) -> dict[tuple[str, int], float]:
        return {k: float(r.success) for k, r in run.by_key.items()}

    final = {name: load(final_dir, name) for name in FINAL_RUNS}
    for name, run in final.items():
        if run is not None:
            out["runs"][name] = _run_summary(run)

    base_names = (
        "vlmplan_iid16_none",
        "g1_vlmplan_t1_harsh",
        "g1_vlmplan_t1_miss",
        "g1_vlmplan_t3_harsh",
        "vlapl_iid16",
        "vlapl_harder_iid17",
        "vlapl_novel_iid18",
        "g1_closed_loop_married_t1_harsh",
        "g2_mimic0_t1",
        "pseed31_iid16_harsh",
    )
    base = {name: load(base_dir, name) for name in base_names}
    asms = {}
    for key, filename in (("unified", "asm_unified_seen"), ("rich", "asm_rich_seen"), ("mimic0", "asm_mimic0_seen")):
        path = models_dir / f"{filename}.json"
        if path.is_file():
            asms[key] = TwoModelASM.load(path)
        else:
            out["missing"].append(path.name)

    def test(label: str, new: Any, old: Any, unit_mode: str = "index") -> None:
        """One paired test; `new` and `old` are runs or outcome dicts, skipped if one of them is not there."""
        if new is None or old is None:
            return
        new_out = new if isinstance(new, dict) else outcomes(new)
        old_out = old if isinstance(old, dict) else outcomes(old)
        out["tests"][label] = _comparison(compare_arms(new_out, old_out, label=label, unit_mode=unit_mode))

    # The unified ASM and the ASM with more depth features (rich), offline on T1 with the Gap #1 runs.
    vlapl_t1 = base["vlapl_iid16"]
    t1_planner_runs = (
        ("T1_clean", base["vlmplan_iid16_none"]),
        ("T1_harsh", base["g1_vlmplan_t1_harsh"]),
        ("T1_harsh_x2", final["ablation_vlmplan_t1_harsh_x2"]),
        ("T1_miss", base["g1_vlmplan_t1_miss"]),
    )
    unified_out: dict[str, dict[tuple[str, int], float]] = {}
    for label, planner_run in t1_planner_runs:
        if planner_run is None or vlapl_t1 is None or "unified" not in asms or "rich" not in asms:
            continue
        std = offline_asm_eval(planner_run, vlapl_t1, asms["unified"])
        rich = offline_asm_eval(planner_run, vlapl_t1, asms["rich"])
        unified_out[label] = std["outcomes"]["asm"]
        out["offline"][label] = {
            "n": std["n_episodes"],
            "vlmplan_pct": round(100.0 * std["planner_rate"], 1),
            "vlapl_pct": round(100.0 * std["policy_rate"], 1),
            "unified_asm_pct": round(100.0 * std["asm_rate"], 1),
            "rich_asm_pct": round(100.0 * rich["asm_rate"], 1),
            "oracle_pct": round(100.0 * std["oracle_rate"], 1),
            "unified_planner_share_pct": round(100.0 * std["planner_share"], 1),
            "rich_planner_share_pct": round(100.0 * rich["planner_share"], 1),
        }
        test(f"rich_asm_vs_unified_asm_{label}", rich["outcomes"]["asm"], std["outcomes"]["asm"])

    # The planner with mimic-0 as its second policy, offline on T1 (the planner's runs are the Gap #1 runs).
    mimic0_t1 = base["g2_mimic0_t1"]
    for label, planner_run in t1_planner_runs:
        if label == "T1_harsh_x2" or planner_run is None or mimic0_t1 is None or "mimic0" not in asms:
            continue
        res = offline_asm_eval(planner_run, mimic0_t1, asms["mimic0"])
        out["offline"][f"mimic0_{label}"] = {
            "n": res["n_episodes"],
            "vlmplan_pct": round(100.0 * res["planner_rate"], 1),
            "mimic0_pct": round(100.0 * res["policy_rate"], 1),
            "asm_pct": round(100.0 * res["asm_rate"], 1),
            "oracle_pct": round(100.0 * res["oracle_rate"], 1),
            "planner_share_pct": round(100.0 * res["planner_share"], 1),
        }
        test(f"mimic0_asm_vs_vlmplan_{label}", res["outcomes"]["asm"], res["outcomes"]["planner"])
        test(f"mimic0_asm_vs_mimic0_{label}", res["outcomes"]["asm"], res["outcomes"]["policy"])

    # The closed-loop runs and the ablations against the runs that they change.
    closed_mimic0 = final["g2_closed_loop_mimic0_asm_t1_harsh"]
    test("closed_loop_mimic0_asm_vs_mimic0_T1_harsh", closed_mimic0, mimic0_t1)
    test("closed_loop_mimic0_asm_vs_rule_planner_T1_harsh", closed_mimic0, base["pseed31_iid16_harsh"])

    monodepth = final["ablation_t1_miss_monodepth"]
    test("monodepth_vs_vlmplan_T1_miss", monodepth, base["g1_vlmplan_t1_miss"])
    test("monodepth_vs_unified_asm_T1_miss", monodepth, unified_out.get("T1_miss"))
    test("monodepth_vs_vlapl_T1", monodepth, vlapl_t1)

    escalate_t1 = final["ablation_escalate_t1_harsh"]
    test("escalate_vs_closed_loop_unified_T1_harsh", escalate_t1, base["g1_closed_loop_married_t1_harsh"])
    test("escalate_vs_vlapl_T1_harsh", escalate_t1, vlapl_t1)

    escalate_t3, planner_t3, vlapl_t3 = (
        final["ablation_escalate_t3_harsh"],
        base["g1_vlmplan_t3_harsh"],
        base["vlapl_harder_iid17"],
    )
    if planner_t3 is not None and vlapl_t3 is not None and "unified" in asms:
        unified_t3 = offline_asm_eval(planner_t3, vlapl_t3, asms["unified"])["outcomes"]["asm"]
        test("escalate_vs_unified_asm_T3_harsh", escalate_t3, unified_t3)
    test("escalate_vs_vlapl_T3_harsh", escalate_t3, vlapl_t3)

    vlapl_t5 = base["vlapl_novel_iid18"]
    test("per_subtask_harsh_vs_vlapl_T5", final["ablation_per_subtask_t5_harsh"], vlapl_t5, unit_mode="episode")
    test("per_subtask_miss_vs_vlapl_T5", final["ablation_per_subtask_t5_miss"], vlapl_t5, unit_mode="episode")

    # The planner alone on T5 with harsh and with missing depth (Phase C of run_final_tests_yilab.sh). Until these two
    # runs are made they are listed in "not_run", and VLA-PL (no depth input) is the one base of the per-subtask runs.
    asm_t5 = None
    for depth in T5_DEPTHS:
        name = f"ablation_vlmplan_t5_{depth}"
        planner_t5 = _try_load(final_dir, name)
        if planner_t5 is None:
            out.setdefault("not_run", []).append(name)
            continue
        out["runs"][name] = _run_summary(planner_t5)
        per_subtask = final[f"ablation_per_subtask_t5_{depth}"]
        test(f"per_subtask_{depth}_vs_vlmplan_T5", per_subtask, planner_t5, unit_mode="episode")
        asm_t5_path = models_dir / "asm_unified_t5.json"
        if asm_t5 is None and asm_t5_path.is_file():
            asm_t5 = TwoModelASM.load(asm_t5_path)
        if asm_t5 is None:
            if asm_t5_path.name not in out["missing"]:
                out["missing"].append(asm_t5_path.name)
            continue
        if vlapl_t5 is None:
            continue
        res = offline_asm_eval(planner_t5, vlapl_t5, asm_t5)
        out["offline"][f"T5_{depth}"] = {
            "n": res["n_episodes"],
            "vlmplan_pct": round(100.0 * res["planner_rate"], 1),
            "vlapl_pct": round(100.0 * res["policy_rate"], 1),
            "unified_asm_pct": round(100.0 * res["asm_rate"], 1),
            "oracle_pct": round(100.0 * res["oracle_rate"], 1),
            "unified_planner_share_pct": round(100.0 * res["planner_share"], 1),
        }
        test(f"unified_asm_vs_vlmplan_T5_{depth}", res["outcomes"]["asm"], res["outcomes"]["planner"], "episode")
        test(f"unified_asm_vs_vlapl_T5_{depth}", res["outcomes"]["asm"], res["outcomes"]["policy"], "episode")
        test(f"per_subtask_{depth}_vs_unified_asm_T5", per_subtask, res["outcomes"]["asm"], unit_mode="episode")

    out["status"] = "complete" if not out["missing"] else "partial"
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
        "final_tests",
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
    g1_energy = data["pending_gap1"]["energy"]
    assert g1_energy["g1_energy_vlapl_t1_clean"]["controller_gpu_kj"] == 8.79
    assert data["pending_gap1"]["tests"]["U4_married_vs_vlapl_energy"]["significant"] is True
    assert set(data["final_tests"]["runs"]) >= set(FINAL_RUNS)
    print(f"OK: verified_results.json validated ({len(required_sections)} sections, zero inconsistencies)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Score Gap #1 and Gap #2 paper runs or validate verified_results.json")
    p.add_argument("--runs-dir", type=Path, default=None)
    p.add_argument("--models-dir", type=Path, default=None)
    p.add_argument("--final-runs-dir", type=Path, default=None, help="also score the final tests in this folder")
    p.add_argument("--out", type=Path, default=None, help="write the report to this file as well as to stdout")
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
    if args.final_runs_dir is not None:
        report["final_tests"] = score_final_tests(args.final_runs_dir, args.runs_dir, args.final_runs_dir / "models")
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.merge_into is not None:
        base = json.loads(args.merge_into.read_text(encoding="utf-8"))
        base.update(report)
        args.merge_into.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
