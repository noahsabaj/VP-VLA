"""Pre-registered scorer for Gap #1 (Unified Married System), Gap #2 (mimic-video), and exploratory final tests.

Also validates `paper/data/verified_results.json` offline via `--check-verified`.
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
T5_DEPTHS = ("harsh", "miss")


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
    """Simulator GPU energy per step for each task from the null-controller run."""
    by_task: dict[str, list[float]] = {}
    if null_run is not None:
        for r in null_run.records:
            if r.gpu_energy_joules is not None and r.steps > 0:
                by_task.setdefault(r.task, []).append(r.gpu_energy_joules / r.steps)
    return {t: float(np.mean(v)) for t, v in by_task.items()}


def _controller_joules(run: Any, sim_per_step: dict[str, float]) -> dict[tuple[str, int], float]:
    missing = {r.task for r in run.records} - sim_per_step.keys()
    if missing:
        raise ValueError(f"Missing simulator energy measurements for {sorted(missing)}")
    if any(r.gpu_energy_joules is None or not np.isfinite(r.gpu_energy_joules) for r in run.records):
        raise ValueError(f"Incomplete GPU energy readings in {run.name}")
    return {(r.task, r.episode_id): r.gpu_energy_joules - sim_per_step[r.task] * r.steps for r in run.records}


def _planner_share_pct(run: Any) -> float | None:
    choices = [
        str(p["choice"]) for r in run.records if isinstance(p := r.controller.get("selector"), dict) and "choice" in p
    ]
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
    out: dict[str, Any] = {
        "episodes": len(ctrl_arr),
        "success_pct": round(100.0 * run.success_rate(), 1),
        "total_gpu_kj": round(float(arr.mean()) / 1000.0, 2),
        "controller_gpu_kj": round(float(ctrl_arr.mean()) / 1000.0, 2),
        "controller_gpu_kj_ci": [round(lo, 2), round(hi, 2)],
        "mean_seconds": round(float(np.mean([r.wall_seconds for r in run.records])), 1),
        "idle_watts": round(float(idle_watts), 1) if idle_watts is not None else None,
    }
    if (share := _planner_share_pct(run)) is not None:
        out["planner_share_pct"] = share
    if (audit := run.path / "solo_audit.json").is_file():
        out["solo_verified"] = bool(json.loads(audit.read_text(encoding="utf-8")).get("solo"))
    return out


def _energy_test(new_run: Any, base_run: Any, sim_per_step: dict[str, float], label: str) -> dict[str, Any]:
    from vpvla.schema import matched_keys

    matched_keys(new_run.by_key, base_run.by_key)
    new_j = {k: float(round(v)) for k, v in _controller_joules(new_run, sim_per_step).items()}
    base_j = {k: float(round(v)) for k, v in _controller_joules(base_run, sim_per_step).items()}
    return energy_contrast(new_j, base_j, label)


def energy_contrast(new_j: dict, base_j: dict, label: str) -> dict:
    """Compare integer Joules on identical task and layout keys."""
    _, _, _, compare_arms, *_ = _vpvla_analysis()
    if new_j.keys() != base_j.keys():
        raise ValueError("Unmatched energy trials")
    c = compare_arms(new_j, base_j, label=label, unit_mode="index")
    if c.n_episodes != len(new_j):
        raise ValueError(f"{label}: incomplete energy index clusters")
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


def _merge_outcomes(parts: list[tuple[str, dict[tuple[str, int], float]]]) -> dict[tuple[str, int], float]:
    return {(f"{pfx}:{k[0]}", k[1]): v for pfx, d in parts for k, v in d.items()}


def _cell_row(
    res: dict[str, Any],
    *,
    policy_key: str = "vlapl_pct",
    asm_key: str = "married_asm_pct",
    share_key: str = "planner_share_pct",
) -> dict[str, Any]:
    return {
        "n": res["n_episodes"],
        "vlmplan_pct": round(100.0 * res["planner_rate"], 1),
        policy_key: round(100.0 * res["policy_rate"], 1),
        asm_key: round(100.0 * res["asm_rate"], 1),
        "oracle_pct": round(100.0 * res["oracle_rate"], 1),
        share_key: round(100.0 * res["planner_share"], 1),
    }


def routing_tests(scored: dict) -> tuple[list, dict]:
    """Reproduce U1 through U3 on either the original rollout logs or the compact public table."""
    _, _, cluster_bootstrap_interval, compare_arms, *_ = _vpvla_analysis()
    secondary = {}
    planned = []
    if "T1_harsh" in scored and "T1_miss" in scored:
        asm_u1 = _merge_outcomes(
            [("h", scored["T1_harsh"]["outcomes"]["asm"]), ("m", scored["T1_miss"]["outcomes"]["asm"])]
        )
        plan_u1 = _merge_outcomes(
            [("h", scored["T1_harsh"]["outcomes"]["planner"]), ("m", scored["T1_miss"]["outcomes"]["planner"])]
        )
        planned.append(compare_arms(asm_u1, plan_u1, label="U1_married_vs_vlmplan_degraded", unit_mode="index"))

    if "T5_clean" in scored:
        planned.append(
            compare_arms(
                scored["T5_clean"]["outcomes"]["asm"],
                scored["T5_clean"]["outcomes"]["policy"],
                label="U2_married_vs_vlapl_T5",
                unit_mode="episode",
            )
        )

    if all(k in scored for k in ("T1_harsh", "T1_miss", "T5_clean")):
        asm_u3 = _merge_outcomes(
            [(p, scored[k]["outcomes"]["asm"]) for p, k in (("h", "T1_harsh"), ("m", "T1_miss"), ("t5", "T5_clean"))]
        )
        vla_u3 = _merge_outcomes(
            [(p, scored[k]["outcomes"]["policy"]) for p, k in (("h", "T1_harsh"), ("m", "T1_miss"), ("t5", "T5_clean"))]
        )
        planned.append(compare_arms(asm_u3, vla_u3, label="U3_married_vs_vlapl_degraded_plus_T5", unit_mode="episode"))

        from vpvla.analysis.stats import sign_flip, unit_sums

        u3_keys = sorted(set(asm_u3) & set(vla_u3))
        u3_d = np.array([asm_u3[k] - vla_u3[k] for k in u3_keys], dtype=np.float64)
        u3_units = np.array([f"t1:{k[1]}" if not k[0].startswith("t5:") else f"t5:{k[0]}:{k[1]}" for k in u3_keys])
        u3_lo, u3_hi = cluster_bootstrap_interval(u3_d, u3_units, draws=10000, seed=0)
        u3_per = unit_sums(u3_d, u3_units)
        secondary["U3_clustered_484_units"] = {
            "diff_pp": round(100.0 * float(u3_d.mean()), 1),
            "ci_pp": [round(100.0 * u3_lo, 1), round(100.0 * u3_hi, 1)],
            "episodes": len(u3_keys),
            "units": len(u3_per),
            "up": int((u3_per > 0).sum()),
            "down": int((u3_per < 0).sum()),
            "p_value": sign_flip(u3_per, scale=1),
        }

    return planned, secondary


def planned_family(planned: list, u4_parts: dict) -> dict:
    tests = {}
    p_values = [c.p_value for c in planned] + (
        [max(p["p_value"] for p in u4_parts.values())] if len(u4_parts) == 2 else []
    )
    if p_values:
        from vpvla.analysis.stats import holm

        # Never shrink the family just because another arm is missing.
        flags = holm(p_values, alpha=0.05) if len(p_values) == 4 else [None] * len(p_values)
        for cmp_obj, sig in zip(planned, flags, strict=False):
            tests[cmp_obj.label] = {
                "diff_pp": round(100.0 * cmp_obj.diff, 1),
                "ci_pp": [round(100.0 * cmp_obj.ci_low, 1), round(100.0 * cmp_obj.ci_high, 1)],
                "up": cmp_obj.units_up,
                "down": cmp_obj.units_down,
                "p_value": cmp_obj.p_value,
                "significant": sig,
            }
        if len(u4_parts) == 2:
            tests["U4_married_vs_vlapl_energy"] = {**u4_parts, "p_value": p_values[-1], "significant": flags[-1]}

    return tests


def score_gap1(runs_dir: Path, models_dir: Path) -> dict[str, Any]:
    """Score Gap #1 (Unified Qwen3-VL vlmplan + VLA-PL + depth-aware ASM + NVML energy)."""
    *_, offline_asm_eval, TwoModelASM = _vpvla_analysis()
    out: dict[str, Any] = {"status": "incomplete", "cells": {}, "tests": {}, "secondary": {}, "energy": {}}
    seen_p, t5_p = models_dir / "asm_unified_seen.json", models_dir / "asm_unified_t5.json"
    if not seen_p.is_file() or not t5_p.is_file():
        out["missing"] = [p.name for p in (seen_p, t5_p) if not p.is_file()]
        return out

    asm_seen, asm_t5 = TwoModelASM.load(seen_p), TwoModelASM.load(t5_p)
    cells = [
        ("T1_clean", "vlmplan_iid16_none", "vlapl_iid16", asm_seen),
        ("T1_harsh", "g1_vlmplan_t1_harsh", "vlapl_iid16", asm_seen),
        ("T1_miss", "g1_vlmplan_t1_miss", "vlapl_iid16", asm_seen),
        ("T3_clean", "vlmplan_harder_iid17_none", "vlapl_harder_iid17", asm_seen),
        ("T3_harsh", "g1_vlmplan_t3_harsh", "vlapl_harder_iid17", asm_seen),
        ("T5_clean", "vlmplan_novel_iid18_none", "vlapl_novel_iid18", asm_t5),
        *((f"T2_{s}", f"vlmplan_words_{s}_paper_none", f"vlapl_words_{s}_paper", asm_seen) for s in T2_SETS),
    ]

    scored: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for label, p_name, v_name, asm in cells:
        pr, vr = _try_load(runs_dir, p_name), _try_load(runs_dir, v_name)
        if pr is None or vr is None:
            missing.extend(n for n, r in ((p_name, pr), (v_name, vr)) if r is None)
            continue
        expected = {"T1": 400, "T2": 96, "T3": 240, "T5": 384}[label[:2]]
        if len(pr.records) != expected or len(vr.records) != expected:
            missing.append(f"{label}: expected {expected} paired trials")
            continue
        scored[label] = offline_asm_eval(pr, vr, asm)
        out["cells"][label] = _cell_row(scored[label])

    planned, secondary = routing_tests(scored)
    out["secondary"].update(secondary)
    t2_cells = [scored.get(f"T2_{s}") for s in T2_SETS]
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

    if (cl := _try_load(runs_dir, "g1_closed_loop_married_t1_harsh")) is not None and len(cl.records) == 400:
        out["closed_loop_t1_harsh_pct"] = round(100.0 * cl.success_rate(), 1)
        out["closed_loop_t1_harsh_planner_share_pct"] = _planner_share_pct(cl)
    else:
        missing.append("g1_closed_loop_married_t1_harsh")

    idle_p = runs_dir / "idle_power.json"
    idle_w = json.loads(idle_p.read_text(encoding="utf-8")).get("watts") if idle_p.is_file() else None
    null_r = _try_load(runs_dir, "g1_energy_null_t1")
    if (
        null_r is None
        or len(null_r.records) != 64
        or any(r.gpu_energy_joules is None or r.steps < 1 for r in null_r.records)
    ):
        missing.append("g1_energy_null_t1")
        null_r = None
    if idle_w is None:
        missing.append("idle_power.json")
    energy_runs: dict[str, Any] = {}
    for ename in (
        "g1_energy_vlmplan_t1_clean",
        "g1_energy_vlapl_t1_clean",
        "g1_energy_married_t1_clean",
        "g1_energy_married_t1_harsh",
    ):
        if (er := _try_load(runs_dir, ename)) is None or len(er.records) != 64:
            missing.append(ename)
        elif null_r is not None:
            from vpvla.schema import matched_keys

            matched_keys(null_r.by_key, er.by_key)
            if any(r.gpu_energy_joules is None for r in er.records):
                missing.append(f"{ename}: missing energy")
                continue
            energy_runs[ename] = er
            out["energy"][ename] = _score_energy_run(er, null_r, idle_w)

    u4_parts: dict[str, dict[str, Any]] = {}
    vlapl_energy = energy_runs.get("g1_energy_vlapl_t1_clean")
    sim_j = _sim_joules_per_step(null_r)
    for depth in ("clean", "harsh"):
        if (married := energy_runs.get(f"g1_energy_married_t1_{depth}")) is not None and vlapl_energy is not None:
            u4_parts[depth] = _energy_test(married, vlapl_energy, sim_j, f"U4_married_{depth}_vs_vlapl_energy")

    out["tests"] = planned_family(planned, u4_parts)
    out["missing"], out["status"] = missing, ("complete" if not missing else "partial")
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
    pairs = (("ChoiceSpoonOnTowel-v0", "ChoiceSpoonOnPlate-v0"), ("ChoiceCarrotOnPlate-v0", "ChoiceCarrotOnTowel-v0"))
    follow_ok = follow_n = 0
    for t1, t2 in pairs:
        ids = sorted(set(by_task[t1]) & set(by_task[t2]))
        follow_ok += sum(int(by_task[t1][e].success and by_task[t2][e].success) for e in ids)
        follow_n += len(ids)
    wrong_new = sum(
        int(bool((r.episode_stats or {}).get(stat_k)))
        for t, stat_k in (("ChoiceSpoonOnPlate-v0", "spoon_on_towel"), ("ChoiceCarrotOnTowel-v0", "carrot_on_plate"))
        for r in by_task[t].values()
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
    Run, _, _, _, compare_runs, holm_report, *_ = _vpvla_analysis()
    out: dict[str, Any] = {"status": "incomplete", "runs": {}, "tests": {}, "missing": []}
    names = ("g2_mimic0_t1", "g2_mimic0_choice", "g2_mimicp_t1", "g2_mimicp_choice", "g2_closed_loop_mimic_asm_t1_harsh")
    loaded: dict[str, Any] = {}
    for n in names:
        if (r := _try_load(runs_dir, n)) is None:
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

    if halted := sorted(p for p in runs_dir.glob("g2_mimicp_iid11_BROKEN*") if (p / "episodes.jsonl").is_file()):
        v1 = Run.load(halted[0])
        out["mimicp_v1_halted"] = {
            "run": halted[0].name,
            "episodes": len(v1.records),
            "successes": sum(1 for r in v1.records if r.success),
            "success_pct": round(100.0 * v1.success_rate(), 1),
        }
    if (smoke_path := runs_dir / "mimic_p_v2_smoke" / "smoke_report.json").is_file():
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
    if (share := _planner_share_pct(run)) is not None:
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
    """Score the post-freeze exploratory final tests with exact paired sign-flip tests."""
    _, _, _, compare_arms, _, _, offline_asm_eval, TwoModelASM = _vpvla_analysis()
    out: dict[str, Any] = {"status": "incomplete", "runs": {}, "offline": {}, "tests": {}, "missing": []}

    def load(root: Path, name: str) -> Any | None:
        if (run := _try_load(root, name)) is None:
            out["missing"].append(name)
        return run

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
    for key, fname in (("unified", "asm_unified_seen"), ("rich", "asm_rich_seen"), ("mimic0", "asm_mimic0_seen")):
        if (path := models_dir / f"{fname}.json").is_file():
            asms[key] = TwoModelASM.load(path)
        else:
            out["missing"].append(path.name)

    def test(label: str, new: Any, old: Any, unit_mode: str = "index") -> None:
        if new is None or old is None:
            return
        if not isinstance(new, dict) and not isinstance(old, dict):
            from vpvla.schema import matched_keys

            matched_keys(new.by_key, old.by_key)
        new_out = new if isinstance(new, dict) else {k: float(r.success) for k, r in new.by_key.items()}
        old_out = old if isinstance(old, dict) else {k: float(r.success) for k, r in old.by_key.items()}
        if new_out.keys() != old_out.keys():
            raise ValueError(f"{label}: unmatched trial IDs")
        comparison = compare_arms(new_out, old_out, label=label, unit_mode=unit_mode)
        if comparison.n_episodes != len(new_out):
            raise ValueError(f"{label}: incomplete paired clusters")
        out["tests"][label] = _comparison(comparison)

    vlapl_t1, mimic0_t1 = base["vlapl_iid16"], base["g2_mimic0_t1"]
    t1_planner_runs = (
        ("T1_clean", base["vlmplan_iid16_none"]),
        ("T1_harsh", base["g1_vlmplan_t1_harsh"]),
        ("T1_harsh_x2", final["ablation_vlmplan_t1_harsh_x2"]),
        ("T1_miss", base["g1_vlmplan_t1_miss"]),
    )
    unified_out: dict[str, dict[tuple[str, int], float]] = {}
    for label, planner_run in t1_planner_runs:
        if planner_run is not None and vlapl_t1 is not None and "unified" in asms and "rich" in asms:
            std, rich = (
                offline_asm_eval(planner_run, vlapl_t1, asms["unified"]),
                offline_asm_eval(planner_run, vlapl_t1, asms["rich"]),
            )
            unified_out[label] = std["outcomes"]["asm"]
            out["offline"][label] = {
                **_cell_row(std, asm_key="unified_asm_pct", share_key="unified_planner_share_pct"),
                "rich_asm_pct": round(100.0 * rich["asm_rate"], 1),
                "rich_planner_share_pct": round(100.0 * rich["planner_share"], 1),
            }
            test(f"rich_asm_vs_unified_asm_{label}", rich["outcomes"]["asm"], std["outcomes"]["asm"])
        if label != "T1_harsh_x2" and planner_run is not None and mimic0_t1 is not None and "mimic0" in asms:
            res = offline_asm_eval(planner_run, mimic0_t1, asms["mimic0"])
            out["offline"][f"mimic0_{label}"] = _cell_row(res, policy_key="mimic0_pct", asm_key="asm_pct")
            test(f"mimic0_asm_vs_vlmplan_{label}", res["outcomes"]["asm"], res["outcomes"]["planner"])
            test(f"mimic0_asm_vs_mimic0_{label}", res["outcomes"]["asm"], res["outcomes"]["policy"])

    test("closed_loop_mimic0_asm_vs_mimic0_T1_harsh", final["g2_closed_loop_mimic0_asm_t1_harsh"], mimic0_t1)
    test(
        "closed_loop_mimic0_asm_vs_rule_planner_T1_harsh",
        final["g2_closed_loop_mimic0_asm_t1_harsh"],
        base["pseed31_iid16_harsh"],
    )
    test("monodepth_vs_vlmplan_T1_miss", final["ablation_t1_miss_monodepth"], base["g1_vlmplan_t1_miss"])
    test("monodepth_vs_unified_asm_T1_miss", final["ablation_t1_miss_monodepth"], unified_out.get("T1_miss"))
    test("monodepth_vs_vlapl_T1", final["ablation_t1_miss_monodepth"], vlapl_t1)
    test(
        "escalate_vs_closed_loop_unified_T1_harsh",
        final["ablation_escalate_t1_harsh"],
        base["g1_closed_loop_married_t1_harsh"],
    )
    test("escalate_vs_vlapl_T1_harsh", final["ablation_escalate_t1_harsh"], vlapl_t1)

    escalate_t3, planner_t3, vlapl_t3 = (
        final["ablation_escalate_t3_harsh"],
        base["g1_vlmplan_t3_harsh"],
        base["vlapl_harder_iid17"],
    )
    if planner_t3 is not None and vlapl_t3 is not None and "unified" in asms:
        test(
            "escalate_vs_unified_asm_T3_harsh",
            escalate_t3,
            offline_asm_eval(planner_t3, vlapl_t3, asms["unified"])["outcomes"]["asm"],
        )
    test("escalate_vs_vlapl_T3_harsh", escalate_t3, vlapl_t3)

    vlapl_t5 = base["vlapl_novel_iid18"]
    for depth in T5_DEPTHS:
        per_sub = final[f"ablation_per_subtask_t5_{depth}"]
        test(f"per_subtask_{depth}_vs_vlapl_T5", per_sub, vlapl_t5, unit_mode="episode")

    # Planner-alone T5 degraded baselines (ablation_vlmplan_t5_{harsh,miss}); recorded in `not_run` if absent.
    asm_t5 = None
    for depth in T5_DEPTHS:
        name = f"ablation_vlmplan_t5_{depth}"
        if (planner_t5 := _try_load(final_dir, name)) is None:
            out.setdefault("not_run", []).append(name)
            continue
        out["runs"][name] = _run_summary(planner_t5)
        per_sub = final[f"ablation_per_subtask_t5_{depth}"]
        test(f"per_subtask_{depth}_vs_vlmplan_T5", per_sub, planner_t5, unit_mode="episode")
        asm_t5_p = models_dir / "asm_unified_t5.json"
        if asm_t5 is None and asm_t5_p.is_file():
            asm_t5 = TwoModelASM.load(asm_t5_p)
        if asm_t5 is None:
            if asm_t5_p.name not in out["missing"]:
                out["missing"].append(asm_t5_p.name)
            continue
        if vlapl_t5 is not None:
            res = offline_asm_eval(planner_t5, vlapl_t5, asm_t5)
            out["offline"][f"T5_{depth}"] = _cell_row(
                res, asm_key="unified_asm_pct", share_key="unified_planner_share_pct"
            )
            test(f"unified_asm_vs_vlmplan_T5_{depth}", res["outcomes"]["asm"], res["outcomes"]["planner"], "episode")
            test(f"unified_asm_vs_vlapl_T5_{depth}", res["outcomes"]["asm"], res["outcomes"]["policy"], "episode")
            test(f"per_subtask_{depth}_vs_unified_asm_T5", per_sub, res["outcomes"]["asm"], unit_mode="episode")

    out["status"] = "complete" if not out["missing"] and not out.get("not_run") else "partial"
    return out


def validate_verified_json(path: Path) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    required = (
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
    if missing := [k for k in required if k not in data]:
        raise SystemExit(f"verified_results.json missing keys: {', '.join(missing)}")
    m = data["marriage_study"]["table"]["VLA-PL"]
    assert m["T1"] == 81.0 and m["T2"] == 82.0 and m["T3"] == 58.8 and m["T5"] == 27.9
    inst = data["instruction_study"]["rates"]["VLA-PL"]
    assert inst["trained"] == 87.5 and inst["new"] == 89.6 and inst["all"] == 88.5
    assert data["energy_study"]["clean"]["asm"]["saving_vs_vla_pct"] == 89.9
    assert data["pending_gap1"]["energy"]["g1_energy_vlapl_t1_clean"]["controller_gpu_kj"] == 8.79
    assert data["pending_gap1"]["tests"]["U4_married_vs_vlapl_energy"]["significant"] is True
    assert set(data["final_tests"]["runs"]) >= set(FINAL_RUNS)
    for key, cell in data["pending_gap1"]["cells"].items():
        best = max(cell["vlmplan_pct"], cell["vlapl_pct"], cell["married_asm_pct"])
        if not (cell["n"] > 0 and best <= cell["oracle_pct"] <= 100):
            raise ValueError(f"{key}: inconsistent success counts or oracle upper bound")
    for key, row in data["final_tests"]["tests"].items():
        if abs(row["new_pct"] - row["base_pct"] - row["diff_pp"]) > 0.151:
            raise ValueError(f"{key}: paired effect disagrees with rates")
        if not (0 <= row["p_value"] <= 1 and row["up"] + row["down"] <= row["units"] <= row["episodes"]):
            raise ValueError(f"{key}: invalid p-value or unit counts")
    print(f"Checked {len(required)} required ledger sections and their internal constraints.")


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
    text = json.dumps(report, indent=2) + "\n"
    print(text, end="")
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    if args.merge_into is not None:
        base = json.loads(args.merge_into.read_text(encoding="utf-8"))
        for name, results in report.items():
            if name in base and results.get("status") != "complete":
                raise ValueError(f"Refusing to replace {name} with partial results. Use --out for a separate report.")
            base[name] = {**base.get(name, {}), **results}
        tmp = args.merge_into.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
        tmp.replace(args.merge_into)


if __name__ == "__main__":
    main()
