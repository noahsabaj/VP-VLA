"""Compare historical scores to their individual ledger fields and check energy accounting."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.analysis import Run, compare_arms, offline_asm_eval
from vpvla.controllers.selector import TwoModelASM
from vpvla.scenes import suite_tasks
from vpvla.schema import matched_keys

from .score_paper import DEFAULT_VERIFIED_JSON, energy_contrast, score_final_tests, score_gap1, score_gap2

ENERGY = ("null_t1", "vlmplan_t1_clean", "vlapl_t1_clean", "married_t1_clean", "married_t1_harsh")
ALIASES = {
    "PutSpoonOnTableClothInScene-v0": "spoon",
    "PutCarrotOnPlateInScene-v0": "carrot",
    "StackGreenCubeOnYellowCubeBakedTexInScene-v0": "stack",
    "PutEggplantInBasketScene-v0": "eggplant",
    "ChoiceCarrotOnPlate-v0": "carrot_plate",
    "ChoiceCarrotOnTowel-v0": "carrot_towel",
    "ChoiceSpoonOnPlate-v0": "spoon_plate",
    "ChoiceSpoonOnTowel-v0": "spoon_towel",
}


def compare_tree(expected: Any, actual: Any, prefix: str = "ledger") -> int:
    """Compare by named field, including signs, denominators, status and missing results."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{prefix} fields differ: {sorted(expected.keys() ^ actual.keys())}")
        return sum(compare_tree(x, actual[k], f"{prefix}.{k}") for k, x in expected.items())
    if isinstance(expected, list) and isinstance(actual, list) and len(expected) == len(actual):
        return sum(compare_tree(x, y, f"{prefix}[{i}]") for i, (x, y) in enumerate(zip(expected, actual, strict=True)))
    if isinstance(expected, float) and isinstance(actual, float) and np.isclose(expected, actual, rtol=1e-12, atol=0.0):
        return 1
    if type(expected) is not type(actual) or expected != actual:
        raise ValueError(f"{prefix} recorded {expected!r}, recomputed {actual!r}")
    return 1


def _normalize(base: Path, final: Path) -> dict:
    g1 = score_gap1(base, base / "models")
    g2 = score_gap2(base)
    post = score_final_tests(final, base, final / "models")
    if g1.pop("missing", None) != [] or post.pop("missing", None) != [] or post.get("not_run"):
        raise ValueError("Incomplete original or follow-up study")
    missing = g2.pop("missing")
    if set(missing) != {"g2_mimicp_t1", "g2_mimicp_choice", "g2_closed_loop_mimic_asm_t1_harsh"} or g2.pop("tests"):
        raise ValueError("Unexpected change to halted mimic-P studies")
    for row in g2["runs"].values():
        row["per_task"] = {ALIASES[name]: rate for name, rate in row["per_task"].items()}
    g2["runs"].update(dict.fromkeys(missing))
    idle = {row.pop("idle_watts") for row in g1["energy"].values()}
    if len(idle) != 1 or None in idle:
        raise ValueError("Inconsistent idle measurements")
    g1["energy"]["idle_watts"] = idle.pop()
    rows = Run.load(base / "g1_vlmplan_t1_miss").records
    breakdown = {}
    for flag, label in ((True, "target_without_depth"), (False, "target_with_depth")):
        group = [r.success for r in rows if r.controller["target_depth_missing"] == flag]
        breakdown[label] = {"n": len(group), "vlmplan_pct": round(100 * sum(group) / len(group), 1)}
    g1["secondary"]["T1_miss_breakdown"] = breakdown
    return {"pending_gap1": g1, "pending_gap2": g2, "final_tests": post}


def audit(base: Path, final: Path, ledger: Path = DEFAULT_VERIFIED_JSON) -> int:
    scores = _normalize(base, final)
    reference = json.loads(ledger.read_text())
    selected = {k: reference[k] for k in scores}
    # Prose and the monitor's separate utilization audit do not come from episode records.
    for section in ("pending_gap2", "final_tests"):
        selected[section].pop("note")
    selected["final_tests"].pop("source")
    for name, row in selected["pending_gap1"]["energy"].items():
        if isinstance(row, dict) and "solo_verified" not in scores["pending_gap1"]["energy"][name]:
            row.pop("solo_verified", None)
    return compare_tree(selected, scores)


def export_energy(base: Path, out: Path) -> None:
    runs = {label: Run.load(base / f"g1_energy_{label}") for label in ENERGY}
    null = runs["null_t1"]
    expected = {(task, i) for task in suite_tasks("simpler") for i in range(16)}
    if null.by_key.keys() != expected:
        raise ValueError("Missing energy trials")
    idle = json.loads((base / "idle_power.json").read_text())["watts"]
    exported = []
    for name, run in runs.items():
        for key in matched_keys(null.by_key, run.by_key):
            r = run.by_key[key]
            if r.gpu_energy_joules is None or min(r.steps, r.wall_seconds, r.gpu_energy_joules) <= 0:
                raise ValueError(f"Missing measurement in {name} at {key}")
            exported.append(
                [name, r.task, r.episode_id, int(r.success), r.steps, r.wall_seconds, r.gpu_energy_joules, idle]
            )
    with out.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["run", "task", "index", "success", "steps", "seconds", "joules", "idle_watts"])
        writer.writerows(exported)


def energy_sensitivity(table: Path) -> dict:
    with table.open() as f:
        rows = list(csv.DictReader(f))
    keys = [(r["run"], r["task"], int(r["index"])) for r in rows]
    tasks = suite_tasks("simpler")
    if len(keys) != len(set(keys)) or set(keys) != {(run, t, i) for run in ENERGY for t in tasks for i in range(16)}:
        raise ValueError("Expected five complete 64-episode energy measurements")
    if len({r["idle_watts"] for r in rows}) != 1:
        raise ValueError("Inconsistent idle baseline")
    result = {}
    for adjust, label in ((False, "original"), (True, "additional_idle_subtraction")):

        def joules(row: dict, adjust: bool = adjust) -> float:
            idle = float(row["idle_watts"]) if adjust else 0.0
            return float(row["joules"]) - idle * float(row["seconds"])

        per_step = {
            t: float(np.mean([joules(r) / int(r["steps"]) for r in rows if r["task"] == t and r["run"] == "null_t1"]))
            for t in tasks
        }
        net = {
            name: {
                (r["task"], int(r["index"])): joules(r) - per_step[r["task"]] * int(r["steps"])
                for r in rows
                if r["run"] == name
            }
            for name in ENERGY[1:]
        }
        summary = {"mean_kj": {name: round(float(np.mean(list(v.values()))) / 1000, 4) for name, v in net.items()}}
        for depth in ("clean", "harsh"):
            raw = net["vlapl_t1_clean"]
            hybrid = net["married_t1_" + depth]
            diff = compare_arms(
                {k: round(v) for k, v in raw.items()}, {k: round(v) for k, v in hybrid.items()}, unit_mode="index"
            )
            if not adjust:
                summary.setdefault("tests", {})[depth] = energy_contrast(
                    {k: round(v) for k, v in hybrid.items()}, {k: round(v) for k, v in raw.items()}, depth
                )
            summary[depth] = {
                "saving_kj": round(diff.diff / 1000, 3),
                "ci_kj": [round(diff.ci_low / 1000, 3), round(diff.ci_high / 1000, 3)],
                "saving_pct": round(100 * (1 - sum(hybrid.values()) / sum(raw.values())), 1),
                "p": diff.p_value,
            }
        result[label] = summary
    return result


def relative_to_bases(base: Path, final: Path) -> dict:
    """Exploratory checks of the gain versus both standalone agents, using the original selector."""
    result = {}
    for condition, pr, vr in (
        ("T1_clean", "vlmplan_iid16_none", "vlapl_iid16"),
        ("T1_harsh", "g1_vlmplan_t1_harsh", "vlapl_iid16"),
        ("T1_miss", "g1_vlmplan_t1_miss", "vlapl_iid16"),
        ("T3_clean", "vlmplan_harder_iid17_none", "vlapl_harder_iid17"),
        ("T3_harsh", "g1_vlmplan_t3_harsh", "vlapl_harder_iid17"),
        ("T5_clean", "vlmplan_novel_iid18_none", "vlapl_novel_iid18"),
        ("T5_harsh", final / "ablation_vlmplan_t5_harsh", "vlapl_novel_iid18"),
        ("T5_miss", final / "ablation_vlmplan_t5_miss", "vlapl_novel_iid18"),
    ):
        novel = condition.startswith("T5")
        variant = "t5" if novel else "seen"
        model = TwoModelASM.load(base / f"models/asm_unified_{variant}.json")
        arms = offline_asm_eval(Run.load(pr if isinstance(pr, Path) else base / pr), Run.load(base / vr), model)[
            "outcomes"
        ]
        result[condition] = {}
        for name in ("planner", "policy"):
            comparison = compare_arms(arms["asm"], arms[name], unit_mode="episode" if novel else "index")
            result[condition][name] = {
                "episodes": comparison.n_episodes,
                "units": comparison.n_units,
                "rescues": sum(arms["asm"][k] > v for k, v in arms[name].items()),
                "losses": sum(arms["asm"][k] < v for k, v in arms[name].items()),
                "diff_pp": round(100 * comparison.diff, 3),
                "p": comparison.p_value,
                "ci_pp": [round(100 * comparison.ci_low, 3), round(100 * comparison.ci_high, 3)],
            }
    return result


def handoff_audit(final: Path) -> dict:
    """Historical logs retain only the most recent activation, not each subtask's prompt."""
    cells = {}
    for depth in ("harsh", "miss"):
        episodes = Run.load(final / f"ablation_per_subtask_t5_{depth}").records
        expected = {(task, i) for task in suite_tasks("novel") for i in range(48)}
        if {(r.task, r.episode_id) for r in episodes} != expected:
            raise ValueError("Incomplete historical per-move study")
        calls = [r.controller["policy_data"] for r in episodes if r.controller.get("policy_data")]
        flags = [d["handoff_used"] for d in calls]
        if any(type(flag) is not bool for flag in flags):
            raise ValueError("Malformed policy handoff marker")
        cells[depth] = {
            "episodes": len(episodes),
            "successes": sum(r.success for r in episodes),
            "policy_episodes": len(calls),
            "last_handoff_false": flags.count(False),
        }
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, help="Snapshot or server directory containing paper_runs and paper_runs_final"
    )
    parser.add_argument("--ledger", type=Path, default=DEFAULT_VERIFIED_JSON)
    parser.add_argument("--energy", type=Path, default=DEFAULT_VERIFIED_JSON.with_name("energy.csv"))
    parser.add_argument("--export", action="store_true", help="Regenerate the energy CSV and sensitivity report")
    args = parser.parse_args()
    if args.data:
        base = args.data / "paper_runs"
        n = audit(base, args.data / "paper_runs_final", args.ledger)
        print(f"Matched {n} named ledger fields to rescored episode records.")
        comparisons = args.energy.with_name("standalone_comparisons.json")
        recalculated = relative_to_bases(base, args.data / "paper_runs_final")
        handoffs = args.energy.with_name("historical_handoffs.json")
        evidence = handoff_audit(args.data / "paper_runs_final")
        if args.export:
            handoffs.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
            comparisons.write_text(json.dumps(recalculated, indent=2, sort_keys=True) + "\n")
        compare_tree(json.loads(comparisons.read_text()), recalculated)
        compare_tree(json.loads(handoffs.read_text()), evidence)
    report = args.energy.with_suffix(".json")
    if args.export:
        if not args.data:
            parser.error("--export requires --data")
        export_energy(args.data / "paper_runs", args.energy)
        report.write_text(json.dumps(energy_sensitivity(args.energy), indent=2, sort_keys=True) + "\n")
    compare_tree(json.loads(report.read_text()), energy_sensitivity(args.energy))
    print("Verified energy calculations with and without additional idle subtraction.")


if __name__ == "__main__":
    main()
