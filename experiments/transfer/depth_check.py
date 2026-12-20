"""How far does one target-validity check get? Audit simulated faults separately from controller inputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from experiments.paper.replay import DATA, design, load_records, refit
from vpvla.analysis import Run, compare_arms
from vpvla.scenes import MissingDepth
from vpvla.schema import make_episode_key

from .score import Trial, load_csv

OUT = Path(__file__).with_name("diagnostics")
LEVELS = ("clean", "harsh", "miss")


def assigned(key, seed):
    task, index = key
    return MissingDepth("target", seed=0).new_episode(make_episode_key(task, seed, True, index))


def check_draws(run: Run, seed: int, rows: list[Trial]):
    expected = {r.key: r for r in rows if r.condition == ("t1_miss" if seed == 16 else "t5_miss")}
    if expected.keys() != run.by_key.keys():
        raise ValueError("Wrong set of mask assignment records")
    for key, r in run.by_key.items():
        if (
            not r.layout_per_episode
            or r.layout_seed != seed
            or r.controller["missing_depth"] != "target"
            or r.controller["target_depth_missing"] is not assigned(key, seed)
            or expected[key].valid_depth != float(r.controller["features"].get("place_valid_depth_frac") or 0)
            or expected[key].planner != int(r.success)
        ):
            raise ValueError(f"Unexpected mask assignment at {key}")


def legacy():
    """Retain the original model choice, with task intercepts only on the standard tasks."""
    data = load_records(DATA / "trials.csv.gz")
    fitted = refit(data, json.loads((DATA / "inputs.json").read_text())["models"])
    rows = []
    for prefix, variant in (("T1", "seen"), ("T5", "t5")):
        cell = [r for r in data if r["split"] == "test" and r["condition"].startswith(prefix)]
        scores = {}
        for arm in ("planner", "policy"):
            model, features, tasks = fitted[variant, arm]
            scores[arm] = model.prob(design(cell, features, tasks))
        for i, r in enumerate(cell):
            rows.append(
                Trial(
                    r["condition"].lower(),
                    r["task"],
                    int(r["index"]),
                    int(r["planner"]),
                    int(r["policy"]),
                    1 - int(r["gate"]),
                    int(float(r["plan_ok"])),
                    float(r["place_valid_depth_frac"]),
                    float(scores["planner"][i]),
                    float(scores["policy"][i]),
                    "none",
                )
            )
    return rows


def fixed_frequency(cell: dict, seed: int):
    """Standardize each eligible task to a 50:50 mixture, regardless of how often a hole was drawn."""
    strata = defaultdict(list)
    for key, row in cell.items():
        strata[key[0], assigned(key, seed)].append(row)
    tasks = sorted({k[0] for k in cell})
    rates = defaultdict(float)
    counts = {}
    for task in tasks:
        groups = (False,) if task in MissingDepth.SCENE_TARGETS else (True, False)
        counts[task] = {}
        for state in groups:
            rows = strata[task, state]
            if not rows:
                raise ValueError("Empty depth stratum")
            score = {
                "planner": sum(r.planner for r in rows),
                "policy": sum(r.policy for r in rows),
                "threshold": sum(r.policy if r.valid_depth < 0.30 else r.planner for r in rows),
                "learned": sum(r.outcome("A") for r in rows),
            }
            if seed == 27:
                score["guard"] = sum(r.outcome("G") for r in rows)
            counts[task]["assigned" if state else "unassigned"] = {"n": len(rows), **score}
            for name, success in score.items():
                rates[name] += success / (len(tasks) * len(groups) * len(rows))
    return {"by_task": counts, "standardized_pct": {k: round(100 * v, 5) for k, v in rates.items()}}


def compare_depth(rows: list[Trial], suite: str, seed: int):
    cells = defaultdict(dict)
    for r in rows:
        group, level = r.condition.split("_")
        if group != suite:
            continue
        if r.key in cells[level] or level not in LEVELS:
            raise ValueError(f"Invalid depth trial {r}")
        cells[level][r.key] = r
    clean = cells["clean"]
    result = {}
    for level, cell in cells.items():
        if cell.keys() != clean.keys() or any(r.policy != clean[k].policy for k, r in cell.items()):
            raise ValueError("Expected matched layouts and a shared fixed policy")
        use = {k: r.valid_depth < 0.30 for k, r in cell.items()}
        simple = {k: r.policy if use[k] else r.planner for k, r in cell.items()}
        learned = {k: r.outcome("A") for k, r in cell.items()}
        comp = compare_arms(learned, simple, unit_mode="index" if suite == "t1" else "episode")
        metrics = {
            "n": len(cell),
            "planner_ok": sum(r.planner for r in cell.values()),
            "rgb_ok": sum(r.policy for r in cell.values()),
            "simple_ok": sum(simple.values()),
            "learned_ok": sum(learned.values()),
            "simple_switches": sum(use.values()),
            "simple_rescues": sum(simple[k] > r.planner for k, r in cell.items()),
            "simple_losses": sum(simple[k] < r.planner for k, r in cell.items()),
            "actions_differ": sum(use[k] == r.uses_planner("A") for k, r in cell.items()),
            "learned_minus_simple_pp": round(comp.diff * 100, 5),
            "interval_pp": [round(x * 100, 5) for x in (comp.ci_low, comp.ci_high)],
        }
        if level == "miss":
            if suite == "t5":
                metrics.update(fixed_frequency(cell, seed))
            for active in (True, False):
                subset = [k for k in cell if assigned(k, seed) == active]
                metrics["assigned" if active else "unassigned"] = {
                    "n": len(subset),
                    "simple_switches": sum(use[k] for k in subset),
                    "learned_switches": sum(not cell[k].uses_planner("A") for k in subset),
                    "planner_ok": sum(cell[k].planner for k in subset),
                    "clean_planner_ok": sum(clean[k].planner for k in subset),
                    "planner_outcomes_changed": sum(clean[k].planner != cell[k].planner for k in subset),
                    "policy_ok": sum(cell[k].policy for k in subset),
                    "simple_ok": sum(simple[k] for k in subset),
                    "learned_ok": sum(learned[k] for k in subset),
                }
        result[level] = metrics
    return result


def evaluate(fresh: Path | None = None):
    if fresh is None:
        rows = legacy()
        design = (("t1", 16, 400), ("t5", 18, 384))
    else:
        rows = load_csv(fresh / "paired.csv", Trial)
        design = (("t1", 27, 128), ("t5", 27, 256))
    out = {}
    for group, seed, size in design:
        summary = compare_depth(rows, group, seed)
        if set(summary) != (set(LEVELS) - ({"miss"} if group == "t1" and seed == 27 else set())) or any(
            cell["n"] != size for cell in summary.values()
        ):
            raise ValueError("Incomplete depth study")
        out[group] = summary
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fresh", type=Path, help="Folder containing the exported iid27 paired.csv")
    p.add_argument("--raw", type=Path, help="Archive snapshot for iid16/18, or transfer folder for iid27")
    args = p.parse_args()
    output = OUT / ("depth_iid27.json" if args.fresh else "depth_historical.json")
    result = evaluate(args.fresh)
    if args.raw:
        runs = (
            [("t5_plan_miss", 27)]
            if args.fresh
            else [("paper_runs/g1_vlmplan_t1_miss", 16), ("paper_runs_final/ablation_vlmplan_t5_miss", 18)]
        )
        rows = load_csv(args.fresh / "paired.csv", Trial) if args.fresh else legacy()
        for name, seed in runs:
            r = Run.load(args.raw / name)
            check_draws(r, seed, rows)
            key = "t1" if seed == 16 else "t5"
            if len(r.records) != result[key]["miss"]["n"]:
                raise ValueError("Wrong number of assignment records")
        OUT.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if json.loads(output.read_text()) != result:
        raise SystemExit("Target-validity comparison is stale")
    print("Verified", output.name)


if __name__ == "__main__":
    main()
