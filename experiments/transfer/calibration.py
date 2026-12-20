"""Separate labeled calibration study. Use prior RGB outcomes, never the new evaluation labels."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from vpvla.analysis import Run, compare_arms
from vpvla.controllers.support import normalize_instruction
from vpvla.schema import matched_keys

from .score import Trial, load_csv

BUDGETS = (2, 4, 8, 16, 32)


def calibration_prefix(base: Path) -> dict[str, list[int]]:
    # The old policy importer dropped the instruction string. Recover just that field
    # from the matching clean layout. Neither controller's test labels are used.
    policy = Run.load(base / "vlapl_novel_iid18")
    prompts = Run.load(base / "vlmplan_novel_iid18_none")
    histories = defaultdict(dict)
    for k in matched_keys(policy.by_key, prompts.by_key, same_instruction=True):
        rec = policy.by_key[k]
        if rec.layout_seed != 18 or not rec.layout_per_episode:
            raise ValueError(f"Unexpected calibration layout {k}")
        if rec.episode_id >= max(BUDGETS):
            continue
        utterance = normalize_instruction(prompts.by_key[k].instruction)
        if not utterance or rec.episode_id in histories[utterance]:
            raise ValueError(f"Missing or duplicate probe for {k}")
        histories[utterance][rec.episode_id] = int(rec.success)
    if len(histories) != 8 or any(set(v) != set(range(32)) for v in histories.values()):
        raise ValueError("Incomplete or ambiguous calibration prefix")
    return {text: [v[i] for i in range(32)] for text, v in sorted(histories.items())}


def choose_planner(row: Trial, history: dict[str, list[int]], budget: int) -> bool:
    """Budget includes both successes and failures and is fixed before evaluating a layout."""
    key = normalize_instruction(row.instruction)
    if key not in history:
        return row.uses_planner("G")
    probes = history[key][:budget]
    if budget < 1 or len(probes) != budget or any(x not in (0, 1) for x in probes):
        raise ValueError("Invalid RGB probe history")
    p = (sum(probes) + 1) / (budget + 2)
    return row.uses_planner("F") and row.p_planner >= p


def evaluate(rows: list[Trial], history: dict[str, list[int]]) -> dict:
    report = {}
    for depth in ("clean", "harsh", "miss"):
        cell = [row for row in rows if row.condition == f"t5_{depth}"]
        if len(cell) != 256 or len({r.key for r in cell}) != 256:
            raise ValueError(f"Expected 256 distinct T5 {depth} trials")
        baseline = {r.key: r.outcome("G") for r in cell}
        by_budget = {}
        for budget in BUDGETS:
            outcomes = {r.key: r.planner if choose_planner(r, history, budget) else r.policy for r in cell}
            diff = compare_arms(outcomes, baseline)
            by_budget[str(budget)] = {
                "successes": sum(outcomes.values()),
                "diff_pp": round(100 * diff.diff, 3),
                "ci_pp": [round(100 * diff.ci_low, 3), round(100 * diff.ci_high, 3)],
                "rescues": diff.units_up,
                "losses": diff.units_down,
                "per_task_net": {
                    t: sum(outcomes[k] - baseline[k] for k in outcomes if k[0] == t)
                    for t in sorted({r.task for r in cell})
                },
            }
        report[depth] = {"n": len(cell), "G_successes": sum(baseline.values()), "budgets": by_budget}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--paper-runs", type=Path)
    group.add_argument("--check", action="store_true")
    args = parser.parse_args()
    path = args.directory / "calibration.json"
    rows = load_csv(args.directory / "paired.csv", Trial)
    if args.check:
        data = json.loads(path.read_text())
        if data["results"] != evaluate(rows, data["iid18_policy"]):
            raise SystemExit("Adaptation analysis differs from the recorded results")
        print("Verified the exploratory adaptation comparisons.")
    else:
        history = calibration_prefix(args.paper_runs)
        data = {"reference_budget": 8, "iid18_policy": history, "results": evaluate(rows, history)}
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
