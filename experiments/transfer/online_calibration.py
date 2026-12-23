"""Audit the matched, actually executed iid33 controller choices."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from experiments.common import (
    holm_adjusted,
    leave_one_task_out,
    load_verified,
    paired_contrast,
    read_csv,
    write_csv,
    write_json,
)
from vpvla.analysis import holm
from vpvla.controllers.selector import TwoModelASM
from vpvla.controllers.support import geometric_choice, normalize_instruction
from vpvla.provenance import check_identity, file_digest
from vpvla.scenes import suite_tasks
from vpvla.schema import matched_keys

from .online_setup import ARMS, BLOCKS, BUDGET, COUNT, SEED, models, schedule

DATA = Path(__file__).resolve().parents[2] / "paper/data"
REFERENCE = DATA / "transfer"
OUT = DATA / "online_calibration"
TASKS = sorted(suite_tasks("novel"))


@dataclass(frozen=True)
class Execution:
    task: str
    index: int
    instruction: str
    arm: str
    success: int
    policy: int
    eligible: int
    guard_support: str
    policy_estimate: float
    planner_threshold: float | None
    wall_seconds: float

    @property
    def key(self):
        return self.task, self.index


def measured(r, arm, rule, estimate):
    data = r.controller
    actual = data["selector"]
    expected = rule.decide(data, r.task, instruction=r.instruction)
    if actual.keys() != expected.keys() or any(
        not math.isclose(actual[k], v, rel_tol=0, abs_tol=1e-12) if isinstance(v, float) else actual[k] != v
        for k, v in expected.items()
    ):
        raise ValueError(f"Decision does not replay at {r.episode_key}")
    policy = int(actual["choice"] == "vla")
    segments = data["policy_segments"]
    if (
        data["escalated"]
        or data["policy_data"].get("handoff_used")
        or len(data["subtask_decisions"]) != 1
        or len(segments) != policy
        or any(x["instruction"] != r.instruction or x["steps"] < 1 for x in segments)
    ):
        raise ValueError("Expected one independent controller executing the full request")
    return Execution(
        r.task,
        r.episode_id,
        r.instruction,
        arm,
        int(r.success),
        policy,
        int(geometric_choice(data) == "planner"),
        actual["support"],
        estimate,
        actual.get("planner_threshold"),
        r.wall_seconds,
    )


def extract(root: Path, reference: Path = REFERENCE):
    history = json.loads((reference / "calibration.json").read_text())["iid18_policy"]
    original = json.loads((reference / "provenance.json").read_text())["sha256"]
    selectors = models(TwoModelASM.load(reference / "guarded.json"), history)
    for arm, selector in selectors.items():
        if json.loads((root / "models" / f"{arm}.json").read_text()) != selector.to_json():
            raise ValueError(f"Unexpected calibration inputs for {arm}")
    baseline = None
    audit = {"runs": {}}
    controls = {}
    rows = []
    for block, arm, cfg in schedule(Path(), Path()):
        keys = {(t, i) for i in range(*BLOCKS[block]) for t in TASKS}
        run = load_verified(root / cfg.name, cfg, seed=SEED, keys=keys)
        meta = run.manifest.provenance
        selector_hash = file_digest(root / "models" / f"{arm}.json")
        if meta["inputs"]["selector"]["sha256"] != selector_hash:
            raise ValueError("Wrong controller file")
        assets = {k: v for k, v in meta["inputs"].items() if k != "selector"}
        required = {"checkpoint", "config.yaml", "dataset_statistics.json"}
        if (
            not required <= assets.keys()
            or not required <= original.keys()
            or any(v["sha256"] != original[k] for k, v in assets.items() if k in original)
            or meta["simulator"]["source_sha256"] != original["simulator"]
        ):
            raise ValueError("Frozen checkpoint or simulator changed")
        stamp = {**meta, "inputs": assets}
        if baseline is None:
            baseline = stamp
            audit.update(
                commit=meta["commit"],
                source=meta["source_sha256"],
                simulator=original["simulator"],
                inputs={k: v["sha256"] for k, v in assets.items()},
            )
        check_identity(baseline, stamp)
        if baseline["commit"] != stamp["commit"]:
            raise ValueError("Mixed revisions")
        matched_keys(controls.setdefault(block, run.by_key), run.by_key, same_instruction=True)
        for _, r in sorted(run.by_key.items()):
            estimate = selectors["scene"].calibration.estimate(r.instruction)
            if estimate is None:
                raise ValueError("Unrecognized calibration request")
            rows.append(measured(r, arm, selectors[arm], estimate))
        audit["runs"][cfg.name] = {
            "manifest": file_digest(run.path / "run.json"),
            "episodes": file_digest(run.path / "episodes.jsonl"),
            "selector": selector_hash,
            "n": len(run.records),
        }
    return rows, audit


def _summary(records):
    return {
        "n": len(records),
        "successes": sum(r.success for r in records),
        "switches": sum(r.policy for r in records),
        "mean_s": round(mean(r.wall_seconds for r in records), 3),
        "median_s": round(median(r.wall_seconds for r in records), 3),
    }


def summarize(rows: list[Execution], history: dict):
    groups = {arm: {} for arm in ARMS}
    words = {}
    for r in rows:
        if (
            r.arm not in groups
            or r.key in groups[r.arm]
            or any(x not in (0, 1) for x in (r.policy, r.success, r.eligible))
            or not math.isfinite(r.wall_seconds)
            or r.wall_seconds <= 0
            or r.guard_support not in ("none", "move", "wording")
            or words.setdefault(r.task, r.instruction) != r.instruction
        ):
            raise ValueError("Invalid or duplicate execution")
        prefix = history[normalize_instruction(r.instruction)][:BUDGET]
        if len(prefix) != BUDGET or not set(prefix) <= {0, 1} or r.policy_estimate != (sum(prefix) + 1) / (BUDGET + 2):
            raise ValueError("Unexpected history")
        if r.arm == "guard":
            if r.planner_threshold is not None or (r.guard_support == "none" and r.policy == r.eligible):
                raise ValueError("Invalid guard decision")
        elif r.eligible:
            p = r.planner_threshold
            if p is None or not 0 <= p <= 1 or (r.arm == "request" and p != 0.5) or r.policy != (r.policy_estimate > p):
                raise ValueError("Wrong comparison against the planner")
        elif not r.policy or r.planner_threshold is not None:
            raise ValueError("Bypassed the geometric gate")
        groups[r.arm][r.key] = r
    keys = {(task, i) for task in TASKS for i in range(COUNT)}
    if any(set(group) != keys for group in groups.values()) or len(set(words.values())) != len(TASKS):
        raise ValueError("Incomplete execution study")
    trials = {arm: {k: v.success for k, v in group.items()} for arm, group in groups.items()}
    arms = {
        arm: {
            **_summary(list(group.values())),
            "by_task": {task: _summary([r for r in group.values() if r.task == task]) for task in TASKS},
        }
        for arm, group in groups.items()
    }
    tests = {}
    for arm in ("guard", "request"):
        diff = paired_contrast(trials["scene"], trials[arm])
        diff["leave_one_task_out_pp"] = leave_one_task_out({k: trials["scene"][k] - trials[arm][k] for k in keys})
        for label, same in (("same_choice", True), ("different_choice", False)):
            pairs = [k for k in keys if (groups["scene"][k].policy == groups[arm][k].policy) == same]
            diff[label] = {
                "n": len(pairs),
                "up": sum(trials["scene"][k] > trials[arm][k] for k in pairs),
                "down": sum(trials["scene"][k] < trials[arm][k] for k in pairs),
            }
        tests[f"scene_vs_{arm}"] = diff
    ps = [t["p"] for t in tests.values()]
    for result, adjusted, passed in zip(tests.values(), holm_adjusted(ps), holm(ps), strict=True):
        result["holm_p"] = adjusted
        result["improved"] = bool(passed and result["diff_pp"] > 0)
    return {"arms": arms, "comparisons": tests}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--raw", type=Path, help="Snapshot's calibration folder")
    g.add_argument("--check", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--reference", type=Path, default=REFERENCE)
    args = p.parse_args()
    data = args.out / "trials.csv"
    source = args.out / "sources.json"
    summary = args.out / "summary.json"
    if args.check and not source.is_file():
        raise SystemExit(f"No iid{SEED} results have been released in {args.out}")
    history = json.loads((args.reference / "calibration.json").read_text())["iid18_policy"]
    if args.raw:
        rows, audit = extract(args.raw, args.reference)
        result = summarize(rows, history)
        args.out.mkdir(parents=True, exist_ok=True)
        write_csv(data, rows)
        audit["trials"] = file_digest(data)
        write_json(source, audit)
        write_json(summary, result)
    result = summarize(read_csv(data, Execution), history)
    if file_digest(data) != json.loads(source.read_text())["trials"] or result != json.loads(summary.read_text()):
        raise SystemExit("Online calibration report does not reproduce")
    print("Verified all three matched execution arms and paired comparisons.")


if __name__ == "__main__":
    main()
