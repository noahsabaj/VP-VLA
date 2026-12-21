"""Audit the matched, actually executed iid33 controller choices."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median

from vpvla.analysis import Run, holm
from vpvla.controllers.selector import TwoModelASM
from vpvla.controllers.support import geometric_choice, normalize_instruction
from vpvla.provenance import check_config, check_identity, file_digest
from vpvla.scenes import suite_tasks
from vpvla.schema import matched_keys

from .export import _csv, _json
from .online_setup import ARMS, BLOCKS, BUDGET, COUNT, SEED, models, schedule
from .score import _contrast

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
        run = Run.load(root / cfg.name)
        manifest = run.manifest
        if not manifest or run.name != cfg.name or not manifest.provenance:
            raise ValueError("Missing run manifest")
        meta = manifest.provenance
        cfg.policy.ckpt_path = manifest.config["policy"]["ckpt_path"]
        cfg.selector_path = manifest.config["selector_path"]
        check_config(manifest.config, cfg.to_dict(), ignore=set())
        if (
            meta["dirty"] is not False
            or meta["simulator"]["dirty"] is not False
            or meta["commit"] != manifest.git_commit
        ):
            raise ValueError("Expected a clean revision")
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
        if set(run.by_key) != {(t, i) for i in range(*BLOCKS[block]) for t in TASKS}:
            raise ValueError(f"Unexpected block at {cfg.name}")
        matched_keys(controls.setdefault(block, run.by_key), run.by_key, same_instruction=True)
        for key, r in sorted(run.by_key.items()):
            if r.layout_seed != SEED or not r.layout_per_episode or not r.layout_truth or not r.instruction:
                raise ValueError(f"Missing layout for {key}")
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
        diff = _contrast(trials["scene"], trials[arm])
        leave_out = [100 * mean(trials["scene"][k] - trials[arm][k] for k in keys if k[0] != task) for task in TASKS]
        diff["leave_one_task_out_pp"] = [round(min(leave_out), 3), round(max(leave_out), 3)]
        for label, same in (("same_choice", True), ("different_choice", False)):
            pairs = [k for k in keys if (groups["scene"][k].policy == groups[arm][k].policy) == same]
            diff[label] = {
                "n": len(pairs),
                "up": sum(trials["scene"][k] > trials[arm][k] for k in pairs),
                "down": sum(trials["scene"][k] < trials[arm][k] for k in pairs),
            }
        tests[f"scene_vs_{arm}"] = diff
    ps = [t["p"] for t in tests.values()]
    for result, passed in zip(tests.values(), holm(ps), strict=True):
        result["holm_p"] = min(1.0, max(2 * min(ps), result["p"]))
        result["improved"] = bool(passed and result["diff_pp"] > 0)
    return {"arms": arms, "comparisons": tests}


def load(path: Path):
    rows = []
    with path.open() as stream:
        for row in csv.DictReader(stream):
            for name in ("index", "success", "policy", "eligible"):
                row[name] = int(row[name])
            for name in ("policy_estimate", "planner_threshold", "wall_seconds"):
                row[name] = float(row[name]) if row[name] else None
            rows.append(Execution(**row))
    return rows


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
    history = json.loads((args.reference / "calibration.json").read_text())["iid18_policy"]
    if args.raw:
        rows, audit = extract(args.raw, args.reference)
        result = summarize(rows, history)
        args.out.mkdir(parents=True, exist_ok=True)
        _csv(data, rows)
        audit["trials"] = file_digest(data)
        _json(source, audit)
        _json(summary, result)
    audit = json.loads(source.read_text())
    if file_digest(data) != audit["trials"] or summarize(load(data), history) != json.loads(summary.read_text()):
        raise SystemExit("Online calibration report does not reproduce")
    print("Verified all three matched execution arms and paired comparisons.")


if __name__ == "__main__":
    main()
