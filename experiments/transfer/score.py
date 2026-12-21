"""Score compact matched records without simulator, model weights, or access to the lab."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, fields
from pathlib import Path

from vpvla.analysis import compare_arms, holm
from vpvla.scenes import suite_tasks

from . import first_look
from .prepare import COUNT, ONLINE_COUNT, SUITES
from .switching import Switch, contrast, describe

PRIMARY = (
    ("t5_harsh", "A"),
    ("t1_harsh", "F"),
    ("t2_harsh", "L"),
    ("t5_miss", "planner"),
)
CELLS = ("t1_clean", "t1_harsh", "t2_clean", "t2_harsh", "t5_clean", "t5_harsh", "t5_miss")
ROUTERS = ("A", "F", "L", "G")


@dataclass(frozen=True)
class Trial:
    """Two measured outcomes and observable pre-motion inputs. No true noise label is used for routing."""

    condition: str
    task: str
    index: int
    planner: int
    policy: int
    feasible: int
    pregrasp: int
    valid_depth: float
    p_planner: float
    p_policy: float
    support: str
    instruction: str = ""

    @property
    def key(self) -> tuple[str, int]:
        return (self.task, self.index)

    def __post_init__(self):
        if self.support not in ("wording", "move", "none"):
            raise ValueError("Unrecognized support")
        if any(x not in (0, 1) for x in (self.planner, self.policy, self.feasible, self.pregrasp)):
            raise ValueError("Expected binary measurements")
        if not all(0 <= x <= 1 for x in (self.valid_depth, self.p_planner, self.p_policy)):
            raise ValueError("Invalid predicted probability or depth fraction")

    def uses_planner(self, router: str) -> bool:
        learned = bool(self.feasible and self.p_planner >= self.p_policy)
        geometry = bool(self.feasible and self.pregrasp and self.valid_depth >= 0.30)
        return {
            "A": learned,
            "F": geometry,
            "L": learned if self.support == "wording" else geometry,
            "G": learned if self.support != "none" else geometry,
        }[router]

    def outcome(self, arm: str) -> int:
        if arm == "planner":
            return self.planner
        if arm == "policy":
            return self.policy
        if arm == "union":
            return max(self.planner, self.policy)
        return self.planner if self.uses_planner(arm) else self.policy


@dataclass(frozen=True)
class OnlineTrial:
    task: str
    index: int
    guard: int
    chose_planner: int
    episode_prompt: int
    atomic_prompt: int
    episode_segments: int
    atomic_segments: int

    @property
    def key(self) -> tuple[str, int]:
        return (self.task, self.index)

    def __post_init__(self):
        if any(x not in (0, 1) for x in (self.guard, self.chose_planner, self.episode_prompt, self.atomic_prompt)):
            raise ValueError("Expected binary measurements")
        if min(self.episode_segments, self.atomic_segments) < 0:
            raise ValueError("Invalid activation counts")


def load_csv(path: Path, record_type: type) -> list:
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != [f.name for f in fields(record_type)]:
            raise ValueError(f"Unexpected columns in {path}")
        return [record_type(**{k: _parse(k, v) for k, v in row.items()}) for row in rows]


def _parse(name: str, value: str):
    if name in ("condition", "task", "support", "instruction"):
        return value
    return float(value) if name in ("p_planner", "p_policy", "valid_depth") else int(value)


def _contrast(a: dict, b: dict, *, clustered: bool = False) -> dict:
    if a.keys() != b.keys():
        raise ValueError("Unpaired trial keys")
    comp = compare_arms(a, b, unit_mode="index" if clustered else "episode")
    if comp.n_episodes != len(a):
        raise ValueError("Incomplete index clusters")
    return {
        "diff_pp": round(comp.diff * 100, 3),
        "ci_pp": [round(100 * comp.ci_low, 3), round(100 * comp.ci_high, 3)],
        "up": comp.units_up,
        "down": comp.units_down,
        "units": comp.n_units,
        "p": comp.p_value,
    }


def _outcomes(trials: list[Trial], arm: str) -> dict:
    return {t.key: t.outcome(arm) for t in trials}


def _counts(trials: list[Trial]) -> dict:
    result = {
        "n": len(trials),
        "successes": {arm: sum(t.outcome(arm) for t in trials) for arm in ("planner", "policy", *ROUTERS, "union")},
        "support": dict(Counter(t.support for t in trials)),
        "routes": {},
    }
    for arm in ROUTERS:
        switched = [t for t in trials if not t.uses_planner(arm)]
        result["routes"][arm] = {
            "to_policy": len(switched),
            "rescues": sum(t.policy > t.planner for t in switched),
            "losses": sum(t.policy < t.planner for t in switched),
        }
    return result


def summarize(trials: list[Trial], *, clustered: bool) -> dict:
    if len({t.key for t in trials}) != len(trials) or not trials:
        raise ValueError("Duplicate or empty matched trials")
    tasks = sorted({t.task for t in trials})
    result = _counts(trials)
    result["by_task"] = {task: _counts([t for t in trials if t.task == task]) for task in tasks}
    result["G_vs"] = {}
    for arm in ("planner", "policy", "A", "F", "L"):
        stats = _contrast(_outcomes(trials, "G"), _outcomes(trials, arm), clustered=clustered)
        if len(tasks) > 1 and not clustered:
            gaps = []
            for task in tasks:
                others = [t for t in trials if t.task != task]
                gaps.append(100 * sum(t.outcome("G") - t.outcome(arm) for t in others) / len(others))
            stats["leave_one_task_out_pp"] = [round(min(gaps), 3), round(max(gaps), 3)]
        result["G_vs"][arm] = stats
    return result


def _require_keys(rows, suite: str, count: int):
    expected = {(name, i) for name in suite_tasks(SUITES[suite][0]) for i in range(count)}
    if len(rows) != len(expected) or {t.key for t in rows} != expected:
        raise ValueError(f"Missing, extra or duplicated trials in {suite}. Expected {len(expected)}.")


def online_checks(rows: list[OnlineTrial], reference: list[Trial]) -> dict:
    _require_keys(rows, "t5", ONLINE_COUNT)
    replay = {t.key: t for t in reference}
    if not all(row.key in replay for row in rows):
        raise ValueError("Missing offline match")

    def arm(attr):
        return {r.key: getattr(r, attr) for r in rows}

    g = {r.key: replay[r.key].outcome("G") for r in rows}
    return {
        "n": len(rows),
        "guard_successes": sum(arm("guard").values()),
        "replay_successes": sum(g.values()),
        "choice_disagreements": sum(r.chose_planner != replay[r.key].uses_planner("G") for r in rows),
        "outcome_disagreements": sum(r.guard != g[r.key] for r in rows),
        "guard_vs_replay": _contrast(arm("guard"), g),
        "episode_successes": sum(arm("episode_prompt").values()),
        "atomic_successes": sum(arm("atomic_prompt").values()),
        "episode_activations": sum(r.episode_segments for r in rows),
        "atomic_activations": sum(r.atomic_segments for r in rows),
        "atomic_vs_episode": _contrast(arm("atomic_prompt"), arm("episode_prompt")),
    }


def word_pairs(first: dict, second: dict):
    """Exploratory paired turnover. An exact tie in the two margins can conceal changes in both directions."""
    if not first or first.keys() != second.keys():
        raise ValueError("Missing matched wording trial")

    def changes(keys):
        counts = Counter((first[k], second[k]) for k in keys)
        return {"both": counts[1, 1], "neither": counts[0, 0], "gains": counts[0, 1], "losses": counts[1, 0]}

    stats = _contrast(second, first, clustered=True)
    return {
        **changes(first),
        "diff_pp": stats["diff_pp"],
        "ci_pp": stats["ci_pp"],
        "by_task": {t: changes([k for k in first if k[0] == t]) for t in sorted({k[0] for k in first})},
    }


def score(trials: list[Trial], online: list[OnlineTrial] | None = None) -> dict:
    groups = defaultdict(list)
    policies = {}
    for t in trials:
        if t.condition not in CELLS:
            raise ValueError(f"Unknown condition {t.condition}")
        suite = t.condition.split("_")[0]
        if policies.setdefault((suite, t.key), t.policy) != t.policy:
            raise ValueError(f"Inconsistent shared RGB outcome at {t.key}")
        groups[t.condition].append(t)
    cells = {}
    for name, rows in groups.items():
        suite = name.split("_")[0]
        _require_keys(rows, suite, COUNT)
        cells[name] = summarize(rows, clustered=suite != "t5")
    missing = sorted(set(CELLS) - set(cells))
    result = {"missing": missing, "cells": cells, "primary": {}, "online": None}
    if all(f"t{s}_{c}" in groups for s in (1, 2) for c in ("clean", "harsh")):
        result["word_pairs"] = {}
        for level, arm in (
            ("clean", "policy"),
            ("clean", "planner"),
            ("harsh", "planner"),
            ("clean", "G"),
            ("harsh", "G"),
        ):
            label = "policy" if arm == "policy" else f"{arm}_{level}"
            a, b = (_outcomes(groups[f"t{s}_{level}"], arm) for s in (1, 2))
            result["word_pairs"][label] = word_pairs(a, b)
    if all(cell in cells for cell, _ in PRIMARY):
        parts = [cells[cell]["G_vs"][arm] for cell, arm in PRIMARY]
        ps = [x["p"] for x in parts]
        adjust = 0.0
        for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
            adjust = max(adjust, min(1.0, (len(ps) - rank) * ps[i]))
            cell, arm = PRIMARY[i]
            result["primary"][f"{cell}_G_vs_{arm}"] = {
                **parts[i],
                "holm_p": adjust,
                "pass": bool(holm(ps)[i] and parts[i]["diff_pp"] > 0),
            }
    if "t5_harsh" in groups and "t5_miss" in groups:
        a = {
            name: [
                Switch(t.task, t.index, t.planner, t.policy, not t.feasible, t.p_planner, t.p_policy)
                for t in groups[name]
            ]
            for name in ("t5_harsh", "t5_miss")
        }
        result["switching"] = {name: describe(rows) for name, rows in a.items()}
        result["switching"]["t5_miss_minus_harsh"] = contrast(a["t5_harsh"], a["t5_miss"])
    if online is not None:
        result["online"] = online_checks(online, groups["t5_harsh"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true", help="Require all cells and reproduce the committed summary")
    args = parser.parse_args()
    online = args.directory / "online.csv"
    trials = load_csv(args.directory / "paired.csv", Trial)
    report = score(trials, load_csv(online, OnlineTrial) if online.exists() else None)
    if args.check:
        if report["missing"] or report["online"] is None or not report["primary"]:
            raise SystemExit("Incomplete transfer report")
        if json.loads((args.directory / "summary.json").read_text()) != report:
            raise SystemExit("Summary does not reproduce from the released trials")
        first_look.verify(args.directory, trials)
        print(f"Verified {len(trials)} first looks, paired results, Holm tests and online checks.")
    else:
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
