"""Attribute measured client delays and distinguish controller diagnostics from final goals."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from vpvla.analysis import Run
from vpvla.provenance import file_digest
from vpvla.scenes import suite_tasks

from .export import _json

SERVICES = ("sam", "vlm", "vla")
DATA = Path(__file__).resolve().parents[2] / "paper/data/transfer"
OUT = Path(__file__).with_name("diagnostics") / "execution"


def extract(snapshot: Path, source: dict):
    for name, meta in source.items():
        run = Run.load(snapshot / name)
        if meta["episodes"] != file_digest(run.path / "episodes.jsonl") or meta["manifest"] != file_digest(
            run.path / "run.json"
        ):
            raise ValueError(f"Unrecognized transfer input {name}")
        for key, r in sorted(run.by_key.items()):
            row = dict(
                run=name,
                task=key[0],
                index=key[1],
                success=int(r.success),
                steps=r.steps,
                seconds=r.wall_seconds,
                controller_seconds=r.controller_seconds,
                failure=r.controller.get("failure") or "",
                choice=r.controller.get("selector", {}).get("choice", ""),
                ever_grasped=int(r.episode_stats.get("is_src_obj_grasped", -1)),
            )
            if run.name in ("t1_vla", "t2_vla") and row["ever_grasped"] == -1:
                raise ValueError("Missing standard task grasp record")
            if r.model_calls.keys() - set(SERVICES):
                raise ValueError("Unexpected service")
            for service in SERVICES:
                calls = r.model_calls.get(service, {})
                row[service + "_calls"] = calls.get("calls", 0)
                row[service + "_seconds"] = calls.get("seconds", 0)
            yield row


def summarize(records, source):
    groups = defaultdict(dict)
    for row in records:
        r = {**row}
        for k in ("index", "steps", "success", "ever_grasped", *(s + "_calls" for s in SERVICES)):
            r[k] = int(r[k])
        for k in ("seconds", "controller_seconds", *(s + "_seconds" for s in SERVICES)):
            r[k] = float(r[k])
            if not math.isfinite(r[k]) or r[k] < 0:
                raise ValueError("Expected nonnegative time")
        if any(r[s + "_calls"] < 0 or (r[s + "_calls"] == 0 and r[s + "_seconds"]) for s in SERVICES):
            raise ValueError("Invalid request counts")
        key = r["task"], r["index"]
        group = groups[r["run"]]
        if (
            key in group
            or r["success"] not in (0, 1)
            or r["ever_grasped"] not in (-1, 0, 1)
            or r["steps"] <= 0
            or not r["seconds"]
            or r["controller_seconds"] > r["seconds"] + 1e-6
            or (r["run"] == "t5_guarded" and r["choice"] not in ("planner", "vla"))
        ):
            raise ValueError("Duplicate or invalid timing observation")
        group[key] = r
    if groups.keys() != source.keys():
        raise ValueError("Missing timing arm")
    result = {}
    for name, group in groups.items():
        n = source[name]["n"]
        tasks = suite_tasks("novel" if name.startswith("t5") else "simpler")
        if len(group) != n or set(group) != {(t, i) for t in tasks for i in range(n // len(tasks))}:
            raise ValueError("Wrong task or layout count")
        rows = list(group.values())

        def total(k, rows=rows):
            return math.fsum(r[k] for r in rows)

        steps = int(total("steps"))
        wall = total("seconds")
        failed = [r for r in rows if not r["success"]]
        report = {
            "n": n,
            "steps": steps,
            "successful": n - len(failed),
            "mean_episode_s": round(wall / n, 4),
            "mean_per_step_ms": round(1000 * wall / steps, 4),
            "controller_s_per_episode": round(total("controller_seconds") / n, 4),
            "failures": dict(Counter(r["failure"] or "no recorded error" for r in failed)),
            "success_with_error": sum(bool(r["failure"]) and r["success"] for r in rows),
            "services": {},
        }
        for s in SERVICES:
            count = int(total(s + "_calls"))
            seconds = total(s + "_seconds")
            report["services"][s] = {
                "calls": count,
                "mean_per_call_ms": round(1000 * seconds / count, 4) if count else None,
                "mean_per_step_ms": round(1000 * seconds / steps, 4),
                "mean_per_episode_s": round(seconds / n, 4),
            }
        if name in ("t1_vla", "t2_vla"):
            report["grasp_in_failed_episodes"] = {}
            for t in tasks:
                per = [r["ever_grasped"] for r in failed if r["task"] == t]
                if -1 in per:
                    raise ValueError("Missing grasp event")
                report["grasp_in_failed_episodes"][t] = {"failed": len(per), "grasp": sum(per)}
        if name == "t5_guarded":
            report["controller_choices"] = dict(Counter(r["choice"] for r in rows))
        result[name] = report
    return result


def check_outcomes(records: list[dict]) -> None:
    """Reconcile every measured timing row with the released outcome of that execution."""
    expected = {}
    with (DATA / "paired.csv").open() as file:
        for row in csv.DictReader(file):
            suite, depth = row["condition"].split("_")
            key = row["task"], int(row["index"])
            expected[f"{suite}_plan_{depth}", key] = int(row["planner"])
            if expected.setdefault((f"{suite}_vla", key), int(row["policy"])) != int(row["policy"]):
                raise ValueError("Repeated RGB outcome changed")
    choices = {}
    with (DATA / "online.csv").open() as file:
        for row in csv.DictReader(file):
            key = row["task"], int(row["index"])
            choices[key] = "planner" if int(row["chose_planner"]) else "vla"
            for run, col in (
                ("guarded", "guard"),
                ("prompt_atomic", "atomic_prompt"),
                ("prompt_episode", "episode_prompt"),
            ):
                expected[f"t5_{run}", key] = int(row[col])
    observed = {}
    for row in records:
        key = row["task"], int(row["index"])
        if row["run"] == "t5_guarded" and choices[key] != row["choice"]:
            raise ValueError("Recorded choice differs from online comparison")
        observed[row["run"], key] = int(row["success"])
    if observed != expected or len(records) != len(expected):
        raise ValueError("Timing measurements do not match released outcomes")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    method = p.add_mutually_exclusive_group(required=True)
    method.add_argument("--raw", type=Path)
    method.add_argument("--check", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    source = json.loads((DATA / "provenance.json").read_text())["runs"]
    path = args.out / "calls.csv"
    output = args.out / "summary.json"
    if args.raw:
        records = list(extract(args.raw, source))
        check_outcomes(records)
        result = summarize(records, source)
        args.out.mkdir(exist_ok=True, parents=True)
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        _json(output, {"sha256": file_digest(path), "runs": result})
    with path.open() as stream:
        records = list(csv.DictReader(stream))
        check_outcomes(records)
        report = summarize(records, source)
    if {"sha256": file_digest(path), "runs": report} != json.loads(output.read_text()):
        raise SystemExit("Changed timing or failure summaries")
    print(f"Verified client timings and outcomes for {sum(r['n'] for r in report.values())} executed episodes.")


if __name__ == "__main__":
    main()
