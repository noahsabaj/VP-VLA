"""Score the paired-camera stress test without releasing any camera images or masks."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.transfer.export import _csv, _json, paired
from experiments.transfer.score import Trial
from vpvla.analysis import Run, bootstrap_interval
from vpvla.analysis.stats import mcnemar
from vpvla.controllers.selector import TwoModelASM
from vpvla.provenance import check_config, check_identity, file_digest
from vpvla.schema import make_episode_key, matched_keys

from .cleargrasp import ARCHIVE_SHA256
from .patterns import CONDITIONS, ELIGIBLE, EXEMPT, KEYS, SEED, assignment, jobs

OUT = Path(__file__).with_name("stress")
PRIOR = Path(__file__).resolve().parents[2] / "paper/data/transfer"
ARMS = [name for name in CONDITIONS if name != "rgb"]


@dataclass(frozen=True)
class SensorTrial(Trial):
    frame: str = ""
    observed: int = 0
    visible: int = 0
    removed: int = 0
    unresolved: int = 0
    censored: int = 0
    paired: int = 0
    projected: int = 0
    error_mm: float | None = None

    def __post_init__(self):
        super().__post_init__()
        counts = self.removed, self.unresolved, self.censored, self.paired
        if (
            self.condition not in ARMS
            or self.observed not in (0, 1)
            or self.projected not in (0, 1)
            or (self.projected and not self.condition.endswith("_plane"))
            or min(counts) < 0
            or self.censored > self.removed
            or self.unresolved + self.removed + self.paired != self.visible
            or (self.visible and not self.observed)
            or (self.error_mm is not None and (self.error_mm < 0 or not math.isfinite(self.error_mm)))
        ):
            raise ValueError("Invalid observation counts or center estimate")

    def after_repair(self) -> bool:
        """Use only observed geometry, never the template, task, fault label or final outcome."""
        return bool(self.feasible and self.pregrasp and (self.valid_depth >= 0.3 or self.projected))


def observation(trial: Trial, data: dict, frames: dict) -> SensorTrial:
    mask = data.get("first_target_dropout", {})
    expected = frames.get(make_episode_key(trial.task, SEED, True, trial.index), "")
    if (
        data["target_depth_missing"] != bool(expected)
        or data["missing_depth"] != "paired_" + trial.condition.split("_")[0]
        or (expected and trial.feasible and not mask)
        or (mask and (mask["pattern"] != expected or mask["signed"] != trial.condition.startswith("signed")))
    ):
        raise ValueError(f"Wrong frame or intervention for {trial.key}")
    return SensorTrial(
        **asdict(trial),
        frame=expected,
        observed=int(bool(mask)),
        **{name: mask.get(name, 0) for name in ("visible", "removed", "censored", "unresolved", "paired")},
        projected=int(data.get("features", {}).get("place_plane_used", False)),
        error_mm=1000 * data["initial_place_error_xy"] if "initial_place_error_xy" in data else None,
    )


def extract(root: Path):
    reference = json.loads((PRIOR / "provenance.json").read_text())["sha256"]
    guard = TwoModelASM.load(PRIOR / "guarded.json")
    if file_digest(PRIOR / "guarded.json") != reference["guarded"]:
        raise ValueError("Changed original selector")
    audit = {"runs": {}, "archive": ARCHIVE_SHA256, "guard": reference["guarded"]}
    runs = {}
    original = None
    for template in jobs(Path("checkpoint")):
        run = Run.load(root / template.name)
        stamp = run.manifest
        if not stamp or run.name != template.name or set(run.by_key) != set(KEYS) or len(run.records) != len(KEYS):
            raise ValueError(f"Incomplete {template.name}")
        if template.controller == "vla":
            template.policy.ckpt_path = stamp.config["policy"]["ckpt_path"]
        check_config(stamp.config, template.to_dict(), ignore=set())
        p = stamp.provenance
        if (
            p["dirty"] is not False
            or p["commit"] != stamp.git_commit
            or p["simulator"]["dirty"] is not False
            or p["simulator"]["source_sha256"] != reference["simulator"]
            or any(
                not r.layout_truth or not r.layout_per_episode or r.layout_seed != SEED or not r.instruction
                for r in run.records
            )
        ):
            raise ValueError("Wrong simulator, revision or layout")
        for key in ("commit", "source_sha256"):
            if audit.setdefault(key, p[key]) != p[key]:
                raise ValueError("Mixed experiment revisions")
        inputs = {k: v["sha256"] for k, v in p["inputs"].items()}
        if template.controller == "planner":
            if "depth_bank" not in inputs:
                raise ValueError("Depth archive missing from provenance")
            if original is not None:
                check_identity(original, p)
            original = p
        elif any(inputs.get(k) != reference[k] for k in ("config.yaml", "checkpoint", "dataset_statistics.json")):
            raise ValueError("Changed action policy inputs")
        audit["runs"][run.name] = {
            "manifest": file_digest(run.path / "run.json"),
            "episodes": file_digest(run.path / "episodes.jsonl"),
            "inputs": inputs,
        }
        runs[run.name.removeprefix("sensor_")] = run
    actor = runs["rgb"]
    frames = assignment()
    rows = []
    for arm in ARMS:
        run = runs[arm]
        matched_keys(actor.by_key, run.by_key, same_instruction=True)
        for trial in paired(guard, run, actor, arm):
            rows.append(observation(trial, run.by_key[trial.key].controller, frames))
    return rows, audit


def load(path: Path):
    with path.open() as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [field.name for field in fields(SensorTrial)]:
            raise ValueError("Unexpected stress table columns")
        for row in reader:
            for k in row.keys() - {"task", "condition", "support", "instruction", "frame"}:
                if k in ("valid_depth", "p_planner", "p_policy", "error_mm"):
                    row[k] = float(row[k]) if row[k] else None
                else:
                    row[k] = int(row[k])
            yield SensorTrial(**row)


def effect(changes):
    if len(changes) != len(ELIGIBLE):
        raise ValueError("Missing matched layout")
    ci = bootstrap_interval(np.array(changes, float), np.array([k[0] for k in ELIGIBLE]), draws=10000, seed=0)
    return {
        "diff_pp": round(100 * mean(changes), 4),
        "ci_pp": [round(100 * float(x), 4) for x in ci],
        "up": sum(v > 0 for v in changes),
        "down": sum(v < 0 for v in changes),
    }


def summarize(rows):
    frames = assignment()
    cells = {arm: {} for arm in ARMS}
    control = {}
    for r in rows:
        expected = frames.get(make_episode_key(r.task, SEED, True, r.index), "")
        identity = (r.policy, r.instruction)
        if (
            r.frame != expected
            or not r.instruction
            or r.key in cells[r.condition]
            or control.setdefault(r.key, identity) != identity
            or (not expected and r.observed)
            or (expected and r.feasible and not r.observed)
        ):
            raise ValueError("Duplicate trial or unmatched camera, instruction or policy outcome")
        cells[r.condition][r.key] = r
    if any(set(group) != set(KEYS) for group in cells.values()):
        raise ValueError("Incomplete camera study")
    measured = [k for k in ELIGIBLE if all(c[k].error_mm is not None for c in cells.values())]
    result = {
        "eligible": len(ELIGIBLE),
        "exempt": len(EXEMPT),
        "matched_center_n": len(measured),
        "same_counts": sum(
            all(c[k].observed for c in cells.values())
            and len({(c[k].visible, c[k].removed) for c in cells.values()}) == 1
            for k in ELIGIBLE
        ),
        "exempt_success": {
            **{arm: sum(c[k].planner for k in EXEMPT) for arm, c in cells.items()},
            "rgb": sum(control[k][0] for k in EXEMPT),
        },
        "observations": {},
    }
    for arm, group in cells.items():
        part = [group[k] for k in ELIGIBLE]
        result["observations"][arm] = {
            **{
                name: sum(getattr(r, name) for r in part)
                for name in ("visible", "removed", "unresolved", "censored", "paired", "projected", "observed")
            },
            "median_error_mm": round(median(group[k].error_mm for k in measured), 4) if measured else None,
            "mean_valid_pct": round(100 * mean(r.valid_depth for r in part), 4),
        }
    gains = {}
    for mode in ("gaps", "signed"):
        raw = cells[mode + "_raw"]
        plane = cells[mode + "_plane"]
        decisions = {
            "guard": {k: raw[k].uses_planner("G") for k in ELIGIBLE},
            "repaired": {k: plane[k].after_repair() for k in ELIGIBLE},
        }
        outcomes = {
            "rgb": {k: raw[k].policy for k in ELIGIBLE},
            "raw": {k: raw[k].planner for k in ELIGIBLE},
            "plane": {k: plane[k].planner for k in ELIGIBLE},
            "guard": {k: raw[k].outcome("G") for k in ELIGIBLE},
            "repaired": {k: plane[k].planner if decisions["repaired"][k] else plane[k].policy for k in ELIGIBLE},
        }

        def subset(keys, outcomes=outcomes):
            return {"n": len(keys), **{arm: sum(group[k] for k in keys) for arm, group in outcomes.items()}}

        # Post hoc decomposition. Hold the actual repair decisions fixed, then
        # replace the corrected planner outcomes with the paired raw outcomes.
        fixed = {k: raw[k].planner if decisions["repaired"][k] else raw[k].policy for k in ELIGIBLE}
        lower = {k: bool(raw[k].feasible and raw[k].pregrasp and raw[k].valid_depth >= 0.1) for k in ELIGIBLE}
        routing = [fixed[k] - outcomes["guard"][k] for k in ELIGIBLE]
        center = [outcomes["repaired"][k] - fixed[k] for k in ELIGIBLE]
        check = {
            "lower_cutoff_successes": sum(raw[k].planner if lower[k] else raw[k].policy for k in ELIGIBLE),
            "lower_choice_mismatches": sum(lower[k] != decisions["repaired"][k] for k in ELIGIBLE),
            "fixed_choices_raw_plan": sum(fixed.values()),
            "changed_choices": sum(decisions["guard"][k] != decisions["repaired"][k] for k in ELIGIBLE),
            "net_from_choices": sum(routing),
            "net_from_center": sum(center),
            "choice_change": effect(routing),
            "center_change": effect(center),
        }
        report = {
            "successes": subset(ELIGIBLE),
            "sensitivity": check,
            "switches": {k: len(ELIGIBLE) - sum(v.values()) for k, v in decisions.items()},
            "by_camera": {
                cam: subset([k for k in ELIGIBLE if raw[k].frame.startswith(cam + "_")]) for cam in ("d415", "d435")
            },
            "by_task": {t: subset([k for k in ELIGIBLE if k[0] == t]) for t in sorted({k[0] for k in ELIGIBLE})},
        }
        for a, b in (("plane", "raw"), ("repaired", "guard"), ("repaired", "raw"), ("repaired", "plane")):
            differences = [outcomes[a][k] - outcomes[b][k] for k in ELIGIBLE]
            report[f"{a}_minus_{b}"] = effect(differences)
            if a == "plane":
                # Sparse, one-direction changes can have a bootstrap interval
                # excluding zero even when a two-sided paired test does not.
                _, _, p = mcnemar(
                    np.array([outcomes[b][k] for k in ELIGIBLE]), np.array([outcomes[a][k] for k in ELIGIBLE])
                )
                report["sensitivity"]["paired_plane_vs_raw_p"] = p
                gains[mode] = differences
        result[mode] = report
    result["correction_signed_minus_gaps"] = effect([x - y for x, y in zip(gains["signed"], gains["gaps"], strict=True)])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--raw", type=Path, help="Snapshot's sensor directory")
    mode.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    table = args.out / "trials.csv"
    sources = args.out / "sources.json"
    summary = args.out / "summary.json"
    if args.raw:
        rows, audit = extract(args.raw)
        result = summarize(rows)
        args.out.mkdir(parents=True, exist_ok=True)
        _csv(table, rows)
        audit["trials"] = file_digest(table)
        _json(sources, audit)
        _json(summary, result)
    if file_digest(table) != json.loads(sources.read_text())["trials"] or summarize(load(table)) != json.loads(
        summary.read_text()
    ):
        raise SystemExit("Stale empirical sensor results")
    print("Verified paired image assignments, eligibility and measured outcomes.")


if __name__ == "__main__":
    main()
