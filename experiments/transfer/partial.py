"""Score the partial destination loss experiment independently of the four primary transfer tests."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from vpvla.analysis import Run, bootstrap_interval
from vpvla.controllers.selector import TwoModelASM
from vpvla.provenance import check_config, check_identity, file_digest
from vpvla.scenes import MissingDepth, suite_tasks

from .export import _csv, _json, paired
from .partial_config import LOSSES, ORDER, partial_runs
from .prepare import COUNT, SEED, configs
from .score import Trial

OUT = Path(__file__).with_name("diagnostics") / "partial"
KEYS = {(t, i) for t in suite_tasks("novel") for i in range(COUNT)}
ELIGIBLE = sorted(k for k in KEYS if k[0] not in MissingDepth.SCENE_TARGETS)
EXEMPT = sorted(KEYS - set(ELIGIBLE))


@dataclass(frozen=True)
class PartialTrial(Trial):
    visible: int = 0
    removed: int = 0
    pattern: str = "none"
    projected: int = 0
    error_mm: float | None = None
    shift_mm: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.projected not in (0, 1) or self.visible < 0 or not 0 <= self.removed <= self.visible:
            raise ValueError("Invalid mask or correction")
        if bool(self.projected) != (self.shift_mm is not None):
            raise ValueError("Missing or unexpected center shift")
        for x in (self.error_mm, self.shift_mm):
            if x is not None and (x < 0 or not np.isfinite(x)):
                raise ValueError("Invalid geometric measurement")


def measured(t: Trial, ctrl: dict, mode: str):
    if ctrl["missing_depth"] != mode or ctrl["target_depth_missing"] != (t.key in ELIGIBLE):
        raise ValueError(f"Wrong simulated intervention at {t.key}")
    mask = ctrl.get("first_target_dropout", {})
    features = ctrl["features"]
    return PartialTrial(
        **asdict(t),
        visible=mask.get("visible", 0),
        removed=mask.get("removed", 0),
        pattern=mask.get("pattern", "none"),
        projected=int(features.get("place_plane_used", False)),
        error_mm=1000 * ctrl["initial_place_error_xy"] if "initial_place_error_xy" in ctrl else None,
        shift_mm=1000 * features["place_plane_shift_m"] if "place_plane_shift_m" in features else None,
    )


def load_table(path):
    with path.open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != [f.name for f in fields(PartialTrial)]:
            raise ValueError("Unexpected measurement columns")
        for row in reader:
            for k in ("index", "planner", "policy", "feasible", "pregrasp", "visible", "removed", "projected"):
                row[k] = int(row[k])
            for k in ("p_planner", "p_policy", "valid_depth", "error_mm", "shift_mm"):
                row[k] = float(row[k]) if row[k] else None
            yield PartialTrial(**row)


def verified_arms(root: Path, transfer: Path, settings):
    actor = Run.load(transfer / "t5_vla")
    actor_cfg = next(
        r for r in configs(Path(actor.manifest.config["policy"]["ckpt_path"]), Path(), Path()) if r.name == actor.name
    )
    jobs = [(actor_cfg, actor)]
    jobs.extend((cfg, Run.load(root / cfg.name)) for cfg in settings)
    meta = {"runs": {}}
    reference = None
    for cfg, run in jobs:
        stamp = run.manifest
        if not stamp or run.name != cfg.name or run.by_key.keys() != KEYS:
            raise ValueError(f"Missing or unexpected run {cfg.name}")
        check_config(stamp.config, cfg.to_dict(), ignore=set())
        p = stamp.provenance
        if (
            p["dirty"] is not False
            or p["commit"] != stamp.git_commit
            or p["simulator"]["dirty"] is not False
            or p["simulator"] != actor.manifest.provenance["simulator"]
        ):
            raise ValueError(f"Wrong source for {run.name}")
        if any(
            r.layout_seed != SEED or not r.layout_per_episode or not r.layout_truth or not r.instruction
            for r in run.records
        ):
            raise ValueError("Unmeasured layout")
        meta["runs"][run.name] = {
            "commit": stamp.git_commit,
            "source": p["source_sha256"],
            "simulator": p["simulator"]["source_sha256"],
            "inputs": {k: x["sha256"] for k, x in p["inputs"].items()},
            "manifest": file_digest(run.path / "run.json"),
            "episodes": file_digest(run.path / "episodes.jsonl"),
        }
        if cfg.controller == "planner":
            if reference is not None:
                check_identity(reference, p)
            reference = p
    return {cfg.name: run for cfg, run in jobs}, meta


def extract(root: Path, transfer: Path, levels):
    settings = [c for c in partial_runs() if MissingDepth.PARTIAL[c.noise.missing_depth][1] * 100 in levels]
    runs, meta = verified_arms(root, transfer, settings)
    guard_path = transfer / "models/guarded.json"
    guard = TwoModelASM.load(guard_path)
    meta["guard"] = file_digest(guard_path)
    rows = []
    for cfg in settings:
        run = runs[cfg.name]
        for t in paired(guard, run, runs["t5_vla"], cfg.name):
            rows.append(measured(t, run.by_key[t.key].controller, cfg.noise.missing_depth))
    return rows, meta


def validate_mask(trial: PartialTrial, pattern: str, method: str, loss: int):
    if method == "raw" and trial.projected:
        raise ValueError("Plane correction in unmodified control")
    if trial.key in EXEMPT or (not trial.feasible and trial.pattern == "none"):
        if trial.visible or trial.removed or trial.pattern != "none":
            raise ValueError("Unexpected mask applied")
    elif (
        trial.visible <= 0
        or trial.removed != round(trial.visible * (loss / 100))
        or trial.pattern not in (("scatter",) if pattern == "scatter" else ("left", "right"))
    ):
        raise ValueError("Mask violates fixed pattern or count")


def paired_effect(delta: dict):
    if delta.keys() != set(ELIGIBLE):
        raise ValueError("Incomplete outcome contrast")
    values = np.array([delta[k] for k in ELIGIBLE], float)
    lo, hi = bootstrap_interval(values, np.array([t for t, _ in ELIGIBLE]), draws=10000, seed=0)
    return {
        "diff_pp": round(100 * float(values.mean()), 4),
        "ci_pp": [round(100 * x, 4) for x in (lo, hi)],
        "positive": int((values > 0).sum()),
        "negative": int((values < 0).sum()),
    }


def cell_summary(group, matched):
    rows = [group[k] for k in ELIGIBLE]
    return {
        "success": sum(r.planner for r in rows),
        "per_task": {t: sum(r.planner for r in rows if r.task == t) for t in sorted({r.task for r in rows})},
        "exempt_success": sum(group[k].planner for k in EXEMPT),
        "applied": sum(r.removed > 0 for r in rows),
        "corrected": sum(r.projected for r in rows),
        "mean_valid_pct": round(100 * sum(r.valid_depth for r in rows) / len(rows), 4),
        "below_threshold": sum(r.valid_depth < 0.30 for r in rows),
        "median_error_mm": round(float(np.median([group[k].error_mm for k in matched])), 4) if matched else None,
    }


def score_level(cells: dict):
    raw, side = cells["scatter_raw"], cells["side_raw"]
    scatter_fix, side_fix = cells["scatter_plane"], cells["side_plane"]
    matched = [k for k in ELIGIBLE if all(c[k].error_mm is not None for c in cells.values())]

    def delta(new, base):
        return {k: new[k].planner - base[k].planner for k in ELIGIBLE}

    effect_side, effect_scatter = delta(side_fix, side), delta(scatter_fix, raw)
    # The renderer can change a boundary pixel across resets. Retain every trial
    # in the main contrasts and separately check the exact-count subset.
    span = {k: max(c[k].visible for c in cells.values()) - min(c[k].visible for c in cells.values()) for k in ELIGIBLE}
    exact = [k for k in ELIGIBLE if not span[k] and len({c[k].removed for c in cells.values()}) == 1]
    results = {
        "eligible": len(ELIGIBLE),
        "exempt": len(EXEMPT),
        "matched_error_n": len(matched),
        "same_mask_count": len(exact),
        "same_count_successes": {name: sum(c[k].planner for k in exact) for name, c in cells.items()},
        "max_visible_pixel_difference": max(span.values()),
        "policy_success": sum(raw[k].policy for k in ELIGIBLE),
        "cells": {name: cell_summary(c, matched) for name, c in cells.items()},
        "scatter_minus_side": paired_effect(delta(raw, side)),
        "correction_side": paired_effect(effect_side),
        "correction_scatter": paired_effect(effect_scatter),
        "interaction": paired_effect({k: effect_side[k] - effect_scatter[k] for k in ELIGIBLE}),
    }
    for pattern in ("scatter", "side"):
        original = cells[pattern + "_raw"]
        fixed = cells[pattern + "_plane"]
        if any(original[k].pattern != fixed[k].pattern for k in ELIGIBLE if original[k].visible and fixed[k].visible):
            raise ValueError("Intervention side changed")
        results[pattern + "_routing"] = {}
        for rule in ("A", "F", "G"):
            score = {k: original[k].outcome(rule) for k in ELIGIBLE}
            results[pattern + "_routing"][rule] = {
                "success": sum(score.values()),
                "switched": sum(not original[k].uses_planner(rule) for k in ELIGIBLE),
                "plane_minus_router": paired_effect({k: fixed[k].planner - score[k] for k in ELIGIBLE}),
            }
    return results


def summarize(rows, levels=LOSSES):
    buckets = defaultdict(dict)
    rgb = {}
    side = {}
    for r in rows:
        if r.key in buckets[r.condition]:
            raise ValueError("Duplicate measurement")
        identity = (r.policy, r.instruction)
        if rgb.setdefault(r.key, identity) != identity:
            raise ValueError("Policy or instruction changed across conditions")
        if r.pattern in ("left", "right") and side.setdefault(r.key, r.pattern) != r.pattern:
            raise ValueError("Inconsistent side across doses")
        buckets[r.condition][r.key] = r
    if len(buckets) != len(levels) * len(ORDER) or any(g.keys() != KEYS for g in buckets.values()):
        raise ValueError("Incomplete set of partial-depth trials")
    report = {}
    for pct in levels:
        cells = {}
        for pattern, method in ORDER:
            name = f"target_{pattern}_{pct}_{method}"
            if name not in buckets:
                raise ValueError("Missing depth condition")
            for trial in buckets[name].values():
                validate_mask(trial, pattern, method, pct)
            cells[pattern + "_" + method] = buckets[name]
        report[str(pct)] = score_level(cells)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--primary-only", action="store_true", help="Process 80 percent loss separately while controls run")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--raw", type=Path, help="Snapshot folder containing both partial/ and transfer/")
    group.add_argument("--check", action="store_true")
    args = p.parse_args()
    levels = LOSSES[:1] if args.primary_only else LOSSES
    paths = args.out
    if args.primary_only:
        paths = paths / "primary"
    if args.raw:
        rows, meta = extract(args.raw / "partial", args.raw / "transfer", levels)
        report = summarize(rows, levels)
        paths.mkdir(parents=True, exist_ok=True)
        _csv(paths / "trials.csv", rows)
        _json(paths / "summary.json", report)
        meta["trials"] = file_digest(paths / "trials.csv")
        _json(paths / "sources.json", meta)
    if file_digest(paths / "trials.csv") != json.loads((paths / "sources.json").read_text())["trials"]:
        raise SystemExit("Partial depth table checksum mismatch")
    actual = summarize(load_table(paths / "trials.csv"), levels)
    if actual != json.loads((paths / "summary.json").read_text()):
        raise SystemExit("Stale partial depth contrasts")
    print(f"Verified {len(KEYS) * len(ORDER) * len(levels)} partial-depth trials.")


if __name__ == "__main__":
    main()
