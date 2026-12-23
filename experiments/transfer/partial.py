"""Score the partial destination loss experiment independently of the four primary transfer tests."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from experiments.common import load_verified, paired_effect, read_csv, write_csv, write_json
from vpvla.controllers.selector import TwoModelASM
from vpvla.provenance import check_identity, file_digest
from vpvla.scenes import MissingDepth, suite_tasks

from .export import paired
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


def verified_arms(root: Path, transfer: Path, settings):
    actor = next(c for c in configs(Path(), Path(), Path()) if c.name == "t5_vla")
    runs = {}
    meta = {"runs": {}}
    reference = None
    for folder, cfg in ((transfer, actor), *((root, cfg) for cfg in settings)):
        run = runs[cfg.name] = load_verified(folder / cfg.name, cfg, seed=SEED, keys=KEYS)
        stamp = run.manifest
        p = stamp.provenance
        if p["simulator"] != runs[actor.name].manifest.provenance["simulator"]:
            raise ValueError(f"Wrong source for {run.name}")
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
    return runs, meta


def extract(root: Path, transfer: Path):
    settings = partial_runs()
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


def effect(delta: dict):
    if delta.keys() != set(ELIGIBLE):
        raise ValueError("Incomplete outcome contrast")
    values = [delta[k] for k in ELIGIBLE]
    return {
        **paired_effect(values, [t for t, _ in ELIGIBLE]),
        "positive": sum(v > 0 for v in values),
        "negative": sum(v < 0 for v in values),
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
        "scatter_minus_side": effect(delta(raw, side)),
        "correction_side": effect(effect_side),
        "correction_scatter": effect(effect_scatter),
        "interaction": effect({k: effect_side[k] - effect_scatter[k] for k in ELIGIBLE}),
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
                "plane_minus_router": effect({k: fixed[k].planner - score[k] for k in ELIGIBLE}),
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
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--raw", type=Path, help="Snapshot folder containing both partial/ and transfer/")
    group.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.raw:
        rows, meta = extract(args.raw / "partial", args.raw / "transfer")
        report = summarize(rows)
        args.out.mkdir(parents=True, exist_ok=True)
        write_csv(args.out / "trials.csv", rows)
        write_json(args.out / "summary.json", report)
        meta["trials"] = file_digest(args.out / "trials.csv")
        write_json(args.out / "sources.json", meta)
    if file_digest(args.out / "trials.csv") != json.loads((args.out / "sources.json").read_text())["trials"]:
        raise SystemExit("Partial depth table checksum mismatch")
    actual = summarize(read_csv(args.out / "trials.csv", PartialTrial))
    if actual != json.loads((args.out / "summary.json").read_text()):
        raise SystemExit("Stale partial depth contrasts")
    print(f"Verified {len(KEYS) * len(ORDER) * len(LOSSES)} partial-depth trials.")


if __name__ == "__main__":
    main()
