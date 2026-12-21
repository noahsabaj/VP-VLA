"""Cost-matched analysis of a one-view decision, with simultaneous sensor faults as a control."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from vpvla.provenance import file_digest
from vpvla.schema import matched_keys

from .export import _json
from .partial import ELIGIBLE, EXEMPT, KEYS, verified_arms
from .view_config import MODES, view_runs

OUT = Path(__file__).with_name("diagnostics") / "second_view"
THRESHOLD_M = 0.015


def extract(root: Path):
    runs, meta = verified_arms(root / "views", root / "transfer", view_runs())
    planners = {arm: runs[f"look_{arm}"] for arm in MODES}
    actor = runs["t5_vla"]
    for run in planners.values():
        matched_keys(run.by_key, actor.by_key, same_instruction=True)
    rows = []
    for task, i in sorted(KEYS):
        key = task, i
        raw = planners["raw"].by_key[key].controller
        f = raw["features"]
        row = {
            "task": task,
            "index": i,
            "policy": int(actor.by_key[key].success),
            "feasible": int(raw["vlm_plan_feasible"]),
            "pregrasp": int((raw["plans"] or [{}])[0].get("success", False)),
            "points": int(f.get("place_points", 0)),
            "shift_m": float(f.get("place_plane_shift_m", 0.0)),
        }
        patterns = set()
        for arm, run in planners.items():
            rec = run.by_key[key]
            row[arm] = int(rec.success)
            c = rec.controller
            observed = c.get("first_target_dropout")
            if c["target_depth_missing"] != (key in ELIGIBLE) or c["missing_depth"] != "target_mixed_80":
                raise ValueError("Wrong intervention")
            if key in ELIGIBLE and c.get("vlm_plan_feasible") and not observed:
                raise ValueError(f"No primary fault measurement at {key}")
            if observed:
                patterns.add(observed["pattern"])
            extra = c.get("side_view")
            if arm in ("second", "shared"):
                if extra and (not math.isfinite(extra["seconds"]) or extra["seconds"] <= 0 or extra["filled"] < 0):
                    raise ValueError("Invalid auxiliary readout")
                row[arm + "_seconds"] = extra["seconds"] if extra else 0
                row[arm + "_filled"] = extra["filled"] if extra else 0
                if extra and (arm == "shared" and key in ELIGIBLE) != ("removed" in extra):
                    raise ValueError("Wrong secondary fault")
            elif extra:
                raise ValueError("Unplanned auxiliary acquisition")
            for mask in [observed, extra]:
                if not mask or "removed" not in mask:
                    continue
                if (
                    not observed
                    or key not in ELIGIBLE
                    or mask["visible"] < 0
                    or mask["removed"] != round(0.8 * mask["visible"])
                    or mask["pattern"] not in (("left", "right") if i % 2 else ("scatter",))
                    or mask["pattern"] != observed["pattern"]
                ):
                    raise ValueError("Inconsistent simulated loss")
        if len(patterns) > 1:
            raise ValueError(f"Unpaired primary fault at {key}")
        rows.append(row)
    return rows, meta


def allocation(eligible, request, difference, samples):
    """Summed gains of targeted, random-within-task and universal reservations on each resample."""
    e = eligible[samples]
    q = request[samples]
    effect = difference[samples]
    stock = (q * effect).sum(axis=-1)
    all_views = (e * effect).sum(axis=-1)
    lottery = q.sum(axis=-1) * all_views / np.maximum(e.sum(axis=-1), 1)
    return stock, lottery, all_views


def estimate(cells: list[dict], arm: str, *, draws=10_000):
    """Re-evaluate the random budget within each resampled task."""
    rng = np.random.default_rng(0)
    totals = np.zeros((4, draws + 1))
    for task in sorted({r["task"] for r in cells}):
        unit = [r for r in cells if r["task"] == task]
        m = len(unit)
        samples = np.vstack((np.arange(m), rng.integers(0, m, (draws, m))))
        eligible = np.array([r["can_plan"] for r in unit])
        buy = np.array([r["reserve"] for r in unit])
        diff = np.array([r[arm] - r["raw"] for r in unit])
        repair = np.array([r["plane"] - r["raw"] for r in unit])
        totals[:3] += np.stack(allocation(eligible, buy, diff, samples))
        totals[3] += (buy * repair)[samples].sum(axis=1)
    targeted, random, all_views, corrected = totals

    def interval(x):
        lo, hi = np.quantile(100 * x[1:] / len(cells), [0.025, 0.975])
        return {"diff_pp": round(100 * x[0] / len(cells), 4), "ci_pp": [round(lo, 4), round(hi, 4)]}

    return {
        "net_vs_never": interval(targeted),
        "net_vs_random": interval(targeted - random),
        "net_vs_all": interval(targeted - all_views),
        "net_vs_plane": interval(targeted - corrected),
        "random_expected_gain": round(random[0], 5),
    }


def outcome(cells, arm):
    allowed = [r for r in cells if r["can_plan"]]
    bought = [r for r in allowed if r["reserve"]]
    baseline = sum(r["raw"] if r["can_plan"] else r["policy"] for r in cells)

    def data(group):
        seconds = [r[arm + "_seconds"] for r in group if r[arm + "_seconds"] > 0]
        return {
            "reserved": len(group),
            "acquired": len(seconds),
            "rescues": sum(r[arm] > r["raw"] for r in group),
            "losses": sum(r[arm] < r["raw"] for r in group),
            "mean_acquisition_ms": round(1000 * sum(seconds) / len(seconds), 3) if seconds else None,
            "success": baseline + sum(r[arm] - r["raw"] for r in group),
        }

    return {"all": data(allowed), "targeted": data(bought), **estimate(cells, arm)}


def shared_fault_bounds(cells: list[dict]) -> dict:
    """Extremal gain over using the plane on the same reservations, for fixed shared-fault counts."""
    group = [r for r in cells if r["reserve"]]
    n = len(group)
    start = sum(r["second"] - r["plane"] for r in group)
    changes = sorted(r["shared"] - r["second"] for r in group)
    points = []
    for k in sorted({round(q * n / 4) for q in range(5)}):
        points.append(
            {
                "shared": k,
                "min": start + sum(changes[:k]),
                "uniform_mean": round(start + k * sum(changes) / n, 5) if n else 0.0,
                "max": start + sum(changes[n - k :]),
            }
        )
    return {"reserved": n, "q_only": changes.count(-1), "s_only": changes.count(1), "over_plane": points}


def summarize(rows):
    groups = {}
    for row in rows:
        r = {k: (v if k == "task" else float(v) if k.endswith(("_m", "_seconds")) else int(v)) for k, v in row.items()}
        key = (r["task"], r["index"])
        if (
            key in groups
            or any(r[k] not in (0, 1) for k in (*MODES, "policy", "feasible", "pregrasp"))
            or any(not math.isfinite(v) or v < 0 for k, v in r.items() if k != "task")
        ):
            raise ValueError("Invalid or repeated view outcome")
        for arm in ("second", "shared"):
            if not r[arm + "_seconds"] and r[arm + "_filled"]:
                raise ValueError("Filled pixels without an acquisition")
        r["can_plan"] = bool(r["feasible"] and r["pregrasp"] and r["points"] >= 5)
        r["reserve"] = r["can_plan"] and r["shift_m"] >= THRESHOLD_M
        groups[key] = r
    if groups.keys() != KEYS:
        raise ValueError("Expected the complete view cohort")
    cells = [groups[k] for k in ELIGIBLE]
    report = {
        "n": len(cells),
        "eligible": sum(r["can_plan"] for r in cells),
        "fallback": sum(not r["can_plan"] for r in cells),
        "reserved": sum(r["reserve"] for r in cells),
        "standalone": {k: sum(r[k] for r in cells) for k in ("policy", *MODES)},
        "exempt": {k: sum(groups[key][k] for key in EXEMPT) for k in ("policy", *MODES)},
        "no_look": sum(r["raw"] if r["can_plan"] else r["policy"] for r in cells),
        "plane_targeted": sum(r["plane"] if r["reserve"] else r["raw"] if r["can_plan"] else r["policy"] for r in cells),
        "shared_fault_sensitivity": shared_fault_bounds(cells),
    }
    for arm in ("second", "shared"):
        report[arm] = outcome(cells, arm)
    report["patterns"] = {}
    for index, name in enumerate(("scatter", "side")):
        part = [r for r in cells if r["index"] % 2 == index]
        report["patterns"][name] = dict(
            n=len(part), reserved=sum(r["reserve"] for r in part), **{k: sum(r[k] for r in part) for k in MODES}
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--raw", type=Path, help="Snapshot with views and transfer/t5_vla")
    group.add_argument("--check", action="store_true")
    args = p.parse_args()
    path = args.out / "trials.csv"
    if args.raw:
        rows, meta = extract(args.raw)
        report = summarize(rows)
        args.out.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        meta["trials"] = file_digest(path)
        _json(args.out / "summary.json", report)
        _json(args.out / "sources.json", meta)
    if file_digest(path) != json.loads((args.out / "sources.json").read_text())["trials"]:
        raise SystemExit("Unexpected view trial contents")
    with path.open() as f:
        current = summarize(csv.DictReader(f))
    if current != json.loads((args.out / "summary.json").read_text()):
        raise SystemExit("Stale camera results")
    print("Verified the single-view decisions and matched observation budgets.")


if __name__ == "__main__":
    main()
