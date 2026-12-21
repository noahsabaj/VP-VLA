"""Exact empirical limits of a scalar depth-availability cutoff on the paired camera frames."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from .cleargrasp import COUNTS, OUT, SPLITS, check, rates

PATH = Path(__file__).with_suffix(".json")


def limits(rows: list[dict]) -> dict:
    """Optimize over all nonempty upper sets of the available fraction, without splitting ties."""
    fixed = rates(rows)
    by_valid = defaultdict(list)
    for r in rows:
        by_valid[Fraction(r["returned"], r["pixels"])].append(r)
    n = lo = hi = 0
    curve = []
    for ratio, batch in sorted(by_valid.items(), reverse=True):
        n += len(batch)
        lo += sum(10 * (r["within_20"] + r["unknown"]) < 3 * r["pixels"] for r in batch)
        hi += sum(10 * r["within_20"] < 3 * r["pixels"] for r in batch)
        curve.append((ratio, n, lo, hi))

    def cut(pct):
        admitted = [point for point in curve if point[0] >= Fraction(pct, 100)]
        _, count, a, b = admitted[-1] if admitted else (None, 0, 0, 0)
        return {"accepted": count, "unsupported": [a, b]}

    def at_half(column):
        points = [point for point in curve if 2 * point[1] >= n]
        point = min(points, key=lambda p: (Fraction(p[column], p[1]), -p[1]))
        return {"accepted": point[1], "unsupported": point[column]}

    def max_accepted(pct, column):
        return max((p[1] for p in curve if 100 * p[column] <= pct * p[1]), default=0)

    if cut(30) != {"accepted": fixed["accepted"], "unsupported": fixed["unsupported_20mm"]}:
        raise ValueError("Exact sweep disagrees with the original measurement")
    return {
        "frames": n,
        "distinct": len(curve),
        "cutoffs": {str(pct): cut(pct) for pct in (30, 50, 70, 90, 95, 99, 100)},
        **{
            label: {
                "fewest_failures_by_rate_covering_half": at_half(column),
                "max_accepted_by_failure_pct": {str(pct): max_accepted(pct, column) for pct in (10, 25)},
            }
            for label, column in (("optimistic", 2), ("pessimistic", 3))
        },
    }


def report():
    check(OUT)
    with (OUT / "support.csv").open() as file:
        records = [{**r, **{k: int(r[k]) for k in COUNTS}} for r in csv.DictReader(file) if r["region"] == "foreground"]
    result = {
        f"{camera}_{split}": limits([r for r in records if (r["split"], r["camera"]) == (split, camera)])
        for split, camera in SPLITS
    }
    result["pooled_real-test"] = limits([r for r in records if r["split"] == "real-test"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    results = report()
    if args.write:
        PATH.write_text(json.dumps(results, sort_keys=True, indent=2) + "\n")
    if results != json.loads(PATH.read_text()):
        raise SystemExit("Stale camera threshold analysis")
    print("Verified all distinct camera cutoffs.")


if __name__ == "__main__":
    main()
