"""Reduce completed controller learning runs to reproducible per-width and per-fit tables."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from .run import delayed, feature_counts, load_data


def width_table(rows: list[dict]) -> list[dict]:
    by_key = {(r["seed"], r["width"], r["alpha"]): r for r in rows}
    widths = sorted({r["width"] for r in rows})
    expected = {(s, w, a) for s in range(10) for w in feature_counts() for a in (0.0, 0.01)}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError("Missing or duplicate random-feature fits")
    out = []
    for width in widths:
        for alpha in (0.0, 0.01):
            fits = [by_key[i, width, alpha] for i in range(10)]
            record = {
                "width": width,
                "alpha": alpha,
                "full_row_rank": sum(f["rank"] == 349 for f in fits),
                "effective_condition": round(median(f["condition"] for f in fits), 3),
            }
            for split in ("train", "test"):
                for metric in ("mse", "clipped_mse", "route_success", "label_accuracy"):
                    stats = [f[split][metric] for f in fits]
                    record[f"{split}_{metric}"] = round(median(stats), 7)
                    if split == "test" and metric in {"clipped_mse", "route_success"}:
                        for q in (25, 75):
                            record[f"test_{metric}_p{q}"] = round(float(np.percentile(stats, q)), 7)
            out.append(record)
    return out


def trajectory_table(rows: list[dict]) -> list[dict]:
    if len(rows) != 10 or {(r["seed"], r["decay"]) for r in rows} != {(i, d) for i in range(5) for d in (0.01, 0.5)}:
        raise ValueError("Expected five fits at each of two decay settings")
    records = []
    for r in rows:
        curve = r["curve"]
        steps = [p["step"] for p in curve]
        if steps[0] != 0 or steps[-1] != 16384 or steps != sorted(set(steps)) or delayed(curve) != r["check"]:
            raise ValueError("Truncated or inconsistent training trajectory")
        result = {"seed": r["seed"], "decay": r["decay"], **r["check"]}
        for split in ("train", "test"):
            for key in ("route_success", "label_accuracy", "bce"):
                result[f"{split}_{key}"] = curve[-1][split][key]
        records.append(result)
    return records


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    def read(name):
        return json.loads((args.root / (name + ".json")).read_text())

    _, cohort = load_data(args.root / "trials.npz")
    context = read("cohort")
    if any(context[k] != v for k, v in cohort.items()):
        raise ValueError("Wrong cohort")
    tables = {name: width_table(read(name)) for name in ("width", "width_bounded")}
    if cohort["test_seed"] == 16:
        tables["fits"] = trajectory_table(read("steps"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        write_csv(args.out / (name + ".csv"), rows)
    (args.out / "cohort.json").write_text(json.dumps(context, indent=2, sort_keys=True) + "\n")
    if args.out.resolve() != args.root.resolve():
        (args.out / "trials.npz").write_bytes((args.root / "trials.npz").read_bytes())


if __name__ == "__main__":
    main()
