"""Materialize iid28 comparisons without tuning on validation outcomes. Verify paired results offline."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from vpvla.analysis import Run, compare_arms
from vpvla.config import EvalConfig, LayoutConfig
from vpvla.provenance import check_config, check_identity, file_digest
from vpvla.scenes import suite_tasks
from vpvla.schema import matched_keys, read_manifest

SEED = 28
SERIES = ("vlapl", "planner", "handoff", "mimic")
TASKS = {(task, i) for task in suite_tasks("simpler") for i in range(16)}


def comparisons(profile: dict):
    if profile["max_drop_pp"] != 1.0:
        raise ValueError("Wrong selection threshold")
    for family in SERIES:
        group = profile[family]
        names = [r["name"] for r in group["candidates"]]
        winner, base = group["winner"]["name"], group["baseline"]["name"]
        if base != names[0] or winner not in names:
            raise ValueError("Invalid selection")
        if family == "planner":
            for suffix in ("clean", "harsh"):
                yield f"planner_{suffix}", f"{base}_{suffix}", f"{winner}_{suffix}"
        elif family == "handoff":
            yield family, "sweep_handoff_off", "sweep_handoff_on"
        else:
            yield family, base, winner


def validation_config(sweep: Path, name: str):
    manifest = read_manifest(sweep / name)
    cfg = EvalConfig.from_dict(manifest.config)
    if cfg.name != name or cfg.layouts.seed != 16 or cfg.episode_range != (0, 16):
        raise ValueError("Wrong tuning layout range")
    cfg.name = "check_" + name.removeprefix("sweep_")
    cfg.layouts = LayoutConfig.parse(f"iid{SEED}", episodes=16)
    cfg.resume = True
    cfg.validate()
    return cfg


def inputs(sweep: Path, profile: dict):
    return {n: validation_config(sweep, n) for _, a, b in comparisons(profile) for n in (a, b)}


def prepare(sweep: Path, root: Path, profile: dict):
    selection(sweep, profile)
    configs = inputs(sweep, profile)
    folder = root / "configs"
    folder.mkdir(parents=True, exist_ok=True)
    for cfg in configs.values():
        path = folder / f"{cfg.name}.json"
        rendered = json.dumps(cfg.to_dict(), indent=2, sort_keys=True) + "\n"
        if path.exists() and path.read_text() != rendered:
            raise ValueError(f"Changed settings in {path}")
        if not path.exists():
            path.write_text(rendered)
        print(cfg.name)


def check_run(run: Run, config: EvalConfig):
    stamp = run.manifest
    if not stamp or stamp.run_name != config.name or stamp.provenance.get("dirty") is not False:
        raise ValueError("Missing or dirty input revision")
    if stamp.git_commit != stamp.provenance["commit"] or stamp.provenance["simulator"]["dirty"]:
        raise ValueError("Invalid simulator or code identity")
    check_config(EvalConfig.from_dict(stamp.config).to_dict(), config.to_dict(), ignore=set())
    if (
        len(run.records) != len(TASKS)
        or run.by_key.keys() != TASKS
        or any(
            not (
                r.layout_truth
                and r.instruction
                and r.layout_per_episode
                and r.layout_seed == SEED
                and math.isfinite(r.wall_seconds)
                and r.wall_seconds > 0
            )
            for r in run.records
        )
    ):
        raise ValueError(f"Need 64 timed iid28 trials for {run.name}")


def cells(rows: list[dict]):
    buckets = defaultdict(dict)
    for r in rows:
        trial = r["task"], int(r["index"])
        cell = buckets[r["setting"]]
        if trial in cell:
            raise ValueError("Duplicated timed trial")
        seconds = float(r["seconds"])
        if str(r["success"]) not in ("0", "1") or not 0 < seconds < math.inf:
            raise ValueError("Expected a binary outcome and a positive time")
        cell[trial] = (int(r["success"]), seconds)
    if any(cell.keys() != TASKS for cell in buckets.values()):
        raise ValueError("Incomplete layout set")
    return buckets


def selection_rows(profile: dict):
    for series in SERIES:
        for entry in profile[series]["candidates"]:
            if series == "planner":
                yield entry["clean"]
                yield entry["harsh"]
            else:
                yield entry


def verify_selection(rows: list[dict], profile: dict):
    """Independently reconstruct all four choices from the measured binary outcomes and times."""
    buckets = cells(rows)
    if set(buckets) != {row["name"] for row in selection_rows(profile)} or len(buckets) != 22:
        raise ValueError("Expected exactly the 22 timing cells")
    if profile["max_drop_pp"] != 1.0:
        raise ValueError("Wrong selection threshold")

    def check(row, names):
        trials = [pair for name in names for pair in buckets[name].values()]
        total = math.fsum(t for _, t in trials)
        if (
            row["episodes"] != len(trials)
            or row["success_rate"] != 100 * sum(y for y, _ in trials) / len(trials)
            or not math.isclose(row["mean_wall_seconds"], total / len(trials), rel_tol=1e-12)
            or not math.isclose(row["total_wall_seconds"], total, rel_tol=1e-12)
        ):
            raise ValueError(f"Invalid timing summary for {row['name']}")

    for row in selection_rows(profile):
        check(row, [row["name"]])
    for series, expected in zip(SERIES, (7, 4, 2, 5), strict=True):
        data = profile[series]
        entries = data["candidates"]
        if len(entries) != expected or data["baseline"]["name"] != entries[0]["name"]:
            raise ValueError("Wrong series membership")

        def names(row, series=series):
            if series == "planner":
                return [row["name"] + "_" + mode for mode in ("clean", "harsh")]
            return [row["name"]]

        check(data["baseline"], names(entries[0]))
        check(data["winner"], names(data["winner"]))

        def score(row):
            ys = [pair for name in names(row) for pair in buckets[name].values()]
            return (math.fsum(t for _, t in ys) / len(ys), -sum(y for y, _ in ys) / len(ys))

        threshold = score(entries[0])[1] + 0.01
        eligible = [
            r
            for r in entries
            if score(r)[1] <= threshold
            and (series != "planner" or r["clean"]["success_rate"] >= entries[0]["clean"]["success_rate"] - 1)
        ]
        best = min(eligible, key=score)
        for key in ("name", "params"):
            if data["winner"][key] != best[key] or data["baseline"][key] != entries[0][key]:
                raise ValueError(f"Incorrect choice for {series}")


def compact(name, run):
    return [
        {"setting": name, "task": task, "index": i, "success": int(r.success), "seconds": r.wall_seconds}
        for (task, i), r in sorted(run.by_key.items())
    ]


def evidence(run: Run):
    stamp = run.manifest.provenance
    return {
        "commit": stamp["commit"],
        "runtime": stamp["source_sha256"],
        "simulator": stamp["simulator"]["source_sha256"],
        "inputs": {k: item["sha256"] for k, item in stamp["inputs"].items()},
        "manifest": file_digest(run.path / "run.json"),
        "episodes": file_digest(run.path / "episodes.jsonl"),
    }


def selection(sweep: Path, profile: dict, *, sources: dict | None = None):
    rows = []
    first = {}
    for row in selection_rows(profile):
        name = row["name"]
        if not name.startswith("sweep_") or Path(name).name != name:
            raise ValueError("Invalid sweep setting")
        run = Run.load(sweep / name)
        stamp = run.manifest
        if not stamp or run.name != name:
            raise ValueError("Missing sweep manifest")
        cfg = EvalConfig.from_dict(stamp.config)
        if (
            stamp.provenance.get("dirty") is not False
            or stamp.provenance.get("commit") != stamp.git_commit
            or stamp.provenance["simulator"]["dirty"] is not False
            or cfg.name != name
            or cfg.layouts.seed != 16
            or cfg.episode_range != (0, 16)
            or any(
                not r.layout_truth or not r.instruction or r.layout_seed != 16 or not r.layout_per_episode
                for r in run.records
            )
        ):
            raise ValueError(f"Unverified selection inputs for {name}")
        family = name.split("_")[1]
        baseline = first.setdefault(family, run)
        check_identity(baseline.manifest.provenance, stamp.provenance)
        matched_keys(baseline.by_key, run.by_key, same_instruction=True)
        if baseline.manifest.git_commit != stamp.git_commit:
            raise ValueError("Mixed timing revisions within one series")
        if sources is not None:
            sources[name] = evidence(run)
        rows.extend(compact(name, run))
    verify_selection(rows, profile)
    return rows


def summarize(rows: list[dict], profile: dict):
    buckets = cells(rows)
    design = list(comparisons(profile))
    if set(buckets) != {k for _, a, b in design for k in (a, b)}:
        raise ValueError("Missing or additional comparisons")
    result = {}
    for label, a, b in design:
        base, cand = ({k: v[0] for k, v in buckets[n].items()} for n in (a, b))
        old, new = (math.fsum(v[1] for v in buckets[n].values()) / len(TASKS) for n in (a, b))
        row = {
            "reference": a,
            "candidate": b,
            "n": len(base),
            "reference_ok": sum(base.values()),
            "candidate_ok": sum(cand.values()),
            "reference_seconds": round(old, 4),
            "candidate_seconds": round(new, 4),
        }
        if a != b:
            c = compare_arms(cand, base, unit_mode="index")
            row.update(
                gain_pp=round(100 * c.diff, 4),
                ci_pp=[round(100 * c.ci_low, 4), round(100 * c.ci_high, 4)],
                rescues=sum(cand[k] > base[k] for k in TASKS),
                losses=sum(cand[k] < base[k] for k in TASKS),
                speed_ratio=round(old / new, 4),
                within_observed_budget=sum(cand.values()) >= sum(base.values()),
            )
        result[label] = row
    return result


def export(sweep: Path, root: Path, out: Path, profile: dict):
    selection_sources = {}
    development = selection(sweep, profile, sources=selection_sources)
    configs = inputs(sweep, profile)
    runs = {}
    rows = []
    sources = {}
    for name, cfg in configs.items():
        run = Run.load(root / cfg.name)
        check_run(run, cfg)
        runs[name] = run
        rows.extend(compact(name, run))
        sources[name] = evidence(run)
    for _, a, b in comparisons(profile):
        if sources[a]["commit"] != sources[b]["commit"]:
            raise ValueError("Mixed validation revisions")
        check_identity(runs[a].manifest.provenance, runs[b].manifest.provenance)
        matched_keys(runs[a].by_key, runs[b].by_key, same_instruction=True)
    result = summarize(rows, profile)
    out.mkdir(exist_ok=True, parents=True)
    for filename, records in (("selection.csv", development), ("validation.csv", rows)):
        with (out / filename).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=records[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(records)
    for name, payload in (
        ("winning_profile", profile),
        ("validation", result),
        ("sources", sources),
        ("selection_sources", selection_sources),
    ):
        (out / f"{name}.json").write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["prepare", "export", "verify"])
    p.add_argument("--sweep", type=Path)
    p.add_argument("--validation", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).with_name("speed"))
    args = p.parse_args()
    if args.action != "verify":
        if not args.sweep or not args.validation:
            p.error("--sweep and --validation are required for lab runs")
        profile = json.loads((args.sweep / "winning_profile.json").read_text())
        if args.action == "prepare":
            prepare(args.sweep, args.validation, profile)
            return
        export(args.sweep, args.validation, args.out, profile)
    profile = json.loads((args.out / "winning_profile.json").read_text())
    with (args.out / "selection.csv").open() as f:
        verify_selection(list(csv.DictReader(f)), profile)
    with (args.out / "validation.csv").open() as f:
        result = summarize(list(csv.DictReader(f)), profile)
    if result != json.loads((args.out / "validation.json").read_text()):
        raise SystemExit("Validation summary is stale")
    print("Verified paired outcomes and times for the five iid28 comparisons.")


if __name__ == "__main__":
    main()
