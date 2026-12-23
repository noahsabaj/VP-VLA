"""Compare the original planner and self-rollout training distributions using the LeRobot export manifests."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.common import write_json

from .score_paper import DEFAULT_VERIFIED_JSON

FAMILIES = (None, "synonyms", "attributes", "order", "reasoning")
DATASETS = ("planner_demos_reworded", "vla_successes_reworded")
COLUMNS = ("task", "layout", "index", "planner_steps", "self_steps", "same_instructions", "max_initial_xyz_error_m")


def sources(folder: Path) -> dict:
    groups = defaultdict(dict)
    with (folder / "meta/sources.jsonl").open() as sources, (folder / "meta/episodes.jsonl").open() as episodes:
        for i, (line, row) in enumerate(zip(sources, episodes, strict=True)):
            item, ep = json.loads(line), json.loads(row)
            if item["episode_index"] != i or ep["episode_index"] != i or not item["success"] or item["first_step"]:
                raise ValueError(f"Invalid or partial training episode {i}")
            key, f = item["episode_key"], item["rewording"]
            if f in groups[key]:
                raise ValueError(f"Duplicate variant for {key}")
            groups[key][f] = (ep["length"], item["source"], ep["tasks"])
    if not groups:
        raise ValueError("Missing training data")
    for key, versions in groups.items():
        if set(versions) != set(FAMILIES) or len({v[:2] for v in versions.values()}) != 1:
            raise ValueError(f"Incomplete or conflicting training variants at {key}")
    return groups


def initial_xyz(path: str, key: str, source_root: Path) -> np.ndarray:
    folder = Path(path)
    if not folder.resolve().is_relative_to(source_root.resolve()):
        raise ValueError("Demonstration outside the specified root")
    info = json.loads((folder / "meta.json").read_text())
    if info["episode_key"] != key or not info["layout_per_episode"] or not info["success"]:
        raise ValueError(f"Invalid demonstration identity {key}")
    with np.load(folder / "episode.npz", allow_pickle=False) as data:
        xyz = data["object_xyz"][0]
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not xyz.size or not np.isfinite(xyz).all():
        raise ValueError(f"Bad starting positions at {key}")
    return xyz


def export(data: Path, source_root: Path, path: Path):
    a, b = (sources(data / d) for d in DATASETS)
    rows = []
    for key in sorted(a.keys() | b.keys()):
        task, layout, index = key.split("/")
        if layout != "e100":
            raise ValueError(f"Unexpected layout seed in {key}")
        common = key in a and key in b
        wording, err = "", ""
        if common:
            wording = str(int(all(a[key][f][2] == b[key][f][2] for f in FAMILIES)))
            x, y = (initial_xyz(source[key][None][1], key, source_root) for source in (a, b))
            if x.shape != y.shape:
                raise ValueError(f"Different object counts at {key}")
            err = str(float(np.max(np.abs(x - y))))
        rows.append(
            (task, layout, index, a[key][None][0] if key in a else "", b[key][None][0] if key in b else "", wording, err)
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(COLUMNS)
        w.writerows(rows)


def summarize(path: Path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError("Unexpected coverage fields")
        rows = list(reader)
    if len({(r["task"], r["layout"], int(r["index"])) for r in rows}) != len(rows):
        raise ValueError("Duplicate training layout")
    for r in rows:
        paired = bool(r["planner_steps"] and r["self_steps"])
        if r["layout"] != "e100" or not (r["planner_steps"] or r["self_steps"]):
            raise ValueError("Unknown or empty layout")
        if paired != bool(r["max_initial_xyz_error_m"]) or paired != bool(r["same_instructions"]):
            raise ValueError("Missing comparison of initial state or text")
        if paired and (
            r["same_instructions"] not in ("0", "1") or not 0 <= float(r["max_initial_xyz_error_m"]) < float("inf")
        ):
            raise ValueError("Invalid demonstration match")

    def counts(group):
        joint = [r for r in group if r["planner_steps"] and r["self_steps"]]
        result = {
            "shared_ids": len(joint),
            "same_text": sum(int(r["same_instructions"]) for r in joint),
            "matched": sum(r["same_instructions"] == "1" and float(r["max_initial_xyz_error_m"]) <= 1e-6 for r in joint),
        }
        for name in ("planner", "self"):
            lengths = [int(r[name + "_steps"]) for r in group if r[name + "_steps"]]
            if not lengths or min(lengths) < 1:
                raise ValueError("Invalid demonstration length")
            result[name] = {"demonstrations": len(lengths), "frames_with_rewordings": len(FAMILIES) * sum(lengths)}
        return result

    return {
        "all": counts(rows),
        "tasks": {t: counts([r for r in rows if r["task"] == t]) for t in sorted({r["task"] for r in rows})},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--out", type=Path, default=DEFAULT_VERIFIED_JSON.parent)
    args = parser.parse_args()
    if bool(args.data) != bool(args.source_root):
        parser.error("--data and --source-root must be provided together")
    path = args.out / "demonstrations.csv"
    if args.data:
        export(args.data, args.source_root, path)
    stats = summarize(path)
    result = args.out / "demonstrations.json"
    if args.data:
        write_json(result, stats)
    elif stats != json.loads(result.read_text()):
        raise SystemExit("Training demonstration statistics do not reproduce")
    if not args.data:
        reference = json.loads((args.out / "verified_results.json").read_text())["marriage_study"]["training_demos"]
        for source, k, kframes in (("planner", "VLA-PL", "planner_steps"), ("self", "VLA-S", "vla_s_steps")):
            values = stats["all"][source]
            if (
                values["demonstrations"] * len(FAMILIES) != reference[k]
                or values["frames_with_rewordings"] != reference[kframes]
            ):
                raise SystemExit(f"Wrong {source} cohort relative to historical ledger")
    print(stats["all"])


if __name__ == "__main__":
    main()
