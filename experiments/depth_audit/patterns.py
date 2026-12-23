"""Prepare the fixed paired-camera stress test from the original ClearGrasp archive."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.common import write_immutable
from experiments.transfer.prepare import configs
from vpvla.config import LayoutConfig, NoiseConfig
from vpvla.provenance import file_digest
from vpvla.scenes import MissingDepth, suite_tasks
from vpvla.scenes.measured_depth import MEASURED, MISSING, UNRESOLVED, DepthPattern, load_bank
from vpvla.schema import make_episode_key

from .cleargrasp import ARCHIVE_SHA256, OUT, captures, region_counts

SEED = 34
COUNT = 16
KEYS = sorted((task, i) for task in suite_tasks("novel") for i in range(COUNT))
ELIGIBLE = [k for k in KEYS if k[0] not in MissingDepth.SCENE_TARGETS]
EXEMPT = sorted(set(KEYS) - set(ELIGIBLE))
CONDITIONS = ("gaps_raw", "signed_plane", "rgb", "signed_raw", "gaps_plane")


def assignment() -> dict[str, str]:
    with (OUT / "support.csv").open() as stream:
        frames = sorted(
            f"{r['camera']}_{r['frame']}"
            for r in csv.DictReader(stream)
            if r["split"] == "real-test" and r["region"] == "foreground"
        )
    if len(frames) != 113 or len(set(frames)) != 113 or len(ELIGIBLE) != 112:
        raise ValueError("Unexpected source or destination count")
    ids = np.random.default_rng(0).permutation(len(frames))
    return {
        make_episode_key(task, SEED, True, i): frames[idx]
        for (task, i), idx in zip(ELIGIBLE, ids[: len(ELIGIBLE)], strict=True)
    }


def make_pattern(name, raw, ref, mask):
    coordinates = mask.sum(axis=1)
    x, y = raw[mask].astype(np.float64), ref[mask].astype(np.float64)
    available = (x > 0.001) & (x < 2)
    usable = (y > 0.001) & (y < 2)
    state = np.where(available, np.where(usable, MEASURED, UNRESOLVED), MISSING).astype(np.uint8)
    error = np.zeros(len(x), dtype=np.float32)
    valid = state == MEASURED
    error[valid] = x[valid] - y[valid]
    return DepthPattern(name, coordinates[coordinates > 0].astype(np.int32), state, error)


def prepare_bank(archive: Path, path: Path):
    if path.exists() or path.suffix != ".npz":
        raise ValueError("Use a new .npz file")
    mapping = assignment()
    selected = set(mapping.values())
    inputs = {}
    with (OUT / "support.csv").open() as stream:
        counts = {
            f"{r['camera']}_{r['frame']}": r
            for r in csv.DictReader(stream)
            if r["split"] == "real-test" and r["region"] == "foreground"
        }
    for split, camera, i, raw, ref, mask in captures(archive):
        name = f"{camera}_{i}"
        if split != "real-test" or name not in selected:
            continue
        if any(int(counts[name][k]) != v for k, v in region_counts(raw, ref, mask).items()):
            raise ValueError(f"Camera data differ from the availability audit at {name}")
        inputs[name] = make_pattern(name, raw, ref, mask)
    payload = {"episodes": list(mapping), "frames": list(mapping.values()), "source": ARCHIVE_SHA256}
    for n, name in enumerate(mapping.values()):
        pattern = inputs[name]
        payload.update({f"rows{n}": pattern.rows, f"state{n}": pattern.state, f"error{n}": pattern.error})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **payload)
    bank = load_bank(path)
    if {key: pattern.name for key, pattern in bank.items()} != mapping:
        raise ValueError("Stored depth assignment differs")
    print(f"Verified {len(bank)} assigned patterns, SHA-256 {file_digest(path)}")


def jobs(checkpoint: Path):
    base = {c.name: c for c in configs(checkpoint, Path(), Path())}
    result = []
    for label in CONDITIONS:
        template = base["t5_vla" if label == "rgb" else "t5_plan_clean"]
        mode, _, method = label.partition("_")
        cfg = replace(
            template,
            name="sensor_" + label,
            layouts=LayoutConfig.parse(f"iid{SEED}", episodes=COUNT),
            noise=NoiseConfig(missing_depth="none" if label == "rgb" else "paired_" + mode),
            planner=replace(template.planner, depth_completion="target_plane" if method == "plane" else "none"),
        )
        cfg.validate()
        result.append(cfg)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--archive", type=Path)
    source.add_argument("--data", type=Path, help="Private lab data root for generating run configs")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.archive:
        prepare_bank(args.archive, args.out)
        return
    path = args.out / "patterns.npz"
    if {key: value.name for key, value in load_bank(path).items()} != assignment():
        raise ValueError("Wrong mapping")
    print(f"Depth patterns {file_digest(path)}")
    for cfg in jobs(args.data.resolve() / "marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt"):
        write_immutable(args.out / "configs" / f"{cfg.name}.json", cfg.to_dict())
        print(cfg.name)


if __name__ == "__main__":
    main()
