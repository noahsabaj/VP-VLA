"""Measure interpolation and late generalization on frozen paired robot-controller outcomes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from vpvla.analysis import Run
from vpvla.controllers.selector import extract_features
from vpvla.files import atomic_write
from vpvla.provenance import file_digest
from vpvla.scenes import suite_tasks
from vpvla.schema import matched_keys

FEATURES = (
    "grasp_turn_rad",
    "grasp_reach_m",
    "plan_path_ratio",
    "pregrasp_corridor_points",
    "grasp_grip_margin",
    *(
        f"{item}_{suffix}"
        for item in ("grasp", "place")
        for suffix in (
            "sam3_score",
            "sam3_count",
            "mask_px",
            "valid_depth_frac",
            "depth_roughness",
            "depth_spread",
            "extent_long",
            "extent_short",
            "height",
        )
    ),
)


def load_split(root: Path, planner: str, policy: str, seed: int, count: int):
    a, b = Run.load(root / planner), Run.load(root / policy)
    keys = matched_keys(a.by_key, b.by_key, same_instruction=True)
    tasks = suite_tasks("simpler")
    if set(keys) != {(task, i) for task in tasks for i in range(count)}:
        raise ValueError("Incomplete standard trial set")
    x, y, layout, indices = [], [], set(), []
    for key in keys:
        p, v = a.by_key[key], b.by_key[key]
        if p.layout_seed != seed or not p.layout_per_episode or not p.layout_truth:
            raise ValueError("Missing or incorrect layout identity")
        if not (p.controller.get("plans") or [{}])[0].get("success"):
            continue
        layout.add((p.task, json.dumps(p.layout_truth, sort_keys=True)))
        indices.append(p.episode_id)
        feat = extract_features(p.controller, list(FEATURES))
        x.append([*feat, *(float(t == p.task) for t in tasks)])
        y.append([float(p.success), float(v.success)])
    return np.asarray(x), np.asarray(y), layout, np.array(indices)


def export(root: Path, destination: Path, fresh: Path | None = None):
    first = ("vlmplan_iid11_harsh", "vlapl_iid11", 11, 100)
    second = ("t1_plan_harsh", "t1_vla", 27, 32) if fresh else ("g1_vlmplan_t1_harsh", "vlapl_iid16", 16, 100)
    x, y, train, i = load_split(root, *first)
    z, w, test, j = load_split(fresh or root, *second)
    if train & test or len(train) != len(x) or len(test) != len(z):
        raise ValueError("Overlapping or duplicate physical layouts")
    sources = {
        p: file_digest(directory / p / "episodes.jsonl")
        for directory, part in ((root, first), (fresh or root, second))
        for p in part[:2]
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        destination,
        train_x=x,
        train_y=y,
        test_x=z,
        test_y=w,
        train_index=i,
        test_index=j,
        columns=[*FEATURES, *suite_tasks("simpler")],
        sources=json.dumps(sources, sort_keys=True),
        seed=second[2],
    )


def load_data(source: Path):
    with np.load(source, allow_pickle=False) as arrays:
        x, y, z, w = (arrays[key] for key in ("train_x", "train_y", "test_x", "test_y"))
        seed = int(arrays["seed"])
        sources = json.loads(str(arrays["sources"]))
        features = [*FEATURES, *suite_tasks("simpler")]
        if arrays["columns"].tolist() != features:
            raise ValueError("Changed feature names or task order")
        for key, a, b in (("train_index", x, y), ("test_index", z, w)):
            if a.shape != (len(b), len(features)) or b.shape != (len(a), 2) or not np.isin(b, [0, 1]).all():
                raise ValueError("Invalid cohort shape or labels")
            indices = arrays[key]
            tasks = a[:, -4:]
            if not np.isin(tasks, [0, 1]).all() or not np.all(tasks.sum(1) == 1):
                raise ValueError("Invalid task columns")
            if len(set(zip(tasks.argmax(1), indices, strict=True))) != len(a):
                raise ValueError("Duplicate task-layout index")
    if len(x) != 349 or seed not in (16, 27) or (seed == 16 and len(z) != 348) or (seed == 27 and not 0 < len(z) <= 128):
        raise ValueError("Unexpected cohort or invalid features")
    if not np.isfinite(x).all() or not np.isfinite(z).all():
        raise ValueError("Non-finite features")
    mean = x.mean(0)
    std = x.std(0)
    std[std < 1e-8] = 1.0
    context = {
        "train_n": len(x),
        "test_n": len(z),
        "features": features,
        "test_seed": seed,
        "sha256": sources,
        "test_policy": w[:, 1].mean(),
        "test_planner": w[:, 0].mean(),
        "test_union": w.max(1).mean(),
    }
    return ((x - mean) / std, y, (z - mean) / std, w), context


def metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    if pred.shape != y.shape or y.ndim != 2 or y.shape[1] != 2 or not y.size or not np.all(np.isfinite(pred)):
        raise ValueError("Invalid predictions")
    return {
        "mse": float(np.mean((pred - y) ** 2)),
        "clipped_mse": float(np.mean((np.clip(pred, 0, 1) - y) ** 2)),
        "label_accuracy": float(np.mean((pred >= 0.5) == y)),
        "route_success": float(np.mean(np.where(pred[:, 0] >= pred[:, 1], y[:, 0], y[:, 1]))),
    }


def width_sweep(data, seed: int, widths: list[int]):
    x, y, z, w = data
    if not widths or min(widths) < 1 or not np.any(x.std(0) > 1e-12):
        raise ValueError("Require positive feature counts and nonconstant training inputs")
    rng = np.random.default_rng(seed)
    matrix = rng.standard_normal((x.shape[1], max(widths))) / math.sqrt(x.shape[1])
    bias = rng.standard_normal(max(widths))
    train = np.maximum(0, x @ matrix + bias)
    test = np.maximum(0, z @ matrix + bias)
    # Remove zero-variance columns *before* taking nested prefixes.
    usable = train.std(0) > 1e-12
    if not usable.all():
        m = matrix[:, usable]
        b = bias[usable]
        while m.shape[1] < max(widths):
            new = rng.standard_normal((x.shape[1], 128)) / math.sqrt(x.shape[1])
            offsets = rng.standard_normal(128)
            keep = np.maximum(0, x @ new + offsets).std(0) > 1e-12
            m = np.column_stack((m, new[:, keep]))
            b = np.concatenate((b, offsets[keep]))
        train = np.maximum(0, x @ m + b)
        test = np.maximum(0, z @ m + b)
    for width in widths:
        f = train[:, :width] / math.sqrt(width)
        g = test[:, :width] / math.sqrt(width)
        u, s, vh = np.linalg.svd(f, full_matrices=False)
        active = s > np.finfo(f.dtype).eps * max(f.shape) * s[0]
        for alpha in (0.0, 0.01):
            gain = np.divide(s, s**2 + alpha, out=np.zeros_like(s), where=active)
            weights = vh.T @ (gain[:, None] * (u.T @ y))
            yield {
                "seed": seed,
                "width": width,
                "rank": int(active.sum()),
                "condition": float(s[0] / s[active][-1]),
                "alpha": alpha,
                "train": metrics(f @ weights, y),
                "test": metrics(g @ weights, w),
            }


def trajectory(data, seed: int, decay: float, steps: int = 16384):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    x, y, z, w = (torch.tensor(a, dtype=torch.float32) for a in data)
    model = nn.Sequential(nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=decay)
    at = {0, steps, *range(1, min(9, steps + 1)), *(round(float(v)) for v in np.geomspace(1, steps, 110))}
    for step in range(steps + 1):
        if step in at:
            with torch.no_grad():
                stats = {}
                for label, xx, yy in (("train", x, y), ("test", z, w)):
                    logits = model(xx)
                    stats[label] = metrics(logits.sigmoid().numpy(), yy.numpy())
                    stats[label]["bce"] = float(nn.functional.binary_cross_entropy_with_logits(logits, yy))
                yield {"step": step, **stats}
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        opt.step()


def delayed(curve: list[dict]) -> dict:
    fit = next((p for p in curve if p["train"]["label_accuracy"] >= 0.99), None)
    if fit is None:
        return {
            "step_at_fit": None,
            "at_fit": None,
            "final": curve[-1]["test"]["label_accuracy"],
            "delayed_gain": False,
        }
    acc = fit["test"]["label_accuracy"]
    late = curve[-3:]
    return {
        "step_at_fit": fit["step"],
        "at_fit": acc,
        "final": curve[-1]["test"]["label_accuracy"],
        "delayed_gain": len(late) == 3
        and all(
            p["step"] >= 10 * fit["step"]
            and p["test"]["label_accuracy"] >= acc + 0.1
            and p["train"]["label_accuracy"] >= 0.99
            for p in late
        ),
    }


def feature_counts(n: int = 349) -> list[int]:
    return [
        8,
        16,
        32,
        64,
        96,
        128,
        192,
        256,
        300,
        320,
        336,
        344,
        348,
        n,
        350,
        354,
        362,
        375,
        400,
        448,
        512,
        2 * n,
        3 * n,
        4 * n,
        6 * n,
        8 * n,
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Frozen numeric cohort (.npz) or paper_runs directory")
    parser.add_argument("--fresh", type=Path, help="Use raw iid27 transfer runs with the original training data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source
    if source.is_dir():
        source = args.out / "trials.npz"
        export(args.source, source, args.fresh)
    elif args.fresh:
        parser.error("--fresh requires raw paper_runs")
    data, context = load_data(source)
    import torch

    torch.set_num_threads(1)
    context["numpy"] = np.__version__
    context["torch"] = torch.__version__
    n = len(data[0])
    widths = feature_counts(n)
    args.out.mkdir(parents=True, exist_ok=True)
    cohort = args.out / "trials.npz"
    if source.resolve() != cohort.resolve():
        cohort.write_bytes(source.read_bytes())

    def write(name, value):
        text = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))
        atomic_write(args.out / name, text + "\n")

    print("Matched data", n, len(data[2]), flush=True)
    write("cohort.json", context)
    x, y, z, w = data
    clipped = (np.clip(x, -3, 3), y, np.clip(z, -3, 3), w)
    for name, inputs in (("width", data), ("width_bounded", clipped)):
        sweep = []
        for seed in range(10):
            sweep.extend(width_sweep(inputs, seed, widths))
            print(name, seed, flush=True)
        write(name + ".json", sweep)
    if context["test_seed"] == 27:
        return
    learning = []
    for decay in (0.01, 0.5):
        for seed in range(5):
            curve = list(trajectory(data, seed, decay))
            learning.append({"seed": seed, "decay": decay, "check": delayed(curve), "curve": curve})
            print(seed, decay, delayed(curve), flush=True)
            write("steps.json", learning)


if __name__ == "__main__":
    main()
