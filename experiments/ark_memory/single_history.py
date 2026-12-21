"""Test whether a single displayed cue can be decoded after handoff without an opposite-goal trial."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from experiments.learning_audit import CUE
from vpvla.analysis import cluster_bootstrap_interval
from vpvla.controllers.live_imitation import resize_rgb_chw
from vpvla.live.ark_policy import ArkTemporalDiffusionPolicy
from vpvla.provenance import file_digest
from vpvla.schema import load_episodes, matched_keys

from .cue_replay import load_policy
from .memory_probes import _draw_cue_marker_chw
from .placement import TASK, Prefix
from .rechecks import provenance
from .retarget import GOALS, history_examples

TRAIN = 96
TEST = 32
METHODS = ("single", "difference", "visible", "coordinates")
OUT = Path(__file__).resolve().parents[1] / "learning_results/history"


def ridge(train: np.ndarray, test: np.ndarray):
    """Fit one classifier. A test row can be scored without any other test input."""
    n, conditions, dim = train.shape
    if not (
        conditions == 2
        and dim
        and n > 0
        and test.ndim == 2
        and test.shape[1] == dim
        and np.isfinite(train).all()
        and np.isfinite(test).all()
    ):
        raise ValueError("Invalid readout inputs")
    # Paired identical features give an exactly zero target cross-product.
    # Resolve the tie analytically instead of letting roundoff decide the path.
    if np.array_equal(train[:, 0], train[:, 1]):
        return np.zeros(len(test))
    x = np.asarray(train, dtype=np.float64).reshape(n * 2, dim)
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-8] = 1.0
    x = (x - mean) / std
    y = np.tile([-1.0, 1.0], n)
    alpha = np.linalg.solve(x @ x.T / dim + np.eye(len(x)), y)
    return ((test - mean) / std) @ (x.T @ alpha / dim)


def decoded(x):
    if x.ndim != 3 or x.shape[:2] != (TRAIN + TEST, 2):
        raise ValueError("Wrong layout count")
    return ridge(x[:TRAIN], x[TRAIN:].reshape(TEST * 2, -1)).reshape(TEST, 2)


def recording(p: Prefix):
    import cv2

    with np.load(p.path, allow_pickle=False) as z:
        states = z["states"][: p.handoff + 1].astype(np.float32)
    video = cv2.VideoCapture(str(p.path.parent / "frames.mp4"))
    frames = []
    try:
        for _ in states:
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Incomplete history {p.index}")
            frames.append(resize_rgb_chw(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), 160))
    finally:
        video.release()
    controls = p.actions[: p.handoff].astype(np.float32)
    if len(frames) != p.handoff + 1:
        raise ValueError("Missing handoff")
    return np.stack(frames), states, controls


@torch.inference_mode()
def state(model, inputs, marker):
    temporal = isinstance(model, ArkTemporalDiffusionPolicy)
    cache = model.init_cache() if temporal else None
    frames, poses, controls = inputs
    for t, frame in enumerate(frames):
        if not temporal and t not in (4, len(frames) - 1):
            continue
        if marker is not None and t < 5:
            frame = _draw_cue_marker_chw(frame, *marker)
        image = torch.from_numpy(frame)
        if temporal:
            last = torch.from_numpy(controls[t - 1]) if t else torch.zeros(7)
            h, _, _, _ = model.observe_step(image, torch.from_numpy(poses[t]), cache, prev_action=last, task_id=0)
        else:
            h = model.encoder(image[None])
        if t == 4:
            visible = h.flatten().numpy().copy()
    return h.flatten().numpy().copy(), visible


def encode(model, inputs, centers):
    null, _ = state(model, inputs, None)
    pairs = [state(model, inputs, centers[g]) for g in ("near", "far")]
    current, visible = (np.stack(v) for v in zip(*pairs, strict=True))
    return dict(
        single=current,
        difference=current - null,
        visible=visible,
        coordinates=np.asarray([centers["near"], centers["far"]], dtype=np.float64),
    )


def features(data: Path, name: str, out: Path):
    import cv2

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Run CPU replay with CUDA hidden")
    model, training, info = load_policy(data / "iros27/ark" / name)
    if info["grad_steps"] != info["grad_steps_at_probe_start"]:
        raise ValueError("Weights changed at final probe")
    items = history_examples(data, test=False) + history_examples(data, test=True)
    if any((100, p.index) in training for p in items) or len({p.index for p in items}) != TRAIN + TEST:
        raise ValueError("Readout and learner training histories overlap")
    arrays = []
    source = hashlib.sha256()
    for n, p in enumerate(items, 1):
        inputs = recording(p)
        source.update(str(p.index).encode())
        for value in inputs:
            source.update(np.ascontiguousarray(value).tobytes())
        arrays.append(encode(model, inputs, p.centers))
        if n % 16 == 0:
            print(name, n, flush=True)
    merged = {key: np.stack([a[key] for a in arrays]) for key in METHODS}
    out.mkdir(parents=True, exist_ok=True)
    file = out / f"{name}.npz"
    np.savez_compressed(file, indices=np.array([p.index for p in items]), **merged)
    info.update(
        features=file_digest(file),
        recordings=source.hexdigest(),
        code=file_digest(Path(__file__)),
        inputs={f"prefix_{p.index}": file_digest(p.path) for p in items[TRAIN:]},
    )
    (out / f"{name}.json").write_text(json.dumps(info, sort_keys=True, indent=2) + "\n")
    for key, x in merged.items():
        scores = decoded(x)
        print(name, key, summary(scores), flush=True)


def summary(scores, paths=None):
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] != 2 or not np.isfinite(scores).all():
        raise ValueError("Need one score per request")
    chooses_far = scores > 0
    correct = chooses_far == np.array([False, True])
    report = {
        "individual_correct": int(correct.sum()),
        "both_correct": int(correct.all(1).sum()),
        "both_wrong": int((~correct).all(1).sum()),
        "same_choice": int((chooses_far[:, 0] == chooses_far[:, 1]).sum()),
        "ranked": float(np.sum((1 + np.sign(scores[:, 1] - scores[:, 0])) / 2)),
    }
    if paths is not None:
        # axes: layout, selected path (near/far), actual plate predicate (near/far)
        if paths.shape != (len(scores), 2, 2) or not np.isin(paths, (0, 1)).all() or (paths.sum(2) > 1).any():
            raise ValueError("Invalid teacher outcomes")
        placed = paths[np.arange(len(scores))[:, None], chooses_far.astype(int), np.array([0, 1])]
        report.update(oracle_execution_successes=int(placed.sum()), oracle_execution_both=int(placed.all(1).sum()))
    return report


def gain(new, old):
    targets = np.array([False, True])
    changes = ((new > 0) == targets).astype(float) - ((old > 0) == targets)
    lo, hi = cluster_bootstrap_interval(changes.ravel(), np.repeat(np.arange(len(new)), 2), draws=10000, seed=0)
    return dict(diff_pp=round(100 * float(changes.mean()), 5), ci_pp=[round(100 * x, 5) for x in (lo, hi)])


def outcomes(raw: Path, out: Path):
    config, audit = provenance(raw, "retarget")
    if config["experiment"] != "history_control" or len(config["indices"]) != TEST:
        raise ValueError("Wrong trajectory collection")
    first = None
    rows = []
    audit["logs"] = {}
    for g in GOALS:
        obs = {(r.task, r.episode_id): r for r in load_episodes(raw / g)}
        if first is None:
            first = obs
        for k in matched_keys(first, obs, same_instruction=True):
            r = obs[k]
            c = r.controller
            if (
                r.task != TASK
                or r.layout_seed != 100
                or not r.layout_per_episode
                or c["goal"] != g
                or not r.layout_truth
                or c["mode"] != "retarget_control"
                or r.episode_id not in config["indices"]
                or r.success != r.episode_stats["carrot_on_plate"]
            ):
                raise ValueError("Invalid paired execution")
            rows.append(
                dict(
                    index=r.episode_id,
                    goal=g,
                    handoff=c["handoff"],
                    steps=r.steps,
                    rise_mm=c["rise_mm"],
                    initial_error_m=c["initial_error_m"],
                    near=int(r.episode_stats["carrot_on_other_plate"]),
                    far=int(r.episode_stats["carrot_on_plate"]),
                )
            )
        audit["logs"][g] = file_digest(raw / g / "episodes.jsonl")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paths.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    audit["paths"] = file_digest(out / "paths.csv")
    (out / "paths.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")


def score(out: Path):
    info = json.loads((out / "paths.json").read_text())
    if file_digest(out / "paths.csv") != info["paths"]:
        raise ValueError("Unexpected physical trial table")
    with (out / "paths.csv").open() as f:
        trials = list(csv.DictReader(f))
    paths = {(int(r["index"]), r["goal"]): (int(r["near"]), int(r["far"])) for r in trials}
    test = sorted(set(i for i, _ in paths))
    if (
        len(test) != TEST
        or len(trials) != 2 * TEST
        or paths.keys() != {(i, g) for i in test for g in GOALS}
        or any(not 600 <= i < 700 for i in test)
    ):
        raise ValueError("Wrong test layouts")
    reached = np.array([[paths[i, "near"], paths[i, "far"]] for i in test])
    result = {
        "layouts": TEST,
        "oracle_near": int(reached[:, 0, 0].sum()),
        "oracle_far": int(reached[:, 1, 1].sum()),
        "oracle_both": int((reached[:, 0, 0] * reached[:, 1, 1]).sum()),
        "arms": {},
    }
    common = None
    for name in CUE:
        file = out / f"{name}.npz"
        meta = json.loads(file.with_suffix(".json").read_text())
        if (
            file_digest(file) != meta["features"]
            or meta["inputs"] != info["inputs"]
            or meta["grad_steps"] != meta["grad_steps_at_probe_start"]
        ):
            raise ValueError("Changed inputs")
        with np.load(file, allow_pickle=False) as z:
            ids = z["indices"].tolist()
            if (
                len(ids) != TRAIN + TEST
                or sorted(set(ids)) != ids
                or ids[TRAIN:] != test
                or not all(410 <= i < 600 for i in ids[:TRAIN])
            ):
                raise ValueError("Invalid readout split")
            identity = ids, meta["recordings"], meta["code"], z["coordinates"].tobytes()
            if common is not None and common != identity:
                raise ValueError("History inputs differ across arms")
            common = identity
            if meta["policy_type"] == "markov" and (
                np.any(z["difference"]) or not np.array_equal(z["single"][:, 0], z["single"][:, 1])
            ):
                raise ValueError("The memory-free model used information after the cue vanished")
            scores = {k: decoded(z[k]) for k in METHODS}
            report = {k: summary(x, reached) for k, x in scores.items()}
            report["difference_minus_single"] = gain(scores["difference"], scores["single"])
            result["arms"][name] = report
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", choices=CUE)
    mode.add_argument("--paths", type=Path, help="Raw held-out physical outcomes")
    mode.add_argument("--check", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.run:
        if args.data is None:
            p.error("--data must point to the private study root")
        features(args.data, args.run, args.out)
        return
    if args.paths:
        outcomes(args.paths, args.out)
        (args.out / "summary.json").write_text(
            json.dumps(score(args.out), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
    if score(args.out) != json.loads((args.out / "summary.json").read_text()):
        raise SystemExit("Stale single-history results")
    print("Refit single-history readouts and verified both physical alternatives for each layout.")


if __name__ == "__main__":
    main()
