"""Paired CPU-only imitation measurements at each saved checkpoint of a live run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from experiments.learning_audit import LIVE, summarize
from vpvla.controllers.live_imitation import resize_rgb_chw
from vpvla.live.network import LiveDiffusionConfig, LiveDiffusionPolicy
from vpvla.live.weights import load_policy_state
from vpvla.provenance import file_digest
from vpvla.schema import load_episodes

COUNT = 24
WINDOWS = 4
HORIZON = 5
DRAWS = 8
OUT = Path(__file__).resolve().parents[1] / "learning_results/actions"


@dataclass
class Sample:
    index: int
    start: np.ndarray
    frames: np.ndarray
    states: np.ndarray
    actions: np.ndarray

    def fingerprint(self):
        h = hashlib.sha256()
        for data in (self.start, self.frames, self.states, self.actions):
            h.update(np.ascontiguousarray(data).tobytes())
        return h.hexdigest()


def anchors(slots):
    """One fixed observation at the middle of each quartile of complete chunks."""
    if len(slots) < WINDOWS:
        raise ValueError("Too few complete action windows")
    return slots[(np.arange(WINDOWS) * 2 + 1) * len(slots) // (2 * WINDOWS)]


def from_buffer(data, training):
    if (
        data["total_steps_written"] != data["size"]
        or data["total_episodes"] != len(training)
        or data["size"] != sum(r.steps for r in training)
    ):
        raise ValueError("Missing or overwritten learner records")
    valid = data["imitation_valid"] & data["masks"].all(axis=1)
    samples = []
    for i, r in enumerate(training):
        idx = np.flatnonzero(data["episode_ids"] == i)
        if (
            r.episode_id != i
            or not np.array_equal(data["step_in_ep"][idx], np.arange(r.steps))
            or not np.all(data["success"][idx] == r.success)
            or data["intervened"][idx].sum() != r.controller["intervened_steps"]
        ):
            raise ValueError(f"Unmatched episode {i}")
        slots = idx[valid[idx]]
        if not r.success or len(slots) < WINDOWS or len(samples) == COUNT:
            continue
        pick = anchors(slots)
        positions = pick[:, None] + np.arange(HORIZON)
        if (
            not (data["episode_ids"][positions] == i).all()
            or not data["intervened"][positions].all()
            or not np.array_equal(data["chunks"][pick], data["actions"][positions])
        ):
            raise ValueError("Chunk escaped its successful intervention")
        samples.append(
            Sample(i, data["step_in_ep"][pick], data["frames"][pick], data["states"][pick], data["chunks"][pick])
        )
    if len(samples) != COUNT:
        raise ValueError("Insufficient training examples")
    return samples


def early(run: Path, training, mark):
    # Only the owner-created replay snapshot contains NumPy arrays. Keep the restricted
    # weights reader for both that file and all the inference-only state dictionaries.
    types = [
        np.core.multiarray._reconstruct,
        np.ndarray,
        np.dtype,
        *(type(np.dtype(t)) for t in ("uint8", "float32", "float64", "int32", "int64", "bool", "uint32", "uint64")),
    ]
    with torch.serialization.safe_globals(types):
        latest = torch.load(run / "checkpoints/latest.pt", weights_only=True, map_location="cpu", mmap=True)
        if (latest["grad_steps"], latest["policy_version"]) != (mark["updates"], mark["policy_version"]):
            raise ValueError("Replay snapshot is from a different update")
        return from_buffer(latest["buffer"], training)


def demos(root: Path, task: str, seen: set[int]):
    import cv2

    cv2.setNumThreads(1)
    folder = root / "selector_dev/demos_planner_iid100" / task / "demos" / task / "e100"
    data = []
    for i in range(600, 700):
        d = folder / str(i)
        entry = json.loads((d / "meta.json").read_text())
        if entry["episode_key"] != f"{task}/e100/{i}" or entry["first_step"]:
            raise ValueError("Wrong archive identity")
        if not entry["success"]:
            continue
        if i in seen:
            raise ValueError("Held-out demonstration entered training")
        with np.load(d / "episode.npz", allow_pickle=False) as z:
            y = z["actions"].astype(np.float32)
            state = z["states"].astype(np.float32)
        if len(y) != entry["steps"] or len(y) != len(state):
            raise ValueError("Mismatched labels")
        slots = anchors(np.arange(len(y) - HORIZON + 1))
        reader = cv2.VideoCapture(str(d / "frames.mp4"))
        try:
            frames = []
            for t in range(len(y)):
                ok, bgr = reader.read()
                if not ok:
                    raise ValueError(f"Missing video frame at {i}/{t}")
                if t in slots:
                    frames.append(resize_rgb_chw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 160))
        finally:
            reader.release()
        data.append(Sample(i, slots, np.stack(frames), state[slots], y[slots[:, None] + np.arange(HORIZON)]))
        if len(data) == COUNT:
            return data
    raise ValueError("Insufficient held-out demonstrations")


def frozen(path: Path, point):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    if saved["policy_type"] != "markov" or (saved["grad_steps"], saved["policy_version"]) != (
        point["updates"],
        point["policy_version"],
    ):
        raise ValueError("Snapshot not paired with its recorded probe")
    policy = LiveDiffusionPolicy(LiveDiffusionConfig.from_dict(saved["model_cfg"]))
    load_policy_state(policy, saved["model_state"])
    return policy.eval()


@torch.inference_mode()
def measure(model, sample: Sample):
    x, state, y = (torch.from_numpy(v) for v in (sample.frames, sample.states, sample.actions))
    if x.shape != (WINDOWS, 3, 160, 160) or state.shape != (WINDOWS, 8) or y.shape != (WINDOWS, HORIZON, 7):
        raise ValueError("Inconsistent probe shape")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10_000 + sample.index)
        loss = float(
            model.compute_loss(
                x.repeat(DRAWS, 1, 1, 1),
                state.repeat(DRAWS, 1),
                y.repeat(DRAWS, 1, 1),
                torch.ones((WINDOWS * DRAWS, HORIZON)),
            )
        )
    estimate = []
    for image, s, t in zip(x, state, sample.start, strict=True):
        generator = torch.Generator().manual_seed(100_000 + 1000 * sample.index + int(t))
        chunk, _, _ = model.sample_chunks(image, s, task_id=0, num_candidates=8, eta=0.0, generator=generator)
        estimate.append(chunk[:2])
    error = np.stack(estimate) - sample.actions[:, :2]
    translation_mm = 1000 * np.sqrt((error[:, :, :3] ** 2).sum(axis=-1).mean())
    return dict(loss=loss, translation_mm=float(translation_mm), grip_errors=int((abs(error[:, :, 6]) > 0.5).sum()))


def aggregate(rows):
    groups = defaultdict(dict)
    identity = {}
    for row in rows:
        key = row["probe"], row["cohort"]
        i = int(row["episode"])
        if key[1] not in ("replay", "archive") or i in groups[key]:
            raise ValueError("Unexpected or repeated action sample")
        if (key[1] == "archive") != (600 <= i < 700):
            raise ValueError("Wrong demonstration split")
        tag = row["input_sha256"]
        if len(tag) != 64 or identity.setdefault((key[1], i), tag) != tag:
            raise ValueError("Fixed action examples changed")
        loss, mm, grip = float(row["loss"]), float(row["translation_mm"]), int(row["grip_errors"])
        if not 0 <= loss < math.inf or not 0 <= mm < math.inf or not 0 <= grip <= 2 * WINDOWS:
            raise ValueError("Invalid measurement")
        groups[key][i] = (loss, mm, grip)
    if not groups or len(identity) != COUNT * 2:
        raise ValueError("Missing or changed action examples")
    report = {}
    for tag in sorted({p for p, _ in groups}):
        report[tag] = {}
        for bucket in ("replay", "archive"):
            points = groups[tag, bucket]
            if len(points) != COUNT:
                raise ValueError(f"Incomplete {tag} measurements")
            losses, distances, errors = zip(*points.values(), strict=True)
            report[tag][bucket] = dict(
                denoising_mse=round(statistics.mean(losses), 7),
                median_translation_mm=round(statistics.median(distances), 5),
                grip_errors=sum(errors),
                commands=COUNT * WINDOWS * 2,
            )
    return report


def run(root: Path, name: str, out: Path):
    if torch.cuda.is_available():
        raise ValueError("Hide CUDA devices for the CPU-only audit")
    torch.set_num_threads(1)
    path = root / "iros27/live" / name
    config = json.loads((path / "config.json").read_text())
    if (
        config["use_visual_prompts"]
        or config["train_layout_seed"] != 100
        or len(config["tasks"]) != 1
        or config["image_size"] != 160
        or config["chunk_horizon"] != 5
        or config["execute_steps"] != 2
    ):
        raise ValueError("Unexpected training scheme")
    record, _, _ = summarize(path, memory=False)
    train = load_episodes(path / ("offline_demos" if config["update_mode"] == "offline" else "train_rollouts"))
    seen = {r.episode_id for r in train}
    samples = {"replay": early(path, train, record["last"]), "archive": demos(root, config["tasks"][0], seen)}
    first = next(p for p in record["curve"] if p["train_n"] > 0)
    if first["train_n"] <= samples["replay"][-1].index:
        raise ValueError("Selected trajectories were not all present by the first trained probe")
    rows = []
    meta = dict(
        task=config["tasks"][0],
        checkpoints={},
        torch=torch.__version__,
        source=file_digest(Path(__file__)),
        journal=file_digest(path / "train_episodes.jsonl"),
        training_episodes=len(train),
    )
    for point in record["curve"]:
        tag = point["probe"]
        checkpoint = path / "checkpoints" / (tag + ".pt")
        model = frozen(checkpoint, point)
        meta["checkpoints"][tag] = dict(
            sha256=file_digest(checkpoint), updates=point["updates"], success=point["successes"]
        )
        for cohort, data in samples.items():
            for sample in data:
                rows.append(
                    dict(
                        probe=tag,
                        cohort=cohort,
                        episode=sample.index,
                        input_sha256=sample.fingerprint(),
                        **measure(model, sample),
                    )
                )
        print(name, tag, point["successes"], flush=True)
    meta["scores"] = aggregate(rows)
    out.mkdir(exist_ok=True, parents=True)
    with (out / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (out / (name + ".json")).write_text(json.dumps(meta, indent=2, sort_keys=True, allow_nan=False) + "\n")


def translation_change(rows, cohort, baseline, last):
    """Resample demonstrations jointly, keeping all windows from one trajectory together."""

    def extract(tag):
        subset = [r for r in rows if r["cohort"] == cohort and r["probe"] == tag]
        subset.sort(key=lambda x: int(x["episode"]))
        if len(subset) != COUNT or len({r["episode"] for r in subset}) != COUNT:
            raise ValueError("Incomplete matched trajectories")
        return [(int(r["episode"]), r["input_sha256"]) for r in subset], np.array(
            [float(r["translation_mm"]) for r in subset]
        )

    old, before = extract(baseline)
    new, after = extract(last)
    if new != old:
        raise ValueError("Changed matched trajectories")
    pick = np.random.default_rng(0).integers(0, COUNT, (10000, COUNT))
    distribution = np.median(after[pick], axis=1) - np.median(before[pick], axis=1)
    return {
        "reference": baseline,
        "comparison": last,
        "improved": int((after < before).sum()),
        "median_difference_mm": round(float(np.median(after) - np.median(before)), 5),
        "interval_mm": [round(float(x), 5) for x in np.quantile(distribution, [0.025, 0.975])],
    }


def verify(out: Path):
    common = {}
    reference = json.loads((out.parent / "runs.json").read_text())
    if {r["name"] for r in reference if r["name"] in LIVE} != set(LIVE):
        raise ValueError("Missing live learning histories")
    for name in LIVE:
        report = json.loads((out / (name + ".json")).read_text())
        curve = next(r for r in reference if r["name"] == name)
        if report["journal"] != curve["training_sha256"] or set(report["checkpoints"]) != {
            p["probe"] for p in curve["curve"]
        }:
            raise ValueError("Training run changed")
        with (out / (name + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        scores = aggregate(rows)
        if scores != report["scores"] or set(scores) != set(report["checkpoints"]):
            raise ValueError(f"Stale frozen measurements for {name}")
        for p in curve["curve"]:
            ck = report["checkpoints"][p["probe"]]
            if ck["updates"] != p["updates"] or ck["success"] != p["successes"]:
                raise ValueError("Wrong probe trajectory")
        cohort = {r["episode"]: r["input_sha256"] for r in rows if r["cohort"] == "archive"}
        if common.setdefault(report["task"], cohort) != cohort:
            raise ValueError("Different held-out recordings across runs")
        trained = [p["probe"] for p in curve["curve"] if p["train_n"] > 0]
        if len(trained) > 1:
            for tag in dict.fromkeys((trained[0], trained[-2])):
                print(name, "archive", translation_change(rows, "archive", tag, trained[-1]))
    print("Verified fixed windows and action summaries for all four learning runs.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run", choices=LIVE)
    g.add_argument("--check", action="store_true")
    p.add_argument("--data", type=Path)
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.check:
        verify(args.out)
    elif args.data:
        run(args.data, args.run, args.out)
    else:
        p.error("--data required for lab evaluation")


if __name__ == "__main__":
    main()
