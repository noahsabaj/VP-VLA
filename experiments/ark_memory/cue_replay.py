"""Compare two cue histories on identical planner observations and actions, without simulator feedback."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiments.ark_memory.memory_probes import _draw_cue_marker_chw
from vpvla.controllers.live_imitation import resize_rgb_chw
from vpvla.live.ark_policy import ArkTemporalDiffusionConfig, ArkTemporalDiffusionPolicy
from vpvla.live.network import LiveDiffusionConfig, LiveDiffusionPolicy
from vpvla.live.weights import load_policy_state
from vpvla.provenance import file_digest
from vpvla.schema import load_episodes

COUNT = 48
STEPS = 31
WINDOWS = {"early": (4, 12, 30), "visible": (30,)}


def collect(data: Path, traces: Path):
    """Read the original private videos. Keep the cache of resized prefixes on the lab host."""
    import cv2

    cv2.setNumThreads(1)
    sources = data / "marriage/data/planner_demos_reworded/meta/sources.jsonl"
    selected = {}
    for item in map(json.loads, sources.read_text().splitlines()):
        task, layout, idx = item["episode_key"].split("/")
        if (
            task == "CarrotOnFarPlate-v0"
            and layout == "e100"
            and int(idx) >= 300
            and item["success"]
            and item["rewording"] is None
        ):
            folder = Path(item["source"]).resolve()
            if not folder.is_relative_to((data / "selector_dev").resolve()) or int(idx) in selected:
                raise ValueError("Unexpected or duplicate demonstration source")
            selected[int(idx)] = folder
    traces.mkdir(parents=True, exist_ok=False)
    records = {}
    for index, folder in sorted(selected.items()):
        meta = json.loads((folder / "meta.json").read_text())
        if meta["episode_key"] != f"CarrotOnFarPlate-v0/e100/{index}" or meta["goals"] != [[0, 1]]:
            raise ValueError("Unexpected demonstration identity or target")
        if meta["steps"] < STEPS:
            continue
        with np.load(folder / "episode.npz", allow_pickle=False) as z:
            mask = z["object_map"][0]
            state = z["states"][:STEPS]
            action = z["actions"][:STEPS]
            xyz = z["object_xyz"]
            observed = z["states"]
        if not all("plate" in x for x in meta["objects"][1:3]):
            raise ValueError("Expected two plates after the carrot")
        # The object map uses one-based IDs. In this task plate 2 is the far target.
        centers = []
        for label in (3, 2):
            y, x = np.where(mask == label)
            if len(x) >= 15:
                centers.append([x.mean() / (mask.shape[1] - 1), y.mean() / (mask.shape[0] - 1)])
        if len(centers) != 2:
            continue
        cap = cv2.VideoCapture(str(folder / "frames.mp4"))
        frames = []
        try:
            for _ in range(STEPS):
                ok, bgr = cap.read()
                if not ok:
                    raise ValueError(f"Short demonstration video at {index}")
                frames.append(resize_rgb_chw(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), 160))
        finally:
            cap.release()
        path = traces / f"{index}.npz"
        axis = plate_axis(xyz, observed)
        np.savez(path, frames=np.stack(frames), state=state, action=action, centers=centers, axis=axis)
        records[index] = file_digest(path)
        if len(records) == COUNT:
            break
    if len(records) != COUNT:
        raise ValueError(f"Expected {COUNT} complete held-out prefixes, found {len(records)}")
    (traces / "traces.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")


def plate_axis(xyz, states):
    """Near-to-far axis in arm coordinates. Bridge uses a half turn about world Z."""
    # Object zero is the carrot. Object one is the requested far plate in these recordings.
    axis = np.asarray(xyz[0, 2, :2] - xyz[0, 1, :2], dtype=float)
    lifted = np.flatnonzero(xyz[:, 0, 2] - xyz[0, 0, 2] > 0.04)
    if np.linalg.norm(axis) < 1e-5 or len(lifted) < 2:
        raise ValueError("Cannot verify plate direction in a successful trajectory")
    # Check the convention against episode motion while the gripper carries the carrot.
    start, end = lifted[0], lifted[-1]
    world = xyz[end, 0, :2] - xyz[start, 0, :2]
    base = states[end, :2] - states[start, :2]
    if np.linalg.norm(base + world) >= np.linalg.norm(base - world):
        raise ValueError("Recorded wrist and object motion disagree on the coordinate convention")
    return axis / np.linalg.norm(axis)


def projected_mm(near, far, axis):
    """Average the far-minus-near command change along the near-to-far axis."""
    delta = far[..., :2, :2] - near[..., :2, :2]
    return float(1000 * np.mean(delta @ axis))


def readout(features: np.ndarray) -> np.ndarray:
    """Per-pair far-vs-near ranking on four disjoint, layout-grouped folds."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != 2 or len(x) < 4 or not np.isfinite(x).all():
        raise ValueError("Expected finite (layouts,2,features) input")
    scores = np.zeros(len(x))
    for fold in range(4):
        test = np.arange(len(x)) % 4 == fold
        train = x[~test].reshape(-1, x.shape[-1])
        center, scale = train.mean(0), train.std(0)
        scale[scale < 1e-8] = 1
        a = (train - center) / scale
        y = np.tile([-1.0, 1.0], (~test).sum())
        coeff = np.linalg.solve((a @ a.T) / a.shape[1] + np.eye(len(a)), y)
        weight = a.T @ coeff / a.shape[1]
        delta = ((x[test, 1] - x[test, 0]) / scale) @ weight
        scores[test] = (np.sign(delta) + 1) / 2
    return scores


def rms_mm(left: np.ndarray, right: np.ndarray) -> float:
    """RMS Euclidean translation difference across two executed steps and any candidate axis."""
    delta = np.asarray(left)[..., :2, :3] - np.asarray(right)[..., :2, :3]
    return float(1000 * np.sqrt(np.mean(np.sum(delta**2, axis=-1))))


def load_policy(run: Path):
    info = json.loads((run / "config.json").read_text())
    if (
        not info["shared_task_id"]
        or info["probe"] != "cue_flash"
        or info["cue_steps"] != 5
        or info["execute_steps"] != 2
    ):
        raise ValueError("Expected the shared-task-id five-frame cue configuration")
    last = json.loads((run / "live_curve.jsonl").read_text().splitlines()[-1])
    if last["active_wall_seconds"] < 60 * info["minutes"]:
        raise ValueError("Incomplete cue run")
    checkpoint = run / "checkpoints" / (last["probe_tag"] + ".pt")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True)
    kind = ckpt["policy_type"]
    if kind == "ark":
        model = ArkTemporalDiffusionPolicy(ArkTemporalDiffusionConfig.from_dict(ckpt["ark_policy_cfg"]))
    elif kind == "markov":
        model = LiveDiffusionPolicy(LiveDiffusionConfig.from_dict(ckpt["model_cfg"]))
    else:
        raise ValueError(f"Unexpected policy {kind}")
    if kind != info["policy_type"]:
        raise ValueError("Checkpoint policy type differs from run configuration")
    load_policy_state(model, ckpt["model_state"])
    training = load_episodes(run / "train_rollouts")
    if len(training) != last["train_episodes"] or any(not r.layout_per_episode for r in training):
        raise ValueError("Missing or unidentifiable training layouts")
    observed = {(r.layout_seed, r.episode_id) for r in training}
    return (
        model.eval(),
        observed,
        {
            "checkpoint": checkpoint.name,
            "sha256": file_digest(checkpoint),
            "grad_steps": ckpt["grad_steps"],
            "policy_type": kind,
            "grad_steps_at_probe_start": last["learner_status"]["grad_steps"],
        },
    )


@torch.inference_mode()
def responses(model, trace, index: int, plate: int, window: str):
    """Replay one counterfactual history, without feeding any predicted action into later frames."""
    temporal = isinstance(model, ArkTemporalDiffusionPolicy)
    cache = model.init_cache() if temporal else None
    frames, states, actions = (trace[k] for k in ("frames", "state", "action"))
    center = trace["centers"][plate]
    first = 0 if window == "early" else STEPS - 5
    results = {}
    for step, frame in enumerate(frames):
        if not temporal and step not in WINDOWS[window]:
            continue
        if first <= step < first + 5:
            frame = _draw_cue_marker_chw(frame, *center)
        image = torch.from_numpy(frame)
        state = torch.tensor(states[step], dtype=torch.float32)
        previous = torch.tensor(actions[step - 1], dtype=torch.float32) if step else torch.zeros(7)
        selected = []
        candidates = []
        if step in WINDOWS[window]:
            for draw in range(2):
                seed = zlib.crc32(f"replay/{index}/{step}/{draw}".encode())
                params = {
                    "eta": 0.0,
                    "task_id": 0,
                    "num_candidates": 8,
                    "generator": torch.Generator().manual_seed(seed),
                }
                if temporal:
                    chunk, _, all_actions, _ = model.sample_chunks_step(
                        image, state, copy.deepcopy(cache), prev_action=previous, **params
                    )
                else:
                    chunk, _, all_actions = model.sample_chunks(image, state, **params)
                selected.append(chunk)
                candidates.append(all_actions)
        if temporal:
            hidden, _, _, _ = model.observe_step(image, state, cache, prev_action=previous, task_id=0)
        else:
            hidden = model.encoder(image[None].float() / 255.0)
        if selected:
            results[step] = (hidden.flatten().numpy().copy(), np.stack(selected), np.stack(candidates))
    return results


def compare(model, trace, index: int):
    for window, steps in WINDOWS.items():
        left, right = (responses(model, trace, index, p, window) for p in (0, 1))
        for step in steps:
            near, far = left[step], right[step]
            measure = {
                "selected_mm": rms_mm(near[1], far[1]),
                "candidates_mm": rms_mm(near[2], far[2]),
                "redraw_mm": rms_mm(np.stack([near[1][0], far[1][0]]), np.stack([near[1][1], far[1][1]])),
            }
            if "axis" in trace:
                measure["selected_projection_mm"] = projected_mm(near[1], far[1], trace["axis"])
                measure["candidates_projection_mm"] = projected_mm(near[2], far[2], trace["axis"])
            if isinstance(model, LiveDiffusionPolicy) and window == "early" and step >= 5:
                if measure["candidates_mm"] or measure["selected_mm"] or not np.array_equal(near[0], far[0]):
                    raise ValueError("A memoryless model received different late observations or noise")
            yield f"{window}_{step}", measure, np.stack([near[0], far[0]])


def summarize(rows: list[dict]):
    buckets = defaultdict(list)
    for r in rows:
        buckets[r["condition"]].append(r)
    if set(buckets) != {f"{k}_{s}" for k, steps in WINDOWS.items() for s in steps}:
        raise ValueError("Incomplete cue timing controls")
    out = {}
    layouts = None
    for label, group in buckets.items():
        indices = {int(r["index"]) for r in group}
        if len(indices) != COUNT or len(group) != COUNT or (layouts is not None and indices != layouts):
            raise ValueError("Incomplete or duplicate cue layout pairs")
        layouts = indices
        result = {}
        for k in ("selected_mm", "candidates_mm", "redraw_mm"):
            v = np.asarray([float(r[k]) for r in group])
            if not np.isfinite(v).all() or np.min(v) < 0:
                raise ValueError("Invalid displacement")
            result[k] = round(float(np.median(v)), 7)
        ranks = [float(r["rank"]) for r in group]
        if not set(ranks) <= {0.0, 0.5, 1.0}:
            raise ValueError("Invalid paired rank")
        result["ranking_pct"] = round(100 * float(np.mean(ranks)), 2)
        if "selected_projection_mm" in group[0]:
            for k in ("selected", "candidates"):
                proj = np.array([float(r[k + "_projection_mm"]) for r in group])
                if not np.all(np.abs(proj) <= np.array([float(r[k + "_mm"]) for r in group]) + 1e-9):
                    raise ValueError("Projection exceeds the RMS command change")
                means = np.random.default_rng(0).choice(proj, (10000, len(proj))).mean(1)
                result[k + "_projection_mm"] = {
                    "mean": round(float(proj.mean()), 7),
                    "ci": [round(float(q), 7) for q in np.quantile(means, [0.025, 0.975])],
                    "positive": int(np.sum(proj > 0)),
                }
        out[label] = result
    return out


def audit(traces: Path, run: Path, out: Path):
    model, observed, info = load_policy(run)
    records = json.loads((traces / "traces.json").read_text())
    by_label = defaultdict(list)
    for i, idx in enumerate(sorted(map(int, records))):
        path = traces / f"{idx}.npz"
        if (100, idx) in observed or idx < 300 or file_digest(path) != records[str(idx)]:
            raise ValueError(f"Overlapping or changed replay {idx}")
        with np.load(path, allow_pickle=False) as f:
            trace = dict(f)
        for label, measure, features in compare(model, trace, idx):
            by_label[label].append((idx, measure, features))
        if (i + 1) % 8 == 0:
            print(run.name, i + 1, flush=True)
    rows = []
    for label, items in by_label.items():
        ranked = readout(np.stack([item[2] for item in items]))
        for (idx, measure, _), rank in zip(items, ranked, strict=True):
            rows.append({"condition": label, "index": idx, **measure, "rank": float(rank)})
    result = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    with (out / (run.name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    info.update(
        traces_sha256=file_digest(traces / "traces.json"),
        decoder_sha256=file_digest(Path(__file__)),
        torch=torch.__version__,
        results=result,
    )
    (out / (run.name + ".json")).write_text(json.dumps(info, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(run.name, result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--collect-from", type=Path)
    parser.add_argument("--runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.collect_from:
        collect(args.collect_from.resolve(), args.traces)
    if args.runs and args.out:
        for run in args.runs:
            audit(args.traces, run, args.out)
    elif args.runs or not args.collect_from:
        parser.error("Supply --collect-from or both --runs and --out")


if __name__ == "__main__":
    main()
