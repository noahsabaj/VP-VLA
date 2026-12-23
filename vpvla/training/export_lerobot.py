"""Export recorded demonstrations into LeRobot v2.0 + VP-VLA visual prompts (.npz) for starVLA fine-tuning."""

from __future__ import annotations

import json
import re
import shutil
from collections import defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.services.visual_prompts import SUBTASK_SPLIT, split_subtasks

from .demos import FPS, DemoEntry, discover_demos, filter_demos
from .rewordings import FAMILIES, rewording

CHUNK = 1000
VIDEO_KEY = "observation.images.image_0"
STATE_NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "pad", "gripper"]
ACTION_NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]
STAT_NAMES = ("mean", "std", "min", "max", "q01", "q99")
WORDS = {
    "bridge_carrot_generated_modified": "carrot",
    "bridge_plate_objaverse_larger": "plate",
    "bridge_spoon_generated_modified": "spoon",
    "table_cloth_generated_shorter": "towel",
    "green_cube_3cm": "green block",
    "yellow_cube_3cm": "yellow block",
    "baked_green_cube_3cm": "green block",
    "baked_yellow_cube_3cm": "yellow block",
    "eggplant": "eggplant",
    "dummy_sink_target_plane": "yellow basket",
}
# In a single-goal instruction, "and" may also join two words ("sliced and fried"), so a new part needs a verb.
CLAUSE_SPLIT = (
    rf"(?:{SUBTASK_SPLIT})(?=(?:then\s+)?"
    r"(?:pick|put|lay|take|rest|stack|lower|grab|find|place|move|set|drop|leave|transfer)\b)"
)
PLACE_WORDS = (" on ", " onto ", " upon ", " in ", " into ", " to ")
LABEL_NOTE = "from the recorded episode, not a VLM"
SETTLED = 0.03
LEAD = 5


def episode_instructions(meta: dict[str, Any], family: str | None = None) -> list[str]:
    if family is None:
        return list(meta["instructions"])
    try:
        return [rewording(meta["env_name"], family, meta["episode_key"])] * int(meta["steps"])
    except KeyError:
        raise ValueError(f"{meta['episode_key']}: no training rewordings for {meta['env_name']}") from None


def modality_json() -> dict[str, Any]:
    """Describe the columns. Chunks past the end of an episode repeat an absolute value and hold zero for a delta.

    Exports before 2026-12-23 had no `absolute` flags, so their padding repeated the last motion.
    """
    return {
        "state": {n: {"start": i, "end": i + 1} for i, n in enumerate(STATE_NAMES)},
        "action": {n: {"start": i, "end": i + 1, "absolute": n == "gripper"} for i, n in enumerate(ACTION_NAMES)},
        "video": {"image_0": {"original_key": VIDEO_KEY}},
        "annotation": {"human.action.task_description": {"original_key": "task_index"}},
    }


def info_json(episodes: int, frames: int, tasks: int, height: int, width: int) -> dict[str, Any]:
    scalar = {"shape": [1], "names": None}
    return {
        "codebase_version": "v2.0",
        "robot_type": "widowx",
        "total_episodes": episodes,
        "total_frames": frames,
        "total_tasks": tasks,
        "total_videos": episodes,
        "total_chunks": (episodes + CHUNK - 1) // CHUNK,
        "chunks_size": CHUNK,
        "fps": FPS,
        "splits": {"train": f"0:{episodes}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            VIDEO_KEY: {
                "dtype": "video",
                "shape": [height, width, 3],
                "names": ["height", "width", "channel"],
                "video_info": {
                    "video.fps": float(FPS),
                    "video.codec": "h264",
                    "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False,
                    "has_audio": False,
                },
            },
            "observation.state": {"dtype": "float64", "shape": [len(STATE_NAMES)], "names": STATE_NAMES},
            "action": {"dtype": "float64", "shape": [len(ACTION_NAMES)], "names": ACTION_NAMES},
            "timestamp": {"dtype": "float32", **scalar},
            **{k: {"dtype": "int64", **scalar} for k in ("frame_index", "episode_index", "index", "task_index")},
        },
    }


def checkpoint_stats(path: str | Path, tag: str = "oxe_bridge") -> dict[str, Any]:
    s = json.loads(Path(path).read_text(encoding="utf-8"))[tag]
    return {
        "action": {k: list(s["action"][k]) for k in STAT_NAMES},
        "observation.state": {k: list(s["state"][k]) for k in STAT_NAMES},
    }


def data_stats(actions: np.ndarray, states: np.ndarray) -> dict[str, Any]:
    def one(x: np.ndarray) -> dict[str, list[float]]:
        return {
            "mean": x.mean(0).tolist(),
            "std": x.std(0).tolist(),
            "min": x.min(0).tolist(),
            "max": x.max(0).tolist(),
            "q01": np.quantile(x, 0.01, axis=0).tolist(),
            "q99": np.quantile(x, 0.99, axis=0).tolist(),
        }

    return {"action": one(actions), "observation.state": one(states)}


def clip_report(actions: np.ndarray, stats: dict[str, Any]) -> list[str]:
    q01, q99 = np.array(stats["action"]["q01"]), np.array(stats["action"]["q99"])
    return [
        f"action.{name}: {100 * np.mean(actions[:, i] < q01[i]):.1f}% below {q01[i]:+.4f}, "
        f"{100 * np.mean(actions[:, i] > q99[i]):.1f}% above {q99[i]:+.4f} (max |v| {np.abs(actions[:, i]).max():.4f})"
        for i, name in enumerate(ACTION_NAMES[:6])
    ]


def _object_word(model: str) -> str:
    return WORDS.get(re.sub(r"_\d+$", "", model), model)


def _is_placing(subtask: str) -> bool:
    return any(w in f" {subtask} " for w in PLACE_WORDS)


def _goal_steps(object_xyz: np.ndarray, goals: list[list[int]]) -> list[int]:
    away = np.linalg.norm(object_xyz - object_xyz[-1], axis=-1) > SETTLED
    return [int(np.flatnonzero(away[:, g[0]])[-1]) + 1 if away[:, g[0]].any() else 0 for g in goals]


def _part_starts(actions: np.ndarray, reached: list[int]) -> list[int]:
    opens = [t for t in range(1, len(actions)) if actions[t, 6] > 0.5 >= actions[t - 1, 6]]
    starts = [0]
    for step in reached[:-1]:
        starts.append(next((t for t in opens if t >= step - LEAD and t > starts[-1]), max(step, starts[-1] + 1)))
    return starts


def _vlm_entries(
    parts: list[str], actions: np.ndarray, names: list[tuple[str, str]], starts: list[int] | None = None
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    gripper_before: str | None = None
    part = 0
    named: dict[str, str | None] = {"target_object": None, "target_location": None}
    for t, action in enumerate(actions):
        gripper = "OPEN" if action[6] > 0.5 else "CLOSED"
        next_part = starts is not None and part + 1 < len(parts) and t >= starts[part + 1]
        if gripper == gripper_before and not next_part:
            continue
        changed = gripper_before is not None and gripper != gripper_before
        decision = "continue"
        if next_part:
            part, decision = part + 1, "proceed"
        elif starts is None and _is_placing(parts[part]) == (gripper == "OPEN"):
            if (changed or gripper == "CLOSED") and part + 1 < len(parts):
                part, decision = part + 1, "proceed" if changed else "continue"
        named["target_object"] = names[part][0]
        if _is_placing(parts[part]):
            named["target_location"] = names[part][1]
        entries.append(
            {
                "frame": t,
                "subtask": parts[part],
                "subtask_idx": part,
                "decision": decision,
                **named,
                "reasoning": LABEL_NOTE,
                "gripper_state_changed": changed,
            }
        )
        gripper_before = gripper
    return entries


def _mask_boxes(masks: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = masks.any(2), masks.any(1)
    present = rows.any(1)
    boxes = np.zeros((len(masks), 4), dtype=np.float32)
    for t in np.flatnonzero(present):
        ys, xs = np.flatnonzero(rows[t]), np.flatnonzero(cols[t])
        boxes[t] = [xs[0], ys[0], xs[-1] + 1, ys[-1] + 1]
    return boxes, present.astype(np.float32)


def _prompt_masks(
    object_map: np.ndarray, entries: list[dict[str, Any]], goals: list[list[int]]
) -> dict[str, np.ndarray]:
    ends = [e["frame"] for e in entries[1:]] + [len(object_map)]
    out: dict[str, np.ndarray] = {}
    for slot, (prefix, key) in enumerate((("target", "target_object"), ("location", "target_location"))):
        masks = np.zeros(object_map.shape, dtype=bool)
        for entry, end in zip(entries, ends, strict=True):
            if entry[key] is not None:
                part = slice(entry["frame"], end)
                np.equal(object_map[part], goals[entry["subtask_idx"]][slot] + 1, out=masks[part])
        out[f"{prefix}_masks"] = masks.view(np.uint8)
        out[f"{prefix}_boxes"], out[f"{prefix}_scores"] = _mask_boxes(masks)
    return out


def episode_visual_prompts(
    folder: Path,
    meta: dict[str, Any],
    actions: np.ndarray,
    object_map: np.ndarray | None,
    object_xyz: np.ndarray | None,
    instruction: str,
    episode: int,
) -> dict[str, np.ndarray]:
    if object_map is None:
        raise ValueError(f"{folder}: recorded without object_map")
    goals, starts = meta["goals"], None
    parts = split_subtasks(instruction.lower())
    if len(goals) == 1:
        parts = [p.strip() for p in re.split(CLAUSE_SPLIT, instruction.lower())]
        part_goals = goals * len(parts)
    elif len(parts) != len(goals) or not all(_is_placing(p) for p in parts):
        raise ValueError(f'{folder}: {len(goals)} goals; "{instruction}" needs one placing part per goal')
    elif object_xyz is None:
        raise ValueError(f"{folder}: multi-goal episode recorded without object_xyz")
    else:
        reached = _goal_steps(object_xyz, goals)
        order = sorted(range(len(goals)), key=lambda i: (reached[i], i))
        parts = [parts[i] for i in order]
        part_goals = [goals[i] for i in order]
        starts = _part_starts(actions, [reached[i] for i in order])
    names = [(_object_word(meta["objects"][o]), _object_word(meta["objects"][p])) for o, p in part_goals]
    entries = _vlm_entries(parts, actions, names, starts)
    return {
        "episode_index": np.array(episode),
        "task_description": np.array(instruction),
        "num_frames": np.array(len(actions)),
        "fps": np.array(float(FPS)),
        "target_object": np.array(entries[-1]["target_object"] or ""),
        "target_location": np.array(entries[-1]["target_location"] or ""),
        **_prompt_masks(object_map, entries, part_goals),
        "vlm_results": np.array(json.dumps(entries)),
    }


def _write_parquet(
    path: Path,
    states: np.ndarray,
    actions: np.ndarray,
    episode: int,
    first_index: int,
    task_index: list[int],
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    steps = len(actions)
    floats = pa.list_(pa.float64())
    table = pa.table(
        {
            "observation.state": pa.array(states.astype(np.float64).tolist(), type=floats),
            "action": pa.array(actions.astype(np.float64).tolist(), type=floats),
            "timestamp": pa.array(np.arange(steps, dtype=np.float32) / FPS, type=pa.float32()),
            "frame_index": pa.array(np.arange(steps), type=pa.int64()),
            "episode_index": pa.array(np.full(steps, episode), type=pa.int64()),
            "index": pa.array(np.arange(first_index, first_index + steps), type=pa.int64()),
            "task_index": pa.array(task_index, type=pa.int64()),
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, str(path))


def export_lerobot(
    entries: list[DemoEntry],
    out_dir: str | Path,
    stats: str = "data",
    *,
    visual_prompts_dir: str | Path | None = None,
    reword: bool = False,
    parquet_writer: Any | None = None,
    workers: int = 8,
) -> dict[str, Any]:
    """Write `entries` as a LeRobot v2.0 dataset (and optional VP-VLA visual prompts).

    `workers` threads compress the prompt files, which is most of the work. The output does not depend on it.
    """
    out = Path(out_dir)
    vp_out = Path(visual_prompts_dir) / out.name if visual_prompts_dir is not None else None
    for d in (out, vp_out):
        if d is not None and d.exists() and any(d.iterdir()):
            raise FileExistsError(f"Output directory {d} exists and is not empty")
    if not entries:
        raise ValueError("No demonstrations to export")

    write_pq = parquet_writer or _write_parquet
    families = (None, *FAMILIES) if reword else (None,)
    tasks_map: dict[str, int] = {}
    all_actions: list[np.ndarray] = []
    all_states: list[np.ndarray] = []
    episodes_meta: list[dict[str, Any]] = []
    sources_meta: list[dict[str, Any]] = []
    shown: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3))
    size: tuple[int, int] | None = None
    frames_total = 0

    pending: deque[Future[None]] = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for entry in entries:
            meta = entry.meta
            with np.load(entry.folder / "episode.npz") as z:
                actions, states = z["actions"], z["states"]
                obj_map = z["object_map"] if vp_out is not None and "object_map" in z.files else None
                obj_xyz = z["object_xyz"] if vp_out is not None and "object_xyz" in z.files else None
            steps = len(actions)
            ep_size = (int(meta["height"]), int(meta["width"]))
            if size is None:
                size = ep_size
            elif ep_size != size:
                raise ValueError(f"{entry.folder}: frame size {ep_size} != {size}")

            for family in families:
                ep_idx = len(episodes_meta)
                instructions = episode_instructions(meta, family)
                if len(instructions) != steps or len(states) != steps or int(meta["steps"]) != steps:
                    raise ValueError(f"{entry.folder}: mismatched step counts")

                task_indices = [tasks_map.setdefault(t, len(tasks_map)) for t in instructions]
                chunk = ep_idx // CHUNK
                write_pq(
                    out / f"data/chunk-{chunk:03d}/episode_{ep_idx:06d}.parquet",
                    states,
                    actions,
                    ep_idx,
                    frames_total,
                    task_indices,
                )
                vid_dst = out / f"videos/chunk-{chunk:03d}/{VIDEO_KEY}/episode_{ep_idx:06d}.mp4"
                vid_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(entry.folder / "frames.mp4", vid_dst)

                if vp_out is not None:
                    vp = episode_visual_prompts(entry.folder, meta, actions, obj_map, obj_xyz, instructions[0], ep_idx)
                    vp_path = vp_out / f"chunk-{chunk:03d}" / f"episode_{ep_idx:06d}.npz"
                    vp_path.parent.mkdir(parents=True, exist_ok=True)
                    pending.append(pool.submit(np.savez_compressed, vp_path, **vp))
                    if len(pending) > workers:  # each queued file holds two full-size mask stacks
                        pending.popleft().result()
                    shown[entry.task] += [steps, float(vp["target_scores"].sum()), float(vp["location_scores"].sum())]

                episodes_meta.append(
                    {"episode_index": ep_idx, "tasks": list(dict.fromkeys(instructions)), "length": steps}
                )
                sources_meta.append(
                    {
                        "episode_index": ep_idx,
                        "source": str(entry.folder),
                        "episode_key": entry.episode_key,
                        "first_step": meta.get("first_step", 0),
                        "success": entry.success,
                        "rewording": family,
                    }
                )
                all_actions.append(actions)
                all_states.append(states)
                frames_total += steps
        for write in pending:
            write.result()

    assert size is not None
    cat_actions, cat_states = np.concatenate(all_actions), np.concatenate(all_states)
    stat = data_stats(cat_actions, cat_states) if stats == "data" else checkpoint_stats(stats)

    meta_dir = out / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    for fname, obj in (
        ("info.json", info_json(len(episodes_meta), frames_total, len(tasks_map), *size)),
        ("modality.json", modality_json()),
        ("stats_gr00t.json", stat),
    ):
        (meta_dir / fname).write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")
    for fname, rows in (
        ("episodes.jsonl", episodes_meta),
        ("sources.jsonl", sources_meta),
        ("tasks.jsonl", [{"task_index": i, "task": t} for t, i in tasks_map.items()]),
    ):
        (meta_dir / fname).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    return {
        "recorded": len(entries),
        "episodes": len(episodes_meta),
        "frames": frames_total,
        "tasks": len(tasks_map),
        "clip": clip_report(cat_actions, stat),
        "visual_prompts": [
            f"{task}: crosshair {100 * a / n:.1f}%, box {100 * b / n:.1f}% ({int(n)} steps)"
            for task, (n, a, b) in sorted(shown.items())
        ],
    }


def export_lerobot_from_roots(
    roots: list[str | Path],
    out_dir: str | Path,
    *,
    stats: str = "data",
    visual_prompts_dir: str | Path | None = None,
    reword: bool = False,
    include_failures: bool = False,
    per_task_limit: int | None = None,
) -> dict[str, Any]:
    entries, _ = filter_demos(
        discover_demos(roots),
        success_only=not include_failures,
        per_task_limit=per_task_limit,
    )
    return export_lerobot(entries, out_dir, stats=stats, visual_prompts_dir=visual_prompts_dir, reword=reword)
