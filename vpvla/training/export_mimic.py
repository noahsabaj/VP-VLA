"""Export recorded demonstrations into mimic-video `.safetensors` episodes with cached T5 embeddings.

Folded from the `mimic-video-train` branch and unified on top of `vpvla.training.demos`
(`discover_demos`, `filter_demos`).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shlex
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.controllers.geometry import euler_to_matrix
from vpvla.files import atomic_write
from vpvla.services.mimic_video import GRIPPER_CLOSED, GRIPPER_OPEN
from vpvla.services.visual_prompts import overlay_boxes, overlay_crosshair

from .demos import FPS, DemoEntry, discover_demos, filter_demos
from .export_lerobot import episode_visual_prompts

S_TO_NS = 1_000_000_000
HEIGHT, WIDTH = 480, 640


def pose_matrices(states: np.ndarray) -> np.ndarray:
    """Convert recorded 8D states (xyz + rpy + ...) into (steps, 4, 4) SE(3) pose matrices."""
    out = np.tile(np.eye(4, dtype=np.float64), (len(states), 1, 1))
    for i, s in enumerate(np.asarray(states, dtype=np.float64)):
        out[i, :3, :3] = euler_to_matrix(s[3:6])
        out[i, :3, 3] = s[:3]
    return out


def gripper_state_series(arrays: dict[str, np.ndarray]) -> tuple[np.ndarray, str]:
    """Return (0..1 gripper opening per step, 'measured' | 'command')."""
    if "fingers" in arrays:
        fingers = np.asarray(arrays["fingers"], dtype=np.float64).mean(axis=1)
        return ((fingers - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)).clip(0.0, 1.0), "measured"
    return np.asarray(arrays["states"], dtype=np.float64)[:, 7].clip(0.0, 1.0), "command"


def episode_tensors(
    frames: np.ndarray,
    arrays: dict[str, np.ndarray],
    instruction: str,
    embedding: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], str]:
    """Build mimic-video's Bridge-format tensor dictionary for one episode."""
    steps = len(arrays["actions"])
    rgb = np.asarray(frames)
    if rgb.shape != (steps, HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"Expected frames ({steps}, {HEIGHT}, {WIDTH}, 3) uint8, got {rgb.shape} {rgb.dtype}")
    if len(arrays["states"]) != steps:
        raise ValueError(f"{len(arrays['states'])} states for {steps} actions")
    command = np.asarray(arrays["states"], dtype=np.float64)[:, 7]
    if not np.array_equal(command[1:] > 0.5, np.asarray(arrays["actions"])[:-1, 6] > 0.5):
        raise ValueError("state gripper commands do not match previous step's action gripper command")
    if not instruction.strip():
        raise ValueError("Empty episode instruction")

    times = np.arange(steps, dtype=np.float64) * (S_TO_NS / FPS)
    opening, source = gripper_state_series(arrays)
    data: dict[str, np.ndarray] = {
        "workspace_rgb": rgb,
        "eef_pose_lowdim": pose_matrices(arrays["states"]),
        "gripper_state_lowdim": opening,
        "gripper_action_lowdim": (command > 0.5).astype(np.float64),
    }
    data.update({f"{k}_timestamps": times.copy() for k in list(data)})
    data["language_instruction"] = np.frombuffer(instruction.encode("utf-8"), dtype=np.uint8)[None].copy()
    data["language_instruction_timestamps"] = np.array([0], dtype=np.uint64)
    if embedding is not None:
        emb = np.asarray(embedding, dtype=np.float32)
        if emb.shape != (1, 512, 1024):
            raise ValueError(f"Expected T5 embedding (1, 512, 1024), got {emb.shape}")
        data["language_embedding"] = emb
        data["language_embedding_timestamps"] = np.array([0], dtype=np.uint64)
    return data, source


def read_video_frames(path: str | Path) -> np.ndarray:
    import cv2

    video = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    video.release()
    return np.array(frames, dtype=np.uint8)


def _embedding_key(instruction: str) -> str:
    return "t5_" + hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:24]


def _cache_file(path: str | Path) -> Path:
    """Add the suffix that `np.savez` gives a bare name, so that earlier caches are still found."""
    p = Path(path)
    return p if p.name.endswith(".npz") else p.with_name(p.name + ".npz")


def load_embeddings(path: str | Path) -> dict[str, np.ndarray]:
    p = _cache_file(path)
    if not p.exists():
        return {}
    with np.load(p) as f:
        instructions = json.loads(str(f["instructions"]))
        return {text: f[_embedding_key(text)] for text in instructions}


def save_embeddings(path: str | Path, embeddings: dict[str, np.ndarray]) -> None:
    p = _cache_file(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arrays = {_embedding_key(text): np.asarray(e, dtype=np.float32) for text, e in embeddings.items()}
    data = io.BytesIO()
    np.savez(data, instructions=np.array(json.dumps(sorted(embeddings))), **arrays)
    atomic_write(p, data.getvalue())


def make_t5_encoder(device: str = "cpu", checkpoints: str | Path | None = None) -> Callable[[str], np.ndarray]:
    if checkpoints:
        os.environ.setdefault("COSMOS_PREDICT2_ARGS", f"--checkpoints {shlex.quote(str(checkpoints))}")
    from imaginaire.auxiliary.text_encoder import CosmosT5TextEncoder, CosmosT5TextEncoderConfig
    from imaginaire.constants import T5_MODEL_DIR

    encoder = CosmosT5TextEncoder(config=CosmosT5TextEncoderConfig(ckpt_path=T5_MODEL_DIR), device=device)
    return lambda text: encoder.encode_prompts(text, max_length=512, return_mask=False).float().cpu().numpy()


def apply_vp_to_frames(frames: np.ndarray, vp_data: dict[str, np.ndarray]) -> np.ndarray:
    """Burn VP-VLA ground-truth crosshair (grasp) + red box (target) onto `(T, H, W, 3)` frames."""
    t_masks = vp_data["target_masks"]
    l_masks = vp_data["location_masks"]
    l_boxes = vp_data["location_boxes"]
    out = np.empty_like(frames)
    for t in range(len(frames)):
        img = frames[t]
        if t_masks[t].any():
            img = overlay_crosshair(img, t_masks[t : t + 1])
        if l_masks[t].any():
            img = overlay_boxes(img, l_boxes[t : t + 1])
        out[t] = img
    return out


def export_mimic(
    entries: list[DemoEntry],
    out_dir: str | Path,
    embeddings_path: str | Path,
    *,
    limit: int | None = None,
    visual_prompts: bool = False,
    make_encoder: Callable[[], Callable[[str], np.ndarray]] | None = None,
    frames_reader: Callable[[str | Path], np.ndarray] = read_video_frames,
    saver: Callable[[dict[str, np.ndarray], str], None] | None = None,
) -> dict[str, Any]:
    """Convert whole, successful demonstrations into mimic-video `.safetensors` files."""
    out = Path(out_dir).resolve()
    emb_path = Path(embeddings_path).resolve()
    if os.path.commonpath([str(out), str(emb_path)]) == str(out):
        raise ValueError("embeddings_path must lie outside out_dir (training loads every file in out_dir)")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory {out} exists and is not empty")

    if saver is None:
        import safetensors.numpy

        saver = safetensors.numpy.save_file

    usable, left_out = filter_demos(entries, success_only=True, whole_only=True, min_steps=3, total_limit=limit)
    chosen: list[tuple[DemoEntry, str]] = []
    for entry in usable:
        insts = set(entry.meta["instructions"])
        if len(insts) != 1:
            raise ValueError(f"{entry.episode_key}: expected 1 instruction per episode, got {len(insts)}")
        chosen.append((entry, insts.pop()))
    names = [entry.episode_key.replace("/", "__") + ".safetensors" for entry, _ in chosen]
    if repeated := sorted(name for name, count in Counter(names).items() if count > 1):
        raise ValueError(f"Several demonstrations share an episode_key: {', '.join(repeated)}")

    embeddings = load_embeddings(emb_path)
    missing = sorted({text for _, text in chosen} - set(embeddings))
    if missing:
        encode = (make_encoder or make_t5_encoder)()
        for text in missing:
            embeddings[text] = encode(text)
        save_embeddings(emb_path, embeddings)

    out.mkdir(parents=True, exist_ok=True)
    gripper_sources: dict[str, int] = {}
    inst_counts: dict[str, int] = {}

    for ep_idx, ((entry, text), name) in enumerate(zip(chosen, names, strict=True)):
        with np.load(entry.folder / "episode.npz") as f:
            arrays = {k: f[k] for k in f.files if k in ("actions", "states", "fingers")}
            object_map = f["object_map"] if "object_map" in f.files else None
            object_xyz = f["object_xyz"] if "object_xyz" in f.files else None
        frames = frames_reader(entry.folder / "frames.mp4")
        if visual_prompts:
            vp_data = episode_visual_prompts(
                entry.folder, entry.meta, arrays["actions"], object_map, object_xyz, text, ep_idx
            )
            frames = apply_vp_to_frames(frames, vp_data)
        data, source = episode_tensors(frames, arrays, text, embeddings[text])
        saver(data, str(out / name))
        gripper_sources[source] = gripper_sources.get(source, 0) + 1
        inst_counts[text] = inst_counts.get(text, 0) + 1

    return {
        "written": len(names),
        "files": names,
        "left_out": left_out,
        "gripper_state": gripper_sources,
        "instructions": inst_counts,
        "visual_prompts": bool(visual_prompts),
    }


def export_mimic_from_roots(
    roots: list[str | Path],
    out_dir: str | Path,
    embeddings_path: str | Path,
    *,
    checkpoints: str | Path | None = None,
    t5_device: str = "cpu",
    limit: int | None = None,
    visual_prompts: bool = False,
) -> dict[str, Any]:
    return export_mimic(
        discover_demos(roots),
        out_dir,
        embeddings_path,
        limit=limit,
        visual_prompts=visual_prompts,
        make_encoder=lambda: make_t5_encoder(t5_device, checkpoints),
    )
