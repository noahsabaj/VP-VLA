"""Export recorded demonstrations into mimic-video `.safetensors` episodes with cached T5 embeddings.

Folded from the `mimic-video-train` branch and unified on top of `vpvla.training.demos`
(`discover_demos`, `filter_demos`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.policy_io import FPS, GRIPPER, STATE, euler_to_matrix, finger_opening
from vpvla.services.mimic_video import use_checkpoints
from vpvla.store import artifact, listing, published

from .demos import DemoEntry, discover_demos, filter_demos

S_TO_NS = 1_000_000_000
HEIGHT, WIDTH = 480, 640
STATE_GRIPPER = STATE.index("gripper")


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
        return finger_opening(fingers).clip(0.0, 1.0), "measured"
    return np.asarray(arrays["states"], dtype=np.float64)[:, STATE_GRIPPER].clip(0.0, 1.0), "command"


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
    command = np.asarray(arrays["states"], dtype=np.float64)[:, STATE_GRIPPER]
    if not np.array_equal(command[1:] > 0.5, np.asarray(arrays["actions"])[:-1, GRIPPER] > 0.5):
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


def t5_embeddings(store: Path, checkpoints: Path, device: str) -> Callable[[str], np.ndarray]:
    """Embeddings from the store. The encoder loads for the first text that the store does not have."""
    use_checkpoints(checkpoints)
    from imaginaire.constants import T5_MODEL_DIR

    model = Path(T5_MODEL_DIR)
    if not (files := [f for f in model.rglob("*") if f.is_file()]):
        raise FileNotFoundError(f"No T5 encoder in {model}")
    inputs = {"encoder": listing(model, files), "device": device}

    @cache
    def encoder() -> Any:
        from imaginaire.auxiliary.text_encoder import CosmosT5TextEncoder, CosmosT5TextEncoderConfig

        return CosmosT5TextEncoder(config=CosmosT5TextEncoderConfig(ckpt_path=T5_MODEL_DIR), device=device)

    def embed(text: str) -> np.ndarray:
        def build(out: Path) -> None:
            embedding = encoder().encode_prompts(text, max_length=512, return_mask=False)
            np.save(out / "t5.npy", embedding.float().cpu().numpy())

        return np.load(artifact(store, "t5", {**inputs, "text": text}, build) / "t5.npy")

    return embed


def export_mimic(
    entries: list[DemoEntry],
    out_dir: str | Path,
    embed: Callable[[str], np.ndarray],
    *,
    frames_reader: Callable[[str | Path], np.ndarray] = read_video_frames,
    saver: Callable[[dict[str, np.ndarray], str], None] | None = None,
) -> dict[str, Any]:
    """Convert whole, successful demonstrations into mimic-video `.safetensors` files."""
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Output directory {out} exists and is not empty")

    if saver is None:
        import safetensors.numpy

        saver = safetensors.numpy.save_file

    usable, left_out = filter_demos(entries, whole_only=True, min_steps=3)
    chosen: list[tuple[DemoEntry, str]] = []
    for entry in usable:
        insts = set(entry.meta["instructions"])
        if len(insts) != 1:
            raise ValueError(f"{entry.episode_key}: expected 1 instruction per episode, got {len(insts)}")
        chosen.append((entry, insts.pop()))
    names = [entry.episode_key.replace("/", "__") + ".safetensors" for entry, _ in chosen]
    if repeated := sorted(name for name, count in Counter(names).items() if count > 1):
        raise ValueError(f"Several demonstrations share an episode_key: {', '.join(repeated)}")

    embeddings = {text: embed(text) for text in sorted({text for _, text in chosen})}
    gripper_sources: dict[str, int] = {}
    inst_counts: dict[str, int] = {}

    with published(out) as folder:
        for (entry, text), name in zip(chosen, names, strict=True):
            with np.load(entry.folder / "episode.npz") as f:
                arrays = {k: f[k] for k in f.files if k in ("actions", "states", "fingers")}
            frames = frames_reader(entry.folder / "frames.mp4")
            data, source = episode_tensors(frames, arrays, text, embeddings[text])
            saver(data, str(folder / name))
            gripper_sources[source] = gripper_sources.get(source, 0) + 1
            inst_counts[text] = inst_counts.get(text, 0) + 1

    return {
        "written": len(names),
        "files": names,
        "left_out": left_out,
        "gripper_state": gripper_sources,
        "instructions": inst_counts,
    }


def export_mimic_from_roots(
    roots: list[str | Path],
    out_dir: str | Path,
    store: Path,
    checkpoints: Path,
    *,
    t5_device: str = "cpu",
) -> dict[str, Any]:
    embed = t5_embeddings(store, checkpoints, t5_device)
    return export_mimic(discover_demos(roots), out_dir, embed)
