"""What the learned policies see, and what their actions mean. Training, export and serving all use this module.

Importing it needs only NumPy, because the training, policy-server, simulator and mimic-video environments all import
it. Drawing and resizing load OpenCV or Pillow when they are called.

Training and serving differ on purpose in five points. The published checkpoints were trained and evaluated with these
differences, so to remove one is an experiment and not a cleanup.

- Resize: training uses Pillow's bicubic filter, and serving OpenCV's area filter.
- Frames: training decodes them from h264 video. Serving gets them from the simulator.
- Marks: exported demonstrations use the simulator's own masks and the tight box around them. Serving uses SAM's.
- A box without area: training drops it, because its answer text needs an area. Serving draws it as a line.
- Finger opening for mimic-video: the export clips it to 0..1, and serving does not.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.scenes.noise import rotvec_to_mat

# A motion is relative to the current pose, so no motion is zero. The gripper is an absolute command, 1 open and 0
# closed. Rotations are roll, pitch and yaw about fixed axes (Rz Ry Rx).
MOTION = ("x", "y", "z", "roll", "pitch", "yaw")
ACTION = (*MOTION, "gripper")
STATE = (*MOTION, "pad", "gripper")
GRIPPER = ACTION.index("gripper")
FPS = 5  # recorded frames and executed actions per second
LOOKAHEAD = 7  # how far into a chunk serving averages, however long the trained chunk is

IMAGE_SIZE = (224, 224)  # width and height of both views, whatever the shape of the frame
PROMPT_PREFIX = (
    "You are given two images: the first is the original robot observation, "
    "and the second has visual prompts overlaid highlighting the target object "
    "and target location. "
)
FINGER_CLOSED, FINGER_OPEN = 0.015, 0.037  # joint limits in meters

# ---- Images and text --------------------------------------------------------


def mask_center(mask: np.ndarray | None) -> tuple[float, float] | None:
    """Mean column and row of a mask, or None without a mask pixel."""
    if mask is None or not mask.any():
        return None
    y, x = np.column_stack(np.nonzero(mask)).mean(axis=0)
    return float(x), float(y)


def draw_marks(image: np.ndarray, mask: np.ndarray | None, box: np.ndarray | None) -> np.ndarray:
    """Copy an RGB frame, with a crosshair on the object mask and a red box around the target location."""
    import cv2

    image, red, green = image.copy(), (255, 0, 0), (0, 255, 0)
    if (center := mask_center(mask)) is not None:
        x, y = map(int, center)
        cv2.circle(image, (x, y), 2, red, -1)
        for near, far in ((-16, -6), (6, 16)):
            cv2.line(image, (x + near, y), (x + far, y), green, 2)
            cv2.line(image, (x, y + near), (x, y + far), green, 2)
    if box is not None:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(image, (x1, y1), (x2, y2), red, 2)
    return image


def resize_for_training(image: np.ndarray) -> Any:
    from PIL import Image

    return Image.fromarray(image).resize(IMAGE_SIZE, Image.Resampling.BICUBIC)


def resize_for_serving(image: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)


def policy_input(frame: np.ndarray, marked: np.ndarray, text: str, resize: Callable[[np.ndarray], Any]) -> dict:
    """The two views and the prompt of one VP-VLA sample. Marks are drawn on the full frame, before the resize."""
    return {"image": [resize(frame), resize(marked)], "lang": PROMPT_PREFIX + text}


def finger_opening(position: Any) -> Any:
    """The gripper state of mimic-video: 0 closed and 1 open. Fingers past a joint limit give values outside 0..1."""
    return (position - FINGER_CLOSED) / (FINGER_OPEN - FINGER_CLOSED)


# ---- Actions ----------------------------------------------------------------


def euler_to_matrix(rpy: np.ndarray) -> np.ndarray:
    r, p, y = (float(a) for a in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def matrix_to_euler(m: np.ndarray) -> np.ndarray:
    """Inverse of `euler_to_matrix` with pitch in [-pi/2, pi/2]."""
    return np.array(
        [np.arctan2(m[2, 1], m[2, 2]), np.arctan2(-m[2, 0], np.hypot(m[0, 0], m[1, 0])), np.arctan2(m[1, 0], m[0, 0])]
    )


def euler_to_rotvec(rpy: np.ndarray) -> np.ndarray:
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a / 2.0), math.sin(a / 2.0)) for a in map(float, rpy))
    qw = cr * cp * cy + sr * sp * sy
    vec = np.array([sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.zeros(3)
    angle = 2.0 * math.atan2(norm, qw)
    return (vec / norm) * (angle - 2.0 * math.pi if angle > math.pi else angle)


def encode_action(world_vector: np.ndarray, rotvec: np.ndarray, gripper: float) -> np.ndarray:
    """The recorded label of a simulator action, whose gripper is +1 open and -1 closed."""
    return np.concatenate([world_vector, matrix_to_euler(rotvec_to_mat(rotvec)), [float(gripper > 0.0)]])


def decode_action(row: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Undo `encode_action`, also for a gripper value between 0 and 1 from averaged predictions."""
    return row[:3].astype(np.float64), euler_to_rotvec(row[3:GRIPPER]), 1.0 if row[GRIPPER] > 0.5 else -1.0


def action_chunk(actions: np.ndarray, step: int, length: int) -> np.ndarray:
    """`length` actions of an episode from `step` on. Past its end the arm rests and the gripper keeps its command."""
    rows = np.arange(step, step + length)
    chunk = actions[np.minimum(rows, len(actions) - 1)]
    chunk[rows >= len(actions), :GRIPPER] = 0.0
    return chunk


# ---- What is saved with a checkpoint ----------------------------------------

ROBOT = "oxe_bridge"  # these columns in a statistics file, which may also hold other robots
STATISTICS_FILE, CONFIG_FILE = "dataset_statistics.json", "config.yaml"
CONFIG = {
    "framework.action_model.action_dim": len(ACTION),
    "framework.action_model.past_action_window_size": 0,  # a chunk starts with the action of the current step
    "datasets.vla_data.image_size": list(IMAGE_SIZE),
    "datasets.vla_data.feed_both_images": True,
    "datasets.vla_data.target_object_prompt_type": "crosshair",
    "datasets.vla_data.target_location_prompt_type": "box",
}


def run_file(checkpoint: str | Path, name: str) -> Path:
    """A file of the training run that wrote `<run>/checkpoints/<checkpoint>`."""
    return Path(checkpoint).parent.parent / name


def check_config(config: Mapping[str, Any]) -> None:
    """Refuse to train or serve a policy whose config.yaml describes other inputs or outputs than this module."""
    for path, ours in CONFIG.items():
        *sections, key = path.split(".")
        section: Any = config
        for name in sections:
            section = section.get(name) or {}
        if (theirs := section.get(key)) != ours:
            raise ValueError(f"{CONFIG_FILE} must set {path} to {ours}, not {theirs}")


def column_statistics(rows: np.ndarray) -> dict[str, list[float]]:
    columns = {
        "mean": rows.mean(0),
        "std": rows.std(0),
        "min": rows.min(0),
        "max": rows.max(0),
        "q01": np.quantile(rows, 0.01, axis=0),  # in one call, NumPy 2 would return other digits for float32
        "q99": np.quantile(rows, 0.99, axis=0),
    }
    return {name: values.tolist() for name, values in columns.items()}


@dataclass(frozen=True)
class ActionRange:
    """The 1st and 99th percentiles of the motions, which a policy sees as -1 and 1. The gripper stays 0 or 1."""

    low: np.ndarray
    high: np.ndarray

    @classmethod
    def of(cls, statistics: Mapping[str, Any]) -> ActionRange:
        return cls(np.array(statistics["q01"], dtype=np.float64), np.array(statistics["q99"], dtype=np.float64))

    @classmethod
    def load(cls, path: Path) -> ActionRange:
        """The range that a checkpoint was trained with, from its statistics file."""
        action = json.loads(path.read_text(encoding="utf-8"))[ROBOT]["action"]
        if action.get("mask") != cls.mask():
            raise ValueError(f"{path} was written for normalized columns {action.get('mask')}, not {cls.mask()}")
        return cls.of(action)

    @staticmethod
    def mask() -> list[bool]:
        """Which columns are normalized, as a statistics file states it."""
        return [name in MOTION for name in ACTION]

    def normalize(self, actions: np.ndarray) -> np.ndarray:
        """Training targets. A motion that never varies keeps its value."""
        low, high = self.low, self.high
        varies = low != high
        out = np.array(actions, dtype=np.float64)
        out[:, varies] = 2 * (out[:, varies] - low[varies]) / (high[varies] - low[varies]) - 1
        out = np.clip(out, -1, 1)
        out[:, GRIPPER] = actions[:, GRIPPER] > 0.5
        return out

    def unnormalize(self, predictions: np.ndarray) -> np.ndarray:
        """Physical actions from the output of a policy."""
        clipped = np.clip(np.asarray(predictions, dtype=np.float64), -1.0, 1.0)
        out = 0.5 * (clipped + 1.0) * (self.high - self.low) + self.low
        out[:, GRIPPER] = np.where(clipped[:, GRIPPER] < 0.5, 0.0, 1.0)
        return out


# ---- Exported LeRobot datasets ----------------------------------------------

VIDEO_KEY = "observation.images.image_0"
DATASET_STATISTICS = "stats_gr00t.json"  # in meta/


def modality() -> dict[str, Any]:
    """meta/modality.json, which describes the columns."""
    return {
        "state": {name: {"start": i, "end": i + 1} for i, name in enumerate(STATE)},
        "action": {name: {"start": i, "end": i + 1, "absolute": name not in MOTION} for i, name in enumerate(ACTION)},
        "video": {"image_0": {"original_key": VIDEO_KEY}},
        "annotation": {"human.action.task_description": {"original_key": "task_index"}},
    }


def check_modality(path: Path) -> None:
    """Refuse a dataset with other columns, or with other padding than `action_chunk` makes."""
    found = json.loads(path.read_text(encoding="utf-8"))
    for group, columns in modality().items():
        for name, ours in columns.items():
            theirs = found.get(group, {}).get(name, {})
            wrong = [key for key, value in ours.items() if theirs.get(key) != value]
            if not wrong:
                continue
            advice = "Export the dataset again"
            if wrong == ["absolute"]:
                advice = (
                    "Without these flags, or with all of them true, a dataset asks for the padding of older exports, "
                    "which repeats the last motion past the end of an episode. To pad without motion, export the "
                    "demonstrations again, or set absolute to false for the motions and true for the gripper. "
                    "To keep the old padding, fine-tune with commit 97007ad"
                )
            raise ValueError(f"{path} describes {group}.{name} as {theirs}, not {ours}. {advice}")
