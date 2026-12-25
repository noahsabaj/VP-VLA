"""The camera, the colors of the scene, and how the stand-in models find things in a picture again.

All positions are in the robot's base frame.
"""

import cv2
import numpy as np

WIDTH, HEIGHT, FOCAL = 320, 240, 280.0
TABLE_Z = 0.0035
HAND_COLOR_HEIGHT = 0.35  # the hand's blue channel shows its height above the table up to here
HAND_CENTER = 0.035  # middle of the drawn hand above its tool point

# Size in meters (long, short, height) and color of each simulator model.
MODELS = {
    "bridge_spoon_generated_modified": ((0.12, 0.035, 0.02), (90, 110, 230)),
    "table_cloth_generated_shorter": ((0.10, 0.10, 0.008), (60, 180, 200)),
    "bridge_carrot_generated_modified": ((0.115, 0.032, 0.03), (230, 170, 60)),
    "bridge_plate_objaverse_larger": ((0.11, 0.11, 0.012), (240, 240, 235)),
    "eggplant": ((0.078, 0.037, 0.035), (130, 60, 170)),
    "green_cube_3cm": ((0.03, 0.03, 0.03), (80, 150, 95)),
    "yellow_cube_3cm": ((0.03, 0.03, 0.03), (235, 225, 70)),
}
WORDS = {
    "spoon": "bridge_spoon_generated_modified",
    "towel": "table_cloth_generated_shorter",
    "carrot": "bridge_carrot_generated_modified",
    "plate": "bridge_plate_objaverse_larger",
    "eggplant": "eggplant",
    "green cube": "green_cube_3cm",
    "yellow cube": "yellow_cube_3cm",
}
TABLE_COLOR = (128, 128, 124)


def _unit(v):
    return v / np.sqrt((v * v).sum())


CAMERA_P = np.array([0.0, -0.17, 0.40])
_forward = _unit(np.array([0.29, 0.01, 0.02]) - CAMERA_P)
_right = _unit(np.cross(_forward, [0.0, 0.0, 1.0]))
CAMERA_R = np.stack([_right, np.cross(_forward, _right), _forward], axis=1)  # columns: right, down, forward


def hand_color(height, opening):
    level = np.clip((height - TABLE_Z) / HAND_COLOR_HEIGHT, 0.0, 1.0)
    return round(100 * float(np.clip(opening, 0.0, 1.0))), 0, 40 + round(200 * float(level))


def pixel_to_plane(x, y, size, z):
    """The point at height `z` seen at pixel (x, y) of a picture that was resized to `size` (width, height).

    Whole pictures of coordinates need a last axis of length 1.
    """
    u = (x + 0.5) * WIDTH / size[0] - 0.5
    v = (y + 0.5) * HEIGHT / size[1] - 0.5
    ray = CAMERA_R[:, 0] * ((u - WIDTH / 2) / FOCAL) + CAMERA_R[:, 1] * ((v - HEIGHT / 2) / FOCAL) + CAMERA_R[:, 2]
    return CAMERA_P + ray * ((z - CAMERA_P[2]) / ray[..., 2:3])


def model_named_in(text):
    """The model whose name comes first in a phrase, or None."""
    found = [(text.lower().find(word), model) for word, model in WORDS.items() if word in text.lower()]
    return min(found)[1] if found else None


def find_color(rgb, color, tolerance=40):
    """Masks of the separate things of one color, largest first. Parts split by the hand in front stay together."""
    near = (np.abs(rgb.astype(np.int32) - np.asarray(color, dtype=np.int32)).max(axis=2) <= tolerance).astype(np.uint8)
    _, labels = cv2.connectedComponents(cv2.dilate(near, np.ones((15, 15), np.uint8)))
    masks = [(labels == i) & (near > 0) for i in range(1, labels.max() + 1)]
    return sorted((m for m in masks if m.sum() >= 12), key=lambda m: -int(m.sum()))


def middle(weights):
    """Mean (x, y) position in a mask or a picture of weights."""
    y, x = np.indices(weights.shape)
    total = float(weights.sum())
    return float((x * weights).sum()) / total, float((y * weights).sum()) / total


def share(values, zero, one):
    """0 at `zero`, 1 at `one`, linear between them. A gray level more or less then moves no position by a pixel."""
    return np.clip((values - zero) / (one - zero), 0.0, 1.0)


def describe(rgb):
    """The hand's drawn finger opening in percent and its height, which tell one frame of an episode from another."""
    hand = find_hand(rgb)
    if hand is None:
        return "no hand"
    (_, _, height), opening = hand
    return f"fingers {100 * opening:.0f}%, height {100 * height:.1f} cm"


def find_hand(rgb):
    """Tool position and finger opening (0 to 1) read from the drawn hand, or None when it is out of view."""
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    weights = share(g, 40, 10) * share(b, 20, 40)
    if weights.sum() < 12:
        return None
    height = TABLE_Z + (float(np.median(b[weights == 1])) - 40) / 200 * HAND_COLOR_HEIGHT
    p = pixel_to_plane(*middle(weights), rgb.shape[1::-1], height + HAND_CENTER)
    return np.array([p[0], p[1], height]), float(np.median(r[weights == 1])) / 100
