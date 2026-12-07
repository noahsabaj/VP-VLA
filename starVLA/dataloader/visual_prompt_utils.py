"""Visual prompt overlay drawing and Qwen3-VL [0, 1000] coordinate utilities for training."""

from __future__ import annotations

import cv2
import numpy as np

SUPPORTED_TARGET_OBJECT_TYPES = ["crosshair", "point"]
SUPPORTED_TARGET_LOCATION_TYPES = ["box"]


def validate_prompt_types(target_object_type: str, target_location_type: str) -> None:
    if target_object_type not in SUPPORTED_TARGET_OBJECT_TYPES:
        raise ValueError(
            f"Unsupported target_object_prompt_type: '{target_object_type}'. Only {SUPPORTED_TARGET_OBJECT_TYPES} are supported."
        )
    if target_location_type not in SUPPORTED_TARGET_LOCATION_TYPES:
        raise ValueError(
            f"Unsupported target_location_prompt_type: '{target_location_type}'. Only {SUPPORTED_TARGET_LOCATION_TYPES} are supported."
        )


def is_valid_mask(mask: np.ndarray | None) -> bool:
    return mask is not None and bool(np.any(mask > 0))


def get_crosshair_center(mask: np.ndarray) -> tuple[float, float] | None:
    if not is_valid_mask(mask):
        return None
    coords = np.column_stack(np.where(mask.astype(bool)))
    if coords.size == 0:
        return None
    center_y, center_x = coords.mean(axis=0)
    return (float(center_x), float(center_y))


def scale_coordinates_to_1000(coords: tuple[float, ...], image_size: tuple[int, int]) -> tuple[int, ...]:
    width, height = image_size
    if len(coords) == 2:
        return (int(coords[0] / width * 1000), int(coords[1] / height * 1000))
    if len(coords) == 4:
        return (
            int(coords[0] / width * 1000),
            int(coords[1] / height * 1000),
            int(coords[2] / width * 1000),
            int(coords[3] / height * 1000),
        )
    raise ValueError(f"Unexpected coordinates length: {len(coords)}")


def overlay_crosshair(
    image: np.ndarray,
    mask: np.ndarray,
    line_length: int = 10,
    gap: int = 6,
    center_color: tuple[int, int, int] = (255, 0, 0),
    crosshair_color: tuple[int, int, int] = (0, 255, 0),
) -> np.ndarray:
    center = get_crosshair_center(mask)
    if center is None:
        return image
    result = image.copy()
    x_c, y_c = int(center[0]), int(center[1])
    cv2.circle(result, (x_c, y_c), 2, center_color, -1)
    cv2.line(result, (x_c - gap - line_length, y_c), (x_c - gap, y_c), crosshair_color, 2)
    cv2.line(result, (x_c + gap, y_c), (x_c + gap + line_length, y_c), crosshair_color, 2)
    cv2.line(result, (x_c, y_c - gap - line_length), (x_c, y_c - gap), crosshair_color, 2)
    cv2.line(result, (x_c, y_c + gap), (x_c, y_c + gap + line_length), crosshair_color, 2)
    return result


def overlay_point(
    image: np.ndarray, mask: np.ndarray, radius: int = 4, color: tuple[int, int, int] = (255, 0, 0)
) -> np.ndarray:
    center = get_crosshair_center(mask)
    if center is None:
        return image
    result = image.copy()
    cv2.circle(result, (int(center[0]), int(center[1])), radius, color, -1)
    return result


def overlay_box(
    image: np.ndarray, box: np.ndarray, color: tuple[int, int, int] = (255, 0, 0), thickness: int = 2
) -> np.ndarray:
    if box is None or len(box) != 4 or box[2] <= box[0] or box[3] <= box[1]:
        return image
    result = image.copy()
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
    return result


def apply_visual_prompts(
    image: np.ndarray,
    target_object_mask: np.ndarray | None = None,
    target_location_box: np.ndarray | None = None,
    target_object_type: str = "crosshair",
    target_location_type: str = "box",
) -> np.ndarray:
    validate_prompt_types(target_object_type, target_location_type)
    result = image.copy()
    if is_valid_mask(target_object_mask):
        result = (
            overlay_crosshair(result, target_object_mask)
            if target_object_type == "crosshair"
            else overlay_point(result, target_object_mask)
        )
    if target_location_box is not None:
        result = overlay_box(result, target_location_box)
    return result


def extract_visual_prompt_targets(
    target_object_mask: np.ndarray | None,
    target_location_box: np.ndarray | None,
    image_size: tuple[int, int],
) -> tuple[tuple[int, int] | None, tuple[int, int, int, int] | None]:
    center = get_crosshair_center(target_object_mask) if is_valid_mask(target_object_mask) else None
    target_loc = scale_coordinates_to_1000(center, image_size) if center is not None else None
    target_bbox = None
    if target_location_box is not None and len(target_location_box) == 4:
        x1, y1, x2, y2 = map(float, target_location_box)
        if x2 > x1 and y2 > y1:
            target_bbox = scale_coordinates_to_1000((x1, y1, x2, y2), image_size)
    return target_loc, target_bbox
