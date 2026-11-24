"""Visual prompt rendering (crosshair & bounding box) and rule-based instruction parsing.

Split out of the monolithic 713-line legacy `sam3_client.py` so rendering and text parsing
are pure functions decoupled from RPC networking. Drawing pixels match VP-VLA training exactly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

ACTION_VERBS = (
    "stack",
    "put",
    "place",
    "pick up",
    "pick",
    "move",
    "lift",
    "grab",
    "take",
    "get",
    "push",
    "pull",
)
TARGET_PREPOSITIONS = (" on ", " onto ", " in ", " into ", " to ", " near ", " beside ", " next to ")
PLACE_PREPOSITIONS = (" onto ", " on ", " into ", " in ")


def extract_target_from_task(task_description: str) -> str:
    """Extract the grasp object phrase from a simple instruction (e.g. 'put carrot on plate' -> 'carrot')."""
    text = task_description.lower().strip()
    for verb in ACTION_VERBS:
        if text.startswith(verb + " "):
            text = text[len(verb) + 1 :]
            break
    if text.startswith("the "):
        text = text[4:]
    for prep in TARGET_PREPOSITIONS:
        if prep in text:
            text = text.split(prep)[0]
            break
    text = text.strip()
    return text if text else task_description


def extract_place_target(task_description: str) -> str | None:
    """Extract the place location phrase from a simple instruction (e.g. 'put carrot on the plate' -> 'plate')."""
    text = task_description.lower().strip()
    for prep in PLACE_PREPOSITIONS:
        if prep in text:
            place = text.split(prep, 1)[1].strip()
            return re.sub(r"^the ", "", place) or None
    return None


def filter_top_score(masks: np.ndarray, boxes: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Keep only the highest-scoring mask and box."""
    if len(masks) == 0 or len(scores) == 0:
        return masks, boxes
    top_idx = int(np.argmax(scores))
    return masks[top_idx : top_idx + 1], boxes[top_idx : top_idx + 1]


def overlay_boxes(image: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Draw red 2px bounding boxes (RGB) onto a copy of `image` (matches VP-VLA training)."""
    if boxes is None or len(boxes) == 0:
        return image
    import cv2

    result = image.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(result, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return result


def overlay_crosshair(
    image: np.ndarray,
    masks: np.ndarray,
    line_length: int = 10,
    gap: int = 6,
) -> np.ndarray:
    """Draw red center dot + green crosshair arms on the first mask's centroid (matches VP-VLA training)."""
    if masks is None or len(masks) == 0:
        return image
    import cv2

    result = image.copy()
    coords = np.column_stack(np.where(masks[0].astype(bool)))
    if coords.size == 0:
        return result
    center_y, center_x = coords.mean(axis=0)
    x_c, y_c = int(center_x), int(center_y)
    cv2.circle(result, (x_c, y_c), 2, (255, 0, 0), -1)
    green = (0, 255, 0)
    cv2.line(result, (x_c - gap - line_length, y_c), (x_c - gap, y_c), green, 2)
    cv2.line(result, (x_c + gap, y_c), (x_c + gap + line_length, y_c), green, 2)
    cv2.line(result, (x_c, y_c - gap - line_length), (x_c, y_c - gap), green, 2)
    cv2.line(result, (x_c, y_c + gap), (x_c, y_c + gap + line_length), green, 2)
    return result


def _apply_overlay(image: np.ndarray, masks: np.ndarray, boxes: np.ndarray, mode: str) -> np.ndarray:
    if mode == "crosshair":
        return overlay_crosshair(image, masks)
    if mode == "box":
        return overlay_boxes(image, boxes)
    raise ValueError(f"Unsupported visual prompt mode {mode!r}; supported: 'crosshair', 'box'")


@dataclass(frozen=True)
class VisualPromptOverlay:
    """Cached SAM detections (grasp + optional place) ready to composite onto live RGB frames."""

    grasp_masks: np.ndarray
    grasp_boxes: np.ndarray
    place_masks: np.ndarray | None = None
    place_boxes: np.ndarray | None = None
    grasp_mode: str = "crosshair"
    place_mode: str = "box"


def detect_visual_prompt(
    sam_client: Any,
    image: np.ndarray,
    grasp_object: str,
    place_target: str | None = None,
    *,
    grasp_mode: str = "crosshair",
    place_mode: str = "box",
    threshold: float = 0.5,
    mask_threshold: float = 0.5,
    batch_prompts: bool = True,
    top_score_only: bool = True,
) -> VisualPromptOverlay:
    """Query SAM for grasp object (+ optional place target) and return reusable overlay geometry."""
    if batch_prompts and place_target:
        grasp_res, place_res = sam_client.segment_many(
            image, [grasp_object, place_target], threshold=threshold, mask_threshold=mask_threshold
        )
    else:
        grasp_res = sam_client.segment(image, grasp_object, threshold=threshold, mask_threshold=mask_threshold)
        place_res = (
            sam_client.segment(image, place_target, threshold=threshold, mask_threshold=mask_threshold)
            if place_target
            else None
        )

    g_masks = grasp_res.get("masks", np.zeros((0, *image.shape[:2]), dtype=np.uint8))
    g_boxes = grasp_res.get("boxes", np.zeros((0, 4), dtype=np.float32))
    g_scores = grasp_res.get("scores", np.array([]))
    if top_score_only and len(g_masks) > 0 and len(g_scores) > 0:
        g_masks, g_boxes = filter_top_score(g_masks, g_boxes, g_scores)

    p_masks: np.ndarray | None = None
    p_boxes: np.ndarray | None = None
    if place_res is not None:
        p_masks = place_res.get("masks", np.zeros((0, *image.shape[:2]), dtype=np.uint8))
        p_boxes = place_res.get("boxes", np.zeros((0, 4), dtype=np.float32))
        p_scores = place_res.get("scores", np.array([]))
        if top_score_only and len(p_masks) > 0 and len(p_scores) > 0:
            p_masks, p_boxes = filter_top_score(p_masks, p_boxes, p_scores)

    return VisualPromptOverlay(
        grasp_masks=g_masks,
        grasp_boxes=g_boxes,
        place_masks=p_masks,
        place_boxes=p_boxes,
        grasp_mode=grasp_mode,
        place_mode=place_mode,
    )


def apply_visual_prompt_overlay(image: np.ndarray, overlay: VisualPromptOverlay) -> np.ndarray:
    """Composite cached SAM overlay geometry onto a live RGB frame in < 0.1 ms on CPU."""
    result = image.copy()
    if len(overlay.grasp_masks) > 0:
        result = _apply_overlay(result, overlay.grasp_masks, overlay.grasp_boxes, overlay.grasp_mode)
    if overlay.place_masks is not None and overlay.place_boxes is not None and len(overlay.place_masks) > 0:
        result = _apply_overlay(result, overlay.place_masks, overlay.place_boxes, overlay.place_mode)
    return result


def render_visual_prompt(
    sam_client: Any,
    image: np.ndarray,
    grasp_object: str,
    place_target: str | None = None,
    *,
    grasp_mode: str = "crosshair",
    place_mode: str = "box",
    threshold: float = 0.5,
    mask_threshold: float = 0.5,
    batch_prompts: bool = True,
    top_score_only: bool = True,
) -> np.ndarray:
    """Segment grasp object (+ optional place target) via SAM and overlay VP-VLA visual prompts."""
    overlay = detect_visual_prompt(
        sam_client,
        image,
        grasp_object,
        place_target,
        grasp_mode=grasp_mode,
        place_mode=place_mode,
        threshold=threshold,
        mask_threshold=mask_threshold,
        batch_prompts=batch_prompts,
        top_score_only=top_score_only,
    )
    return apply_visual_prompt_overlay(image, overlay)
