"""The object and place named by an instruction, and where SAM finds them. `vpvla.policy_io` draws the marks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from vpvla.policy_io import draw_marks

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
TARGET_PREPOSITIONS = (" on ", " onto ", " in ", " into ", " next to ", " to ", " near ", " beside ")
PLACE_PREPOSITIONS = (" onto ", " on ", " into ", " in ")
SUBTASK_SPLIT = r",\s*and\s*|,\s*|\s+and\s+"


def split_subtasks(instruction: str) -> list[str]:
    """Split a compound instruction on commas and 'and'.

    The rule fallbacks and multi-goal training labels use this split. Single-goal training labels use
    `export_lerobot.CLAUSE_SPLIT`, which also needs a verb after the separator.
    """
    return [part.strip() for part in re.split(SUBTASK_SPLIT, instruction) if part.strip()] or [instruction]


def extract_target_from_task(task_description: str) -> str:
    """Extract the grasp object phrase from a simple instruction (e.g. 'put carrot on plate' -> 'carrot').

    This parser is a fixed baseline in recorded runs. A verb missing from ACTION_VERBS, such as 'set' or
    'drop', stays in the phrase. The first entry of TARGET_PREPOSITIONS found anywhere ends it.
    """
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
    """Extract the place location phrase from a simple instruction (e.g. 'put carrot on the plate' -> 'plate').

    Only on, onto, in and into name a place. 'on top of X' keeps 'top of X' as the target.
    """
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


@dataclass(frozen=True)
class VisualPromptOverlay:
    """Cached SAM detections (grasp + optional place) ready to composite onto live RGB frames."""

    grasp_masks: np.ndarray
    grasp_boxes: np.ndarray
    place_masks: np.ndarray | None = None
    place_boxes: np.ndarray | None = None


def detect_visual_prompt(
    sam_client: Any,
    image: np.ndarray,
    grasp_object: str,
    place_target: str | None = None,
    *,
    threshold: float = 0.5,
    mask_threshold: float = 0.5,
) -> VisualPromptOverlay:
    """Query SAM for grasp object (+ optional place target) and return reusable overlay geometry."""
    if place_target:
        grasp_res, place_res = sam_client.segment_many(
            image, [grasp_object, place_target], threshold=threshold, mask_threshold=mask_threshold
        )
    else:
        grasp_res = sam_client.segment(image, grasp_object, threshold=threshold, mask_threshold=mask_threshold)
        place_res = None

    g_masks = grasp_res.get("masks", np.zeros((0, *image.shape[:2]), dtype=np.uint8))
    g_boxes = grasp_res.get("boxes", np.zeros((0, 4), dtype=np.float32))
    g_scores = grasp_res.get("scores", np.array([]))
    g_masks, g_boxes = filter_top_score(g_masks, g_boxes, g_scores)

    p_masks: np.ndarray | None = None
    p_boxes: np.ndarray | None = None
    if place_res is not None:
        p_masks = place_res.get("masks", np.zeros((0, *image.shape[:2]), dtype=np.uint8))
        p_boxes = place_res.get("boxes", np.zeros((0, 4), dtype=np.float32))
        p_scores = place_res.get("scores", np.array([]))
        p_masks, p_boxes = filter_top_score(p_masks, p_boxes, p_scores)

    return VisualPromptOverlay(grasp_masks=g_masks, grasp_boxes=g_boxes, place_masks=p_masks, place_boxes=p_boxes)


def apply_visual_prompt_overlay(image: np.ndarray, overlay: VisualPromptOverlay) -> np.ndarray:
    """Composite cached SAM overlay geometry onto a live RGB frame."""
    placed = overlay.place_masks is not None and overlay.place_boxes is not None and len(overlay.place_masks) > 0
    return draw_marks(
        image,
        overlay.grasp_masks[0] if len(overlay.grasp_masks) else None,
        overlay.place_boxes[0] if placed else None,
    )
