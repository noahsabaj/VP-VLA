"""Strategies that turn an episode's instruction and first picture into pick-and-place moves (rule, VLM plan)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from vpvla.services.visual_prompts import extract_place_target, extract_target_from_task
from vpvla.services.vlm import clean_mark

from .base import Episode, Move, Point, Ref

MAX_VLM_STEPS = 4
POINT_SCALE = 1000.0


@dataclass(frozen=True)
class TaskPlan:
    """The moves of an episode, or no moves and the reason."""

    source: str
    moves: tuple[Move, ...]
    failure: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)  # what the VLM answered

    def outcome(self) -> dict[str, Any]:
        return {"task_source": self.source, "vlm_plan_feasible": bool(self.moves)}

    def record(self) -> dict[str, Any]:
        return {**self.outcome(), **self.metadata}


class TaskPlanner(Protocol):
    source: str

    def plan(self, episode: Episode) -> TaskPlan: ...


# ---- VLM plan prompt & parser (preserved verbatim) --------------------------


def vlm_plan_prompt(instruction: str) -> str:
    return (
        "The robot arm can only do pick-and-place moves. One move: pick up one movable object, "
        "put it on or in one destination target, and let go.\n\n"
        f'Instruction: "{instruction}"\n\n'
        "Read the grammar carefully before choosing object vs. target: the destination is often "
        'mentioned BEFORE the object being moved (e.g., "the plate should get the carrot" means '
        'pick up "carrot" and put it on "plate"; "A should end up under B" means pick up "B" '
        'and put it on "A"). Always set "object" to the item that gets lifted and moved, and '
        '"target" to the surface, container, or base item where it should land.\n\n'
        "Look at the picture. Can the instruction be done with pick-and-place moves only, "
        f"one after another? If yes, list the moves in order, at most {MAX_VLM_STEPS}. "
        "For each move give the object to pick up and the target to put it on or in: a short name "
        '(one or two words, such as "carrot" or "yellow basket") and a point on it in the picture, '
        "[x, y] in 0-1000 coordinates. When two objects look alike, the point tells them apart.\n\n"
        'If the instruction cannot be done with pick-and-place moves only, answer {"feasible": false, "steps": []}.\n\n'
        "OUTPUT JSON ONLY:\n"
        '{"feasible": true, "summary": "<moved object> -> <destination target>", '
        '"steps": [{"object": "<moved object>", "object_point": [x, y], '
        '"target": "<destination target>", "target_point": [x, y]}]}'
    )


def _parse_point(value: Any, width: int, height: int) -> Point | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (0.0 <= x <= POINT_SCALE and 0.0 <= y <= POINT_SCALE):
        return None
    return Point(x * (width - 1) / POINT_SCALE, y * (height - 1) / POINT_SCALE, step=0)


def parse_vlm_plan(text: str, width: int, height: int) -> tuple[tuple[Move, ...], str | None]:
    """The moves in the VLM's answer about the first frame, or no moves and what is wrong with the answer.

    The error is None when the VLM itself says that the task is not pick-and-place.
    """
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return (), "no JSON in the answer"
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        return (), f"bad JSON: {exc}"
    if not isinstance(data, dict):
        return (), "the JSON is not an object"
    if data.get("feasible") is not True:
        return (), None if data.get("feasible") is False else "no feasible: true or false"
    raw = data.get("steps")
    if not isinstance(raw, list) or not raw:
        return (), "feasible but no steps"
    if len(raw) > MAX_VLM_STEPS:
        return (), f"{len(raw)} steps, more than {MAX_VLM_STEPS}"
    moves = []
    for item in raw:
        if not isinstance(item, dict):
            return (), "a step is not an object"
        names = [re.sub(r"^(the|a|an) ", "", (clean_mark(item.get(k)) or "").lower()) for k in ("object", "target")]
        if not all(names):
            return (), "a step has no object or no target"
        points = [_parse_point(item.get(k), width, height) for k in ("object_point", "target_point")]
        moves.append(Move(len(moves), Ref(names[0], points[0]), Ref(names[1], points[1])))
    return tuple(moves), None


# ---- Concrete TaskPlanner strategies ----------------------------------------


class RuleTaskPlanner:
    """Fixed regex rule: one pick-and-place extracted from 'put X on Y'."""

    source = "rule"

    def plan(self, episode: Episode) -> TaskPlan:
        target = extract_place_target(episode.instruction)
        move = Move(0, Ref(extract_target_from_task(episode.instruction)), Ref(target) if target else None)
        return TaskPlan(self.source, (move,))


class VlmTaskPlanner:
    """Asks Qwen3-VL for the moves on the first frame."""

    source = "vlm"

    def __init__(self, vlm: Any) -> None:
        self.vlm = vlm

    def plan(self, episode: Episode) -> TaskPlan:
        image = episode.first.rgb
        text = self.vlm.generate([image], vlm_plan_prompt(episode.instruction))["text"]
        moves, error = parse_vlm_plan(text, image.shape[1], image.shape[0])
        steps = [
            {
                "object": m.object.phrase,
                "target": m.target.phrase,
                "object_point": m.object.point and m.object.point[:2],
                "target_point": m.target.point and m.target.point[:2],
            }
            for m in moves
        ]
        plan = {"feasible": bool(moves), "steps": steps, "error": error}
        failure = None if moves else "VLM plan: not pick-and-place" + (f" ({error})" if error else "")
        return TaskPlan(self.source, moves, failure, {"vlm_plan": plan, "vlm_plan_text": text})
