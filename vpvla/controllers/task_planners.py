"""Pluggable high-level TaskPlanner strategies (rule, VLM plan, VP-VLA VLM marks).

Every strategy maps `(episode_key, instruction, image)` -> `TaskPlan(feasible, steps, ...)`, and supplies its
own failure text. `PickAndPlaceController` moves the same way for all of them: `source` only decides whether
it also records the per-step SAM log and the number of finished steps, which plain `rule` runs do not have.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from vpvla.services.visual_prompts import extract_place_target, extract_target_from_task, split_subtasks
from vpvla.services.vlm import clean_mark

MAX_VLM_STEPS = 4
POINT_SCALE = 1000.0


@dataclass
class MoveStep:
    """One pick-and-place move: object + target phrases and optional image pixel hints."""

    object_name: str
    target_name: str
    object_point: tuple[float, float] | None = None
    target_point: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "object": self.object_name,
            "target": self.target_name,
            "object_point": list(self.object_point) if self.object_point is not None else None,
            "target_point": list(self.target_point) if self.target_point is not None else None,
        }


@dataclass
class TaskPlan:
    """Output of a high-level TaskPlanner for one episode."""

    source: str
    feasible: bool
    steps: list[MoveStep] = field(default_factory=list)
    error: str | None = None
    failure: str | None = None  # recorded failure text when infeasible
    metadata: dict[str, Any] = field(default_factory=dict)


class TaskPlanner(Protocol):
    source: str

    def plan(self, episode_key: str, instruction: str, image: np.ndarray) -> TaskPlan: ...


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


def _parse_point(value: Any, width: int, height: int) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    try:
        x, y = float(value[0]), float(value[1])
    except (TypeError, ValueError):
        return None
    if not (0.0 <= x <= POINT_SCALE and 0.0 <= y <= POINT_SCALE):
        return None
    return (x * (width - 1) / POINT_SCALE, y * (height - 1) / POINT_SCALE)


def parse_vlm_plan(text: str, width: int, height: int) -> TaskPlan:
    def fail(error: str | None) -> TaskPlan:
        failure = "VLM plan: not pick-and-place" + (f" ({error})" if error else "")
        return TaskPlan(source="vlm", feasible=False, steps=[], error=error, failure=failure)

    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return fail("no JSON in the answer")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as exc:
        return fail(f"bad JSON: {exc}")
    if not isinstance(data, dict):
        return fail("the JSON is not an object")
    if data.get("feasible") is not True:
        return fail(None if data.get("feasible") is False else "no feasible: true or false")
    raw = data.get("steps")
    if not isinstance(raw, list) or not raw:
        return fail("feasible but no steps")
    if len(raw) > MAX_VLM_STEPS:
        return fail(f"{len(raw)} steps, more than {MAX_VLM_STEPS}")
    steps: list[MoveStep] = []
    for item in raw:
        if not isinstance(item, dict):
            return fail("a step is not an object")
        names = [re.sub(r"^(the|a|an) ", "", str(item.get(k) or "").strip().lower()) for k in ("object", "target")]
        if not all(names):
            return fail("a step has no object or no target")
        steps.append(
            MoveStep(
                object_name=names[0],
                target_name=names[1],
                object_point=_parse_point(item.get("object_point"), width, height),
                target_point=_parse_point(item.get("target_point"), width, height),
            )
        )
    return TaskPlan(source="vlm", feasible=True, steps=steps, error=None)


# ---- Concrete TaskPlanner strategies ----------------------------------------


class RuleTaskPlanner:
    """Fixed regex rule: one pick-and-place extracted from 'put X on Y'."""

    source = "rule"

    def plan(self, episode_key: str, instruction: str, image: np.ndarray) -> TaskPlan:
        obj = extract_target_from_task(instruction)
        tgt = extract_place_target(instruction) or ""
        return TaskPlan(source=self.source, feasible=True, steps=[MoveStep(object_name=obj, target_name=tgt)])


class MultiStepRuleTaskPlanner:
    """Multi-clause regex rule splitting compound instructions via `split_subtasks`.

    Handles multi-step instructions such as 'put the spoon on the towel and the carrot on the plate'
    without requiring a resident VLM server.
    """

    source = "rule_multistep"

    def plan(self, episode_key: str, instruction: str, image: np.ndarray) -> TaskPlan:
        steps: list[MoveStep] = []
        for clause in split_subtasks(instruction):
            # Strip leading sequence adverbs ("then ", "finally ")
            clean = re.sub(r"^(then|next|finally)\s+", "", clause, flags=re.IGNORECASE).strip()
            obj = extract_target_from_task(clean)
            tgt = extract_place_target(clean) or ""
            if obj and tgt:
                steps.append(MoveStep(object_name=obj, target_name=tgt))
        if not steps:
            return RuleTaskPlanner().plan(episode_key, instruction, image)
        return TaskPlan(source=self.source, feasible=True, steps=steps)


class VlmTaskPlanner:
    """Queries Qwen3-VL (`VLMClient.generate`) with `vlm_plan_prompt` on the first frame."""

    source = "vlm"

    def __init__(self, vlm_client: Any) -> None:
        self.vlm = vlm_client

    def plan(self, episode_key: str, instruction: str, image: np.ndarray) -> TaskPlan:
        answer = self.vlm.generate([image], vlm_plan_prompt(instruction))
        parsed = parse_vlm_plan(answer["text"], image.shape[1], image.shape[0])
        parsed.metadata = {
            "vlm_plan": {
                "feasible": parsed.feasible,
                "steps": [s.to_dict() for s in parsed.steps],
                "error": parsed.error,
            },
            "vlm_plan_text": answer["text"],
        }
        return parsed


def marks_to_steps(marks: list[dict[str, Any]]) -> list[MoveStep]:
    """Convert VP-VLA per-subtask marks into ordered MoveSteps."""
    moves: list[MoveStep] = []
    last_obj: str | None = None
    for m in marks:
        last_obj = m["object"] or last_obj
        if not (m["target"] and last_obj):
            continue
        move = MoveStep(object_name=last_obj, target_name=m["target"])
        if moves and moves[-1].object_name.lower() == last_obj.lower():
            moves[-1] = move
        else:
            moves.append(move)
    return moves


class VpMarksTaskPlanner:
    """Uses VP-VLA's VLM subtask decomposition + subtask detection marks on the first frame."""

    source = "vp"

    def __init__(self, vlm_client: Any) -> None:
        self.vlm = vlm_client

    def plan(self, episode_key: str, instruction: str, image: np.ndarray) -> TaskPlan:
        parts = self.vlm.decompose_task(instruction)
        if parts:
            subtasks, subtasks_from = list(parts), "vlm"
        else:
            subtasks, subtasks_from = split_subtasks(instruction.lower()), "rule"

        marks: list[dict[str, Any]] = []
        for i, part in enumerate(subtasks):
            answer = self.vlm.detect_subtask(
                reference_image=None,
                current_image=image,
                task_description=instruction,
                current_subtask=part,
                next_subtask=subtasks[i + 1] if i + 1 < len(subtasks) else None,
                gripper_state="OPEN",
            )
            if answer.get("error"):
                raise RuntimeError(f"VLM subtask detection failed: {answer['error']}")
            marks.append(
                {
                    "subtask": part,
                    "object": clean_mark(answer.get("target_object")),
                    "target": clean_mark(answer.get("target_location")),
                    "text": answer.get("raw_response"),
                }
            )
        steps = marks_to_steps(marks)
        return TaskPlan(
            source=self.source,
            feasible=bool(steps),
            steps=steps,
            error=None if steps else "no target",
            failure=None if steps else "VLM marks: no target",
            metadata={"vp_subtasks": subtasks, "vp_subtasks_from": subtasks_from, "vp_marks": marks},
        )
