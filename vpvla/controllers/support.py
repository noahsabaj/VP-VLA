"""Pre-motion fallback when a learned selector has no evidence of task coverage."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from vpvla.schema import EpisodeRecord


def normalize_instruction(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", text.lower()))


def _move(data: dict[str, Any]) -> tuple[str, str] | None:
    plan = data.get("vlm_plan") or {}
    steps = plan.get("steps") or []
    if not plan.get("feasible") or len(steps) != 1:
        return None
    step = steps[0]
    pick = normalize_instruction(step.get("object") or "")
    place = normalize_instruction(step.get("target") or "")
    return (pick, place) if pick and place else None


def geometric_choice(data: dict[str, Any], threshold: float = 0.30) -> str:
    """Use only the first pregrasp and the observed valid-pixel fraction, never the noise label."""
    plans = data.get("plans") or []
    valid = (data.get("features") or {}).get("place_valid_depth_frac")
    if not data.get("vlm_plan_feasible") or not plans or not plans[0].get("success") or valid is None:
        return "vla"
    return "planner" if threshold <= float(valid) <= 1.0 else "vla"


@dataclass(frozen=True)
class TrainingSupport:
    """Training-only command vocabulary and recurring VLM object/destination pairs."""

    commands: frozenset[str]
    pairs: frozenset[tuple[str, str]]

    @classmethod
    def build(cls, commands: Iterable[str], planner_records: Iterable[EpisodeRecord]) -> TrainingSupport:
        # Count all training requests in the denominator, including parse failures.
        sizes: Counter[str] = Counter()
        counts: dict[str, Counter[tuple[str, str]]] = defaultdict(Counter)
        for record in planner_records:
            sizes[record.task] += 1
            if (pair := _move(record.controller)) is not None:
                counts[record.task][pair] += 1
        pairs = frozenset(pair for task, hist in counts.items() for pair, n in hist.items() if 2 * n >= sizes[task])
        vocabulary = frozenset(x for word in commands if (x := normalize_instruction(word)))
        if not vocabulary or not pairs:
            raise ValueError("Need non-empty training instructions and single-step VLM plans")
        return cls(vocabulary, pairs)

    def match(self, instruction: str, data: dict[str, Any]) -> str:
        """Do not inspect task name, evaluation condition, later motions or outcome."""
        if normalize_instruction(instruction) in self.commands:
            return "wording"
        features = data.get("features") or {}
        unique = features.get("grasp_sam3_count") == features.get("place_sam3_count") == 1
        if unique and _move(data) in self.pairs:
            return "move"
        return "none"

    def to_json(self) -> dict[str, Any]:
        return {"commands": sorted(self.commands), "pairs": [list(pair) for pair in sorted(self.pairs)]}

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> TrainingSupport:
        return cls(frozenset(data["commands"]), frozenset((x, y) for x, y in data["pairs"]))
