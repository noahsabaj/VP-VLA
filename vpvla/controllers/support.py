"""Pre-motion fallback when a learned selector has no evidence of task coverage."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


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
class PolicyCalibration:
    """Earlier binary policy outcomes keyed by request. One fixed budget, frozen at deployment."""

    mode: str
    observations: dict[str, tuple[int, ...]]

    def __post_init__(self):
        if self.mode not in ("scene", "request"):
            raise ValueError("Expected a scene or request calibration")
        if len({len(v) for v in self.observations.values()}) != 1:
            raise ValueError("Expected a common calibration budget")
        for text, values in self.observations.items():
            if not text or text != normalize_instruction(text) or not values or not set(values) <= {0, 1}:
                raise ValueError("Expected normalized instructions with binary policy outcomes")

    def estimate(self, instruction: str) -> float | None:
        values = self.observations.get(normalize_instruction(instruction))
        return None if values is None else (sum(values) + 1) / (len(values) + 2)

    def to_json(self) -> dict:
        return {"mode": self.mode, "observations": {k: list(v) for k, v in self.observations.items()}}

    @classmethod
    def from_json(cls, data: dict) -> PolicyCalibration:
        return cls(data["mode"], {k: tuple(v) for k, v in data["observations"].items()})


@dataclass(frozen=True)
class TrainingSupport:
    """Training-only command vocabulary and recurring VLM object/destination pairs."""

    commands: frozenset[str]
    pairs: frozenset[tuple[str, str]]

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
