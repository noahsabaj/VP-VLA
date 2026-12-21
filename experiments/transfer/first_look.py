"""Independently reconstruct the frozen transfer router from its public pre-motion inputs."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

from vpvla.controllers.selector import extract_features
from vpvla.controllers.support import normalize_instruction
from vpvla.provenance import file_digest

from .prepare import TASKS_SHA256, TRAINING

ARCHIVE = Path(__file__).resolve().parents[2] / "paper/data/routing/inputs.json"
FILES = ("paired.csv", "online.csv", "summary.json", "first_look.csv", "guarded.json")


@dataclass(frozen=True)
class FirstLook:
    condition: str
    task: str
    index: int
    plan_path_ratio: float
    grasp_valid_depth_frac: float
    grasp_turn_rad: float
    grasp_reach_m: float
    steps: int
    source: str
    destination: str
    source_instances: int
    destination_instances: int


def capture(trial, data: dict) -> FirstLook:
    """Preserve only the fields needed in addition to the paired outcome table."""
    plan = data.get("vlm_plan") or {}
    if bool(plan.get("feasible")) != bool(trial.feasible):
        raise ValueError("Inconsistent first language decision")
    steps = plan.get("steps") or []
    move = steps[0] if len(steps) == 1 else {}
    features = data.get("features") or {}
    values = extract_features(data, ["plan_path_ratio", "grasp_valid_depth_frac", "grasp_turn_rad", "grasp_reach_m"])
    return FirstLook(
        trial.condition,
        trial.task,
        trial.index,
        *values,
        len(steps),
        normalize_instruction(move.get("object") or ""),
        normalize_instruction(move.get("target") or ""),
        int(features.get("grasp_sam3_count") or 0),
        int(features.get("place_sam3_count") or 0),
    )


def _probability(model: dict, values: dict) -> float:
    if model["tasks"]:
        raise ValueError("A task indicator entered the task-free score")
    factors = zip(model["features"], model["mean"], model["std"], model["w"], strict=True)
    z = model["b"] + math.fsum(w * ((values[name] - mean) / std) for name, mean, std, w in factors)
    return 1 / (1 + math.exp(-max(-60, min(z, 60))))


def verify_one(row, view: FirstLook, model: dict) -> None:
    if (row.condition, row.task, row.index) != (view.condition, view.task, view.index):
        raise ValueError("Misaligned first look")
    values = {
        "plan_ok": row.pregrasp,
        "plan_path_ratio": view.plan_path_ratio,
        "grasp_valid_depth_frac": view.grasp_valid_depth_frac,
        "place_valid_depth_frac": row.valid_depth,
        "grasp_turn_rad": view.grasp_turn_rad,
        "grasp_reach_m": view.grasp_reach_m,
    }
    if (
        not all(math.isfinite(x) for x in values.values())
        or not 0 <= view.grasp_valid_depth_frac <= 1
        or min(view.steps, view.source_instances, view.destination_instances) < 0
        or (view.steps != 1 and (view.source or view.destination))
    ):
        raise ValueError("Invalid first-look measurements")
    support = model["support"]
    word = normalize_instruction(row.instruction) in support["commands"]
    move = (
        row.feasible
        and view.steps == view.source_instances == view.destination_instances == 1
        and [view.source, view.destination] in support["pairs"]
    )
    if row.support != ("wording" if word else "move" if move else "none"):
        raise ValueError("Inconsistent command or object support")
    scores = [_probability(model[arm], values) if row.feasible else 0.0 for arm in ("planner", "vla")]
    if any(abs(x - y) > 1e-12 for x, y in zip(scores, (row.p_planner, row.p_policy), strict=True)):
        raise ValueError("Controller scores disagree with the first look")
    if row.uses_planner("A") != bool(row.feasible and scores[0] >= scores[1]):
        raise ValueError("First-look scores changed a decision")


def verify(directory: Path, trials: list):
    provenance = json.loads((directory / "provenance.json").read_text())
    exports = {name: file_digest(directory / name) for name in FILES}
    if exports != provenance["exports"] or provenance["sha256"]["guarded"] != exports["guarded.json"]:
        raise ValueError("Transfer outputs differ from their source fingerprints")
    base = json.loads(ARCHIVE.read_text())
    model = json.loads((directory / "guarded.json").read_text())
    training = model["trained_on"]
    if (
        model["rule"] != "supported-two-model"
        or model["planner"] != base["models"]["t5"]["planner"]
        or model["vla"] != base["models"]["t5"]["policy"]
        or training["tasks_sha256"] != TASKS_SHA256
        or training["selector_sha256"] != provenance["sha256"]["rich"]
        or training["training_sha256"] != {k: base["sources"][k] for k in TRAINING}
    ):
        raise ValueError("Guard differs from the original task-free fit or its training sources")
    with (directory / "first_look.csv").open() as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != [x.name for x in fields(FirstLook)]:
            raise ValueError("Invalid first-look header")
        for trial, data in zip(trials, reader, strict=True):
            for field in ("index", "steps", "source_instances", "destination_instances"):
                data[field] = int(data[field])
            for field in ("plan_path_ratio", "grasp_valid_depth_frac", "grasp_turn_rad", "grasp_reach_m"):
                data[field] = float(data[field])
            verify_one(trial, FirstLook(**data), model)
