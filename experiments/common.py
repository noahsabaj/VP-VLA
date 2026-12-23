"""Run verification, paired statistics and table files shared by the studies.

Recorded digests fix the byte formats, and published summaries fix the rounding.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, fields, is_dataclass
from pathlib import Path
from statistics import mean
from typing import Any, TypeVar, get_type_hints

import numpy as np

from vpvla.analysis import Run, bootstrap_interval, compare_arms
from vpvla.config import EvalConfig
from vpvla.provenance import check_config, require_clean

Row = TypeVar("Row")


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_immutable(path: Path, data: dict[str, Any]) -> None:
    """Write a study input once. Accept an identical rerun and refuse any change."""
    content = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise FileExistsError(f"Study inputs changed, refusing to overwrite {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def write_csv(path: Path, rows: Sequence[Any]) -> None:
    """Write dictionaries or dataclasses, with the columns of the first row."""
    records = [asdict(row) if is_dataclass(row) else row for row in rows]
    columns = list(records[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def read_csv(path: Path, record_type: type[Row]) -> list[Row]:
    """Read rows of a dataclass, converting by its annotations. An empty cell is None only in an optional field."""
    names = [field.name for field in fields(record_type)]
    hints = get_type_hints(record_type)
    parsers = {name: _parser(hints[name]) for name in names}
    with path.open(newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames != names:
            raise ValueError(f"Unexpected columns in {path}")
        return [record_type(**{name: parsers[name](value) for name, value in row.items()}) for row in rows]


def _parser(hint: Any):
    if hint in (str, int, float):
        return hint
    if hint == float | None:
        return lambda value: float(value) if value else None
    raise TypeError(f"Unsupported column type {hint}")


def read_jsonl(path: Path, *, allow_missing: bool = False) -> list[dict[str, Any]]:
    if allow_missing and not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_verified(path: Path, cfg: EvalConfig, *, seed: int, keys: Collection[tuple[str, int]] | None = None) -> Run:
    """Load a run made by unmodified code from exactly `cfg`, with a measured layout of `seed` for every record.

    The checkpoint and selector paths belong to the machine that ran the study, so callers check their digests.
    """
    run = Run.load(path)
    stamp = run.manifest
    if not stamp or not stamp.provenance or stamp.run_name != cfg.name:
        raise ValueError(f"Missing provenance for {cfg.name} in {path}")
    require_clean(stamp.provenance, stamp.git_commit, cfg.name)
    expected = cfg.to_dict()
    if cfg.needs_policy_server():
        expected["policy"]["ckpt_path"] = stamp.config["policy"]["ckpt_path"]
    if cfg.controller == "selector":
        expected["selector_path"] = stamp.config["selector_path"]
    try:
        check_config(stamp.config, expected, ignore=set())
    except ValueError as exc:
        raise ValueError(f"Unexpected configuration of {cfg.name}: {exc}") from exc
    if keys is not None and run.by_key.keys() != set(keys):
        raise ValueError(f"Missing or unexpected trials in {cfg.name}")
    if any(
        r.layout_seed != seed or not r.layout_per_episode or not r.layout_truth or not r.instruction for r in run.records
    ):
        raise ValueError(f"Expected measured iid{seed} layouts and instructions in {cfg.name}")
    return run


def paired_contrast(a: dict, b: dict, *, clustered: bool = False) -> dict:
    """Compare two arms on identical trials, resampling complete layout indices when clustered."""
    if a.keys() != b.keys():
        raise ValueError("Unpaired trial keys")
    comp = compare_arms(a, b, unit_mode="index" if clustered else "episode")
    if comp.n_episodes != len(a):
        raise ValueError("Incomplete index clusters")
    return {
        "diff_pp": round(comp.diff * 100, 3),
        "ci_pp": [round(100 * comp.ci_low, 3), round(100 * comp.ci_high, 3)],
        "up": comp.units_up,
        "down": comp.units_down,
        "units": comp.n_units,
        "p": comp.p_value,
    }


def holm_adjusted(ps: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order."""
    adjusted = [0.0] * len(ps)
    largest = 0.0
    for rank, i in enumerate(sorted(range(len(ps)), key=ps.__getitem__)):
        largest = max(largest, min(1.0, (len(ps) - rank) * ps[i]))
        adjusted[i] = largest
    return adjusted


def leave_one_task_out(differences: Mapping[tuple[str, int], float]) -> list[float]:
    """Smallest and largest mean difference in percentage points when one task is left out."""
    tasks = {task for task, _ in differences}
    means = [100 * mean(d for (task, _), d in differences.items() if task != left_out) for left_out in tasks]
    return [round(min(means), 3), round(max(means), 3)]


def paired_effect(changes: Sequence[float], tasks: Sequence[str]) -> dict[str, Any]:
    """Mean paired change with a bootstrap interval stratified by task. The order of the trials fixes the resamples."""
    values = np.array(changes, float)
    ci = bootstrap_interval(values, np.array(tasks), draws=10000, seed=0)
    return {"diff_pp": round(100 * float(values.mean()), 4), "ci_pp": [round(100 * x, 4) for x in ci]}
