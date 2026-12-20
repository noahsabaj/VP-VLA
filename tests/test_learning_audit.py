"""Verify published cue contrasts and distinguish original and interrupted studies."""

import csv
import json
from pathlib import Path

import pytest

from experiments.ark_memory.cue_replay import COUNT, summarize

ROOT = Path(__file__).resolve().parents[1] / "experiments/learning_results"


def test_published_cue_measurements_are_matched_and_reproducible():
    files = list((ROOT / "cue").glob("*.csv"))
    assert len(files) >= 2
    hashes = set()
    source_ids = set()
    for path in files:
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        record = json.loads(path.with_suffix(".json").read_text())
        summary = summarize(rows)
        assert len(rows) == COUNT * 4 and summary == record["results"]
        hashes.add(record["traces_sha256"])
        source_ids.add(tuple(sorted({r["index"] for r in rows})))
        if record["policy_type"] == "markov":
            for time in (12, 30):
                assert summary[f"early_{time}"]["selected_mm"] == 0
                assert summary[f"early_{time}"]["candidates_mm"] == 0
                assert summary[f"early_{time}"]["ranking_pct"] == 50
        with pytest.raises(ValueError):
            summarize(rows[:-1])
    assert len(hashes) == len(source_ids) == 1


def test_interrupted_historical_probes_are_kept_separate():
    runs = json.loads((ROOT / "historical.json").read_text())
    assert len(runs) == len({r["name"] for r in runs}) == 23
    assert sum(bool(r["changed_version"]) for r in runs) == 12
    assert sum(len(r["changed_version"]) for r in runs) == 25
    partial = [r for r in runs if not r["complete"]]
    assert len(partial) == 1 and partial[0]["training_rows_after_last_probe"] == 37


def test_far_plate_projection_in_robot_base_frame():
    import numpy as np

    from experiments.ark_memory.cue_replay import plate_axis, projected_mm

    objects = np.zeros((4, 3, 3))
    objects[:, 1, 0] = -0.2
    objects[:, 2, 0] = 0.2
    objects[1:, 0, 2] = 0.08
    objects[-1, 0, 0] = -0.1
    wrist = np.zeros((4, 8))
    wrist[-1, 0] = 0.1
    axis = plate_axis(objects, wrist)
    np.testing.assert_allclose(axis, [1, 0])
    near = np.zeros((2, 8, 5, 7))
    far = near.copy()
    far[:, :, :2, 0] = 0.003
    far[:, :, :2, 1] = 0.03
    far[:, :, 2:, :] = 12
    assert projected_mm(near, far, axis) == pytest.approx(3)
    assert projected_mm(far, near, axis) == pytest.approx(-3)
    with pytest.raises(ValueError, match="coordinate"):
        plate_axis(objects, -wrist)
