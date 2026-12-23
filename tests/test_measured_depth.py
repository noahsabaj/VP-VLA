"""Matched gaps and signed errors on one camera silhouette."""

from pathlib import Path

import numpy as np
import pytest

from experiments.depth_audit.patterns import CONDITIONS, assignment, jobs, make_pattern
from vpvla.config import EvalConfig, NoiseConfig
from vpvla.provenance import eval_provenance, file_digest
from vpvla.scenes import MissingDepth
from vpvla.scenes.measured_depth import DepthPattern, load_bank, rank_map


def test_same_silhouette_preserves_all_foreground_pixels_and_row_order():
    rows = np.array([1, 3, 2, 14])
    np.testing.assert_array_equal(rank_map(rows, rows), np.arange(rows.sum()))
    np.testing.assert_array_equal(rank_map(np.array([1, 3]), np.array([2, 2])), [1, 3, 1, 3])
    np.testing.assert_array_equal(rank_map(np.array([2, 2]), np.array([1, 1, 1, 1])), [1, 1, 3, 3])
    assert len(rank_map(np.array([3]), np.array([], dtype=int))) == 0
    with pytest.raises(ValueError):
        rank_map(np.array([0, 1]), np.array([1]))


def test_transfer_censors_out_of_range_and_never_fills_missing_simulated_values():
    mask = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 1]], dtype=bool)
    raw = np.array([[0, 0.82, 1], [0.8, 1.8, 0.7], [0.72, 1, 0.3]])
    ref = np.array([[1, 0.7, 1], [np.nan, 0.1, 0.8], [0.6, 1, 1.5]])
    pattern = make_pattern("test", raw, ref, mask)
    # An already missing sample remains absent, and both signs of invalid shifted depth are censored.
    before = np.full_like(raw, 0.5)
    before[2, 0] = 0
    a, b = before.copy(), before.copy()
    gap, signed = (pattern.apply(z, mask, signed=m) for z, m in ((a, False), (b, True)))
    assert signed == {**gap, "signed": True}
    assert (gap["visible"], gap["removed"], gap["censored"], gap["unresolved"], gap["paired"]) == (7, 4, 2, 1, 2)
    np.testing.assert_array_equal(a > 0, b > 0)
    np.testing.assert_array_equal(a[~mask], before[~mask])
    np.testing.assert_array_equal(b[~mask], before[~mask])
    np.testing.assert_allclose(a[mask], [0, 0.5, 0.5, 0, 0.5, 0, 0])
    np.testing.assert_allclose(b[mask], [0, 0.62, 0.5, 0, 0.4, 0, 0])
    assert pattern.apply(b, ~np.ones_like(mask), signed=True)["visible"] == 0
    with pytest.raises(ValueError):
        DepthPattern("bad", pattern.rows, pattern.state, pattern.error + 1)


def test_assignment_is_immutable_and_requires_an_explicit_bank(tmp_path, monkeypatch):
    pairs = assignment()
    assert len(set(pairs.values())) == len(pairs) == 112
    assert not any("InBasket" in name for name in pairs)
    assert [cfg.name for cfg in jobs(Path("test"))] == ["sensor_" + label for label in CONDITIONS]
    monkeypatch.delenv("VPVLA_DEPTH_BANK", raising=False)
    with pytest.raises(FileNotFoundError, match="VPVLA_DEPTH_BANK"):
        MissingDepth("paired_signed")
    key, name = next(iter(pairs.items()))
    path = tmp_path / "bank.npz"
    np.savez(path, episodes=[key], frames=[name], rows0=[2], state0=[0, 2], error0=[0, -0.1])
    monkeypatch.setenv("VPVLA_DEPTH_BANK", str(path))
    bank = load_bank(path)
    assert set(bank) == {key}
    fault = MissingDepth("paired_gaps")
    assert fault.new_episode(key) and fault.measured.name == name
    assert not fault.new_episode("NovelCarrotInBasket-v0/e34/0") and fault.measured is None
    with pytest.raises(ValueError, match="Missing depth pattern"):
        fault.new_episode("other/e34/0")
    cfg = EvalConfig(name="test", noise=NoiseConfig(missing_depth="paired_gaps"))
    # This check only needs to see which data files the orchestrator will fingerprint.
    monkeypatch.setattr("vpvla.provenance.provenance", lambda machine, *, files, **_: {"inputs": files})
    monkeypatch.setattr(EvalConfig, "needs_planner_sam", lambda self: False)
    monkeypatch.setattr(EvalConfig, "needs_planner_vlm", lambda self: False)
    assert file_digest(eval_provenance(cfg, None)["inputs"]["depth_bank"]) == file_digest(path)


def test_camera_analysis_pairs_each_frame_and_counts_condition_by_repair(tmp_path):
    from dataclasses import replace

    from experiments.common import read_csv, write_csv
    from experiments.depth_audit.patterns import KEYS, SEED
    from experiments.depth_audit.transfer import ARMS, SensorTrial, summarize
    from vpvla.schema import make_episode_key

    frames = assignment()
    rows = []
    for k in ARMS:
        for task, i in KEYS:
            name = frames.get(make_episode_key(task, SEED, True, i), "")
            n = int(bool(name))
            rows.append(
                SensorTrial(
                    k,
                    task,
                    i,
                    int(k == "gaps_plane"),
                    0,
                    1,
                    1,
                    0.2,
                    0.4,
                    0.7,
                    "none",
                    "request",
                    name,
                    n,
                    15 * n,
                    12 * n,
                    n,
                    n,
                    2 * n,
                    n * int(k.endswith("_plane")),
                    4.0 if i != 0 else None,
                )
            )
    report = summarize(rows)
    assert report["gaps"]["repaired_minus_guard"]["diff_pp"] == 100.0
    assert report["correction_signed_minus_gaps"]["diff_pp"] == -100
    assert report["same_counts"] == 112 and report["matched_center_n"] == 105
    assert report["signed"]["by_camera"]["d415"]["n"] == 90
    assert report["gaps"]["switches"] == {"guard": 112, "repaired": 0}
    sensitivity = report["gaps"]["sensitivity"]
    assert sensitivity["changed_choices"] == 112 and sensitivity["lower_choice_mismatches"] == 0
    assert sensitivity["net_from_choices"] == 0 and sensitivity["net_from_center"] == 112
    write_csv(tmp_path / "table.csv", rows)
    assert read_csv(tmp_path / "table.csv", SensorTrial) == rows
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[1:])
    with pytest.raises(ValueError, match="unmatched"):
        summarize([replace(rows[0], frame="mismatched"), *rows[1:]])
    with pytest.raises(ValueError, match="counts"):
        replace(rows[0], removed=4000)
    control = next(x for x in rows if x.projected)
    assert not replace(control, pregrasp=0).after_repair()
    assert not replace(control, feasible=0).after_repair()
    assert replace(control, frame="different", planner=0).after_repair()
