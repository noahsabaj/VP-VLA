"""Matched gaps and signed errors on one camera silhouette."""

import numpy as np
import pytest

from vpvla.config import EvalConfig, NoiseConfig
from vpvla.provenance import eval_provenance, file_digest
from vpvla.scenes import MissingDepth
from vpvla.scenes.measured_depth import MEASURED, MISSING, UNRESOLVED, DepthPattern, load_bank, rank_map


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
    raw = np.zeros((3, 3))
    state = np.array([MISSING, MEASURED, UNRESOLVED, MEASURED, MEASURED, MEASURED, MEASURED], dtype=np.uint8)
    error = np.array([0, 0.12, 0, 1.7, -0.1, 0.12, -1.2], dtype=np.float32)
    pattern = DepthPattern("test", mask.sum(axis=1), state, error)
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


def test_paired_patterns_need_an_explicit_bank_and_follow_its_assignment(tmp_path, monkeypatch):
    monkeypatch.delenv("VPVLA_DEPTH_BANK", raising=False)
    with pytest.raises(FileNotFoundError, match="VPVLA_DEPTH_BANK"):
        MissingDepth("paired_signed")
    key, name = "NovelCarrotOnTowel-v0/e34/0", "d415_7"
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
