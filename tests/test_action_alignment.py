"""Averaged forecasts are matched by control step, independent of when inference was requested."""

from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import PolicyServers, make_frame

from vpvla.__main__ import _eval_config, build_parser
from vpvla.config import EvalConfig, PolicyConfig
from vpvla.controllers import vpvla_policy
from vpvla.controllers.base import Episode


def _play(chunks: list[np.ndarray], steps: int, **settings) -> tuple[np.ndarray, dict]:
    """The motions and gripper commands of an episode whose policy predicts `chunks`, one after the other."""
    servers, answers = PolicyServers(), iter(chunks)
    policy = replace(
        servers.policy(**settings),
        client=SimpleNamespace(predict=lambda example: next(answers)),
        actions=SimpleNamespace(unnormalize=lambda rows: rows),
    )
    session, rows, last = policy.start(Episode("task/e1/0", "pick", make_frame())), [], None
    for step in range(steps):
        action = session.step(make_frame(step, last=last))
        rows.append([*action.world_vector, action.gripper])
        last = action
    return np.array(rows), {**session.result(), "gripper_changes": len(servers.asked) - 1}


class _Original:
    """VP-VLA's own ensembler, which needs a new chunk at every control step."""

    def __init__(self) -> None:
        self.history: deque[np.ndarray] = deque(maxlen=7)

    def average(self, chunk: np.ndarray) -> np.ndarray:
        self.history.append(chunk)
        n = len(self.history)
        rows = np.stack([p[i] for i, p in zip(range(n - 1, -1, -1), self.history, strict=True)])
        ref = rows[-1, :]
        cos_sim = np.sum(rows * ref, axis=1) / (np.linalg.norm(rows, axis=1) * np.linalg.norm(ref) + 1e-7)
        weights = np.exp(0.1 * cos_sim)
        return np.sum((weights / weights.sum())[:, None] * rows, axis=0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mode", ["legacy", "aligned"])
def test_averaging_at_every_step_is_numerically_identical_to_the_original(mode, dtype):
    rng = np.random.default_rng(142)
    chunks = rng.normal(0, 0.1, (250, 16, 7)).astype(dtype)
    chunks[..., 6] = rng.integers(0, 2, chunks.shape[:2])
    original = _Original()
    expected = np.array([original.average(chunk) for chunk in chunks])
    for _ in range(2):  # a second episode starts without the forecasts of the first
        rows, _ = _play(list(chunks), len(chunks), action_aggregation=mode)
        np.testing.assert_array_equal(rows[:, :3], expected[:, :3])
        np.testing.assert_array_equal(rows[:, 3], np.where(expected[:, 6] > 0.5, 1.0, -1.0))


def _chunk(start: float, *grips: float) -> np.ndarray:
    """Motions that count up from `start`, with one gripper value for each row or for all of them."""
    motions = start + np.tile(np.arange(7)[:, None], (1, 6)).astype(float)
    return np.c_[motions, np.broadcast_to(grips, 7)]


def test_clock_alignment_survives_early_replans_and_skips_old_rows(monkeypatch):
    monkeypatch.setattr(vpvla_policy, "ALPHA", 0.0)  # every forecast weighs the same
    # The gripper closes at step 1, so step 2 asks again although one command of the first chunk is left.
    chunks = [_chunk(0, 1, 0, 0, 0, 0, 0, 0), _chunk(10, 0), _chunk(20, 0)]
    rows, report = _play(chunks, 8, action_aggregation="aligned", action_stride=3)
    assert report["policy_queries"] == 3 and report["gripper_changes"] == 1
    # Step 5 averages offsets 5, 3 and 0 of the three chunks. At step 7 the first one no longer predicts an action.
    np.testing.assert_allclose(rows[:2, 0], [0, 1])
    np.testing.assert_allclose(rows[2:5, 0], [(2 + 10) / 2, (3 + 11) / 2, (4 + 12) / 2])
    np.testing.assert_allclose(rows[5:, 0], [(5 + 13 + 20) / 3, (6 + 14 + 21) / 3, (15 + 22) / 2])


def test_gripper_mode_averages_only_the_gripper(monkeypatch):
    monkeypatch.setattr(vpvla_policy, "ALPHA", 0.0)
    chunks = [_chunk(0, 1, 1, 1, 0, 0, 0, 0), _chunk(10, 0.2, 0.8, 1, 1, 1, 1, 1)]
    rows, _ = _play(chunks, 4, action_aggregation="gripper", action_stride=2)
    np.testing.assert_array_equal(rows[:, 0], [0, 1, 10, 11])
    np.testing.assert_array_equal(rows[:, 3], [1, 1, 1, -1])  # means of 1 and 0.2, and of 0 and 0.8


@pytest.mark.parametrize("mode", ["legacy", "direct"])
def test_a_change_of_the_gripper_drops_the_queue_once(mode):
    rows, report = _play([_chunk(0, 0, 0, 1, 1, 1, 1, 1)] * 3, 5, action_aggregation=mode, action_stride=2)
    np.testing.assert_array_equal(rows[:, 0], [0, 0, 1, 0, 1])
    assert (report["policy_queries"], report["gripper_changes"]) == (3, 1)


def test_explicit_aggregation_survives_the_configuration_file():
    cfg = _eval_config(
        build_parser().parse_args(
            [
                "eval",
                "--name",
                "new",
                "--controller",
                "vla",
                "--action-stride",
                "2",
                "--sam-refresh-every",
                "1",
                "--action-aggregation",
                "aligned",
            ]
        )
    )
    cfg.validate()
    assert cfg.policy.action_stride == 2 and cfg.policy.action_aggregation == "aligned"
    assert EvalConfig.from_dict(cfg.to_dict()) == cfg
    with pytest.raises(ValueError):
        PolicyConfig(action_aggregation="gripper", action_stride=9).validate()
    with pytest.raises(ValueError):
        PolicyConfig(action_aggregation="gripper", kind="mimic").validate()
