"""Tests for the paper's scorer: the selector's choice, the paired energy test, and the results ledger."""

from __future__ import annotations

import pytest

from experiments.paper.score_paper import (
    DEFAULT_VERIFIED_JSON,
    _controller_joules,
    _energy_test,
    _planner_share_pct,
    _run_summary,
    _sim_joules_per_step,
    validate_verified_json,
)
from vpvla.analysis import Run
from vpvla.schema import EpisodeRecord, RunManifest, append_episode, write_manifest

TASK_A = "PutSpoonOnTableClothInScene-v0"
TASK_B = "PutCarrotOnPlateInScene-v0"


def _write_run(root, name: str, episodes: list[dict]) -> Run:
    d = root / name
    write_manifest(d, RunManifest(run_name=name, config={"controller": "selector"}))
    for ep in episodes:
        append_episode(
            d,
            EpisodeRecord(
                episode_key=f"{ep['task']}/e16/{ep['episode_id']}",
                task=ep["task"],
                episode_id=ep["episode_id"],
                layout_seed=16,
                layout_per_episode=True,
                instruction="put spoon on towel",
                success=ep.get("success", True),
                steps=ep.get("steps", 10),
                wall_seconds=2.0,
                gpu_energy_joules=ep.get("joules"),
                controller=ep.get("controller", {}),
            ),
        )
    return Run.load(d)


def test_planner_share_reads_the_selector_record(tmp_path) -> None:
    # The choice is in controller["selector"]["choice"]: a scorer that read controller["choice"] counted 0 planner picks.
    picks = ["planner", "planner", "vla", "planner"]
    run = _write_run(
        tmp_path,
        "closed_loop",
        [
            {
                "task": TASK_A,
                "episode_id": i,
                "success": i != 2,
                "controller": {"selector": {"p_planner": 0.6, "p_vla": 0.5, "choice": c}, "escalated": i == 3},
            }
            for i, c in enumerate(picks)
        ],
    )
    assert _planner_share_pct(run) == 75.0
    summary = _run_summary(run)
    assert summary["episodes"] == 4 and summary["success_pct"] == 75.0
    assert summary["planner_share_pct"] == 75.0 and summary["escalated_episodes"] == 1

    no_selector = _write_run(
        tmp_path, "planner_only", [{"task": TASK_A, "episode_id": 0, "controller": {"mode": "planner"}}]
    )
    assert _planner_share_pct(no_selector) is None
    assert "planner_share_pct" not in _run_summary(no_selector)


def test_energy_test_is_paired_by_episode_index_without_the_simulator_part(tmp_path) -> None:
    tasks = (TASK_A, TASK_B)
    null_run = _write_run(
        tmp_path, "null", [{"task": t, "episode_id": i, "steps": 10, "joules": 1000.0} for t in tasks for i in range(4)]
    )
    sim = _sim_joules_per_step(null_run)
    assert sim == {TASK_A: 100.0, TASK_B: 100.0}

    def energy_run(name: str, controller_joules: float) -> Run:
        return _write_run(
            tmp_path,
            name,
            [
                {"task": t, "episode_id": i, "steps": 10, "joules": 1000.0 + controller_joules}
                for t in tasks
                for i in range(4)
            ],
        )

    cheap, costly = energy_run("cheap", 2000.0), energy_run("costly", 9000.0)
    assert set(_controller_joules(cheap, sim).values()) == {2000.0}

    res = _energy_test(cheap, costly, sim, "cheap_vs_costly")
    assert (res["new_kj"], res["base_kj"], res["diff_kj"]) == (2.0, 9.0, -7.0)
    assert (res["episodes"], res["units"], res["lower"], res["higher"]) == (8, 4, 4, 0)
    assert res["p_value"] == pytest.approx(2 / 2**4)  # every one of the 4 index units is lower: exact sign-flip


def test_results_ledger_is_valid() -> None:
    validate_verified_json(DEFAULT_VERIFIED_JSON)
