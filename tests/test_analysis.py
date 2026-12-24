"""Tests for vpvla.analysis: stats, Run summaries, paired comparisons and offline selector scoring."""

from __future__ import annotations

import copy
import json
import re
from dataclasses import replace
from functools import reduce
from typing import Any

import numpy as np
import pytest

from vpvla.__main__ import main
from vpvla.analysis import (
    Run,
    compare_runs,
    offline_asm_eval,
    sign_flip,
)
from vpvla.config import EvalConfig
from vpvla.controllers.selector import fit_two_model
from vpvla.schema import EpisodeRecord, RunManifest, append_episode, write_manifest

CLEAN = {
    "commit": "abc",
    "dirty": False,
    "source_sha256": "code",
    "simulator": {"commit": "def", "dirty": False, "source_sha256": "sim"},
    "environment": {"simpler": {"numpy": "1.26"}},
    "inputs": {
        "checkpoint": {"path": "/a.pt", "sha256": "weights"},
        "vlm/vocab": {"path": "/q", "sha256": "qwen"},
    },
}


def _write_run(root, name: str, outcomes: list[tuple[str, int, bool]], controller_fn=None) -> Run:
    d = root / name
    write_manifest(d, RunManifest(name, {"controller": "planner"}, git_commit="abc", provenance=CLEAN))
    for task, ep_id, ok in outcomes:
        ctrl = controller_fn(task, ep_id, ok) if controller_fn else {"sessions": []}
        append_episode(
            d,
            EpisodeRecord(
                episode_key=f"{task}/e16/{ep_id}",
                task=task,
                episode_id=ep_id,
                layout_seed=16,
                layout_per_episode=True,
                instruction="put spoon on towel",
                success=ok,
                steps=25,
                wall_seconds=2.0,
                controller=ctrl,
            ),
        )
    return Run.load(d)


def test_stats_core() -> None:
    base = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=float)
    new = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=float)
    assert sign_flip(new - base, scale=1) == pytest.approx(2 / 2**8)


def test_run_summary_compare_and_offline_asm(tmp_path) -> None:
    t1 = "PutSpoonOnTableClothInScene-v0"
    t2 = "PutCarrotOnPlateInScene-v0"
    p_outcomes = [(t1, i, i % 2 == 0) for i in range(16)] + [(t2, i, i % 2 == 0) for i in range(16)]
    v_outcomes = [(t1, i, i % 2 == 1) for i in range(16)] + [(t2, i, i % 2 == 1) for i in range(16)]
    strong_outcomes = [(t1, i, True) for i in range(16)] + [(t2, i, True) for i in range(16)]

    p_run = _write_run(
        tmp_path,
        "planner",
        p_outcomes,
        controller_fn=lambda t, i, ok: {
            "task_source": "rule",
            "vlm_plan_feasible": True,
            "failure": None if ok else "pregrasp plan failed",
            "sessions": [
                {
                    "plans": [{"success": ok, "ee_path_length": 0.2, "ee_straight_length": 0.2}],
                    "features": {"grasp_turn_rad": 0.1 if ok else 1.5, "grasp_reach_m": 0.2},
                }
            ],
        },
    )
    v_run = _write_run(tmp_path, "vla", v_outcomes)
    s_run = _write_run(tmp_path, "strong", strong_outcomes)

    summary = "\n".join(p_run.summary_lines())
    assert "16/32 (50.0%)" in summary
    assert "pregrasp plan failed: 16" in summary

    cmp_ep = compare_runs(s_run, p_run, unit_mode="episode", draws=200)
    cmp_idx = compare_runs(s_run, p_run, unit_mode="index", draws=200)
    assert cmp_ep.diff == pytest.approx(0.5)
    assert cmp_ep.p_value < 0.001
    assert cmp_idx.n_units == 16 and cmp_idx.units_up == 8 and cmp_idx.units_down == 0

    asm = fit_two_model(
        p_run.records, np.array([float(v_run.by_key[(r.task, r.episode_id)].success) for r in p_run.records])
    )
    off = offline_asm_eval(p_run, v_run, asm)
    assert off["asm_rate"] == pytest.approx(1.0)
    assert off["oracle_rate"] == pytest.approx(1.0)


def test_runs_with_older_records_summarize_and_compare_but_train_no_selector(tmp_path, capsys) -> None:
    task = "PutSpoonOnTableClothInScene-v0"
    old = {
        "mode": "planner",
        "task_source": "rule",
        "plans": [{"success": True}],
        "features": {},
        "failure": "grasp missed",
    }
    for name, success in (("old", False), ("older", True)):
        run = _write_run(tmp_path, name, [(task, i, success) for i in range(12)], controller_fn=lambda *_: old)
        lines = [json.loads(line) for line in (run.path / "episodes.jsonl").read_text().splitlines()]
        for line in lines:
            line["schema_version"] = 2
            del line["depth_faults"]
        (run.path / "episodes.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    main(["summarize", str(tmp_path / "old")])
    assert "Failures: grasp missed: 12" in capsys.readouterr().out
    main(["compare", str(tmp_path / "older"), str(tmp_path / "old")])
    assert "+100.0 pp" in capsys.readouterr().out
    out = tmp_path / "selector.json"
    with pytest.raises(ValueError, match="older record format"):
        main(["selector", "train", "--pair", f"{tmp_path / 'old'}:{tmp_path / 'older'}", "--out", str(out)])
    assert not out.exists()


def test_index_comparison_refuses_to_drop_matched_episodes(tmp_path) -> None:
    long, short = "ClutteredSpoonOnTowel-v0", "CarrotOnNearPlate-v0"
    keys = [(long, i) for i in range(6)] + [(short, i) for i in range(2)]
    new = _write_run(tmp_path, "new", [(t, i, i >= 2) for t, i in keys])
    base = _write_run(tmp_path, "base", [(t, i, False) for t, i in keys])

    with pytest.raises(ValueError, match="4 of 8 matched episodes"):
        compare_runs(new, base, unit_mode="index", draws=50)
    by_episode = compare_runs(new, base, unit_mode="episode", draws=50)
    assert (by_episode.n_episodes, by_episode.n_dropped) == (8, 0)
    partial = compare_runs(new, base, unit_mode="index", draws=50, allow_partial=True)
    assert (partial.n_episodes, partial.n_dropped) == (4, 4)
    assert "4 matched eps dropped" in partial.format_line()

    balanced = [k for k in keys if k[1] < 2]
    a = _write_run(tmp_path, "a", [(t, i, True) for t, i in balanced])
    b = _write_run(tmp_path, "b", [(t, i, False) for t, i in balanced])
    assert compare_runs(a, b, unit_mode="index", draws=50).format_line() == (
        "a vs b: 100.0% vs 0.0% (+100.0 pp, 95% CI +100.0 to +100.0; 4 eps, 2 units: 2 up, 0 down; exact p = 0.5)"
    )


def _with(base: dict[str, Any], path: str, value: Any) -> dict[str, Any]:
    """A copy of nested settings with one of them changed. A dot separates the levels."""
    out = copy.deepcopy(base)
    *parents, last = path.split(".")
    reduce(dict.__getitem__, parents, out)[last] = value
    return out


WEIGHTS = {"checkpoint": {"path": "/b.pt", "sha256": "other"}, "vlm/vocab": CLEAN["inputs"]["vlm/vocab"]}
CONFIG = EvalConfig(name="x", controller="vla").to_dict()


@pytest.mark.parametrize(
    ("provenance", "config", "reason"),
    [
        (CLEAN, CONFIG, None),
        ({}, CONFIG, "new has no provenance"),
        (_with(CLEAN, "source_sha256", "newer"), CONFIG, "source digests"),
        (_with(CLEAN, "dirty", True), CONFIG, "Modified or unknown source revision in new"),
        (_with(CLEAN, "dirty", None), CONFIG, "Modified or unknown source revision in new"),
        (_with(CLEAN, "commit", "unknown"), CONFIG, "Modified or unknown source revision in new"),
        (_with(CLEAN, "simulator.dirty", True), CONFIG, "Modified or unknown source revision in new"),
        (_with(CLEAN, "simulator.source_sha256", "newer"), CONFIG, "different simulators"),
        (_with(CLEAN, "environment.simpler.numpy", "2.0"), CONFIG, "simpler.numpy  1.26 -> 2.0"),
        (_with(CLEAN, "environment.mimic", {"numpy": "2.0"}), CONFIG, None),  # only the new run uses this service
        # Other weights are fine when they are what the runs compare, and a defect under one name.
        (_with(CLEAN, "inputs", WEIGHTS), CONFIG, "different policy files under the same settings"),
        (_with(CLEAN, "inputs", WEIGHTS), _with(CONFIG, "policy.ckpt_path", "/b.pt"), None),
        (_with(CLEAN, "inputs.vlm/vocab.sha256", "other"), _with(CONFIG, "policy.ckpt_path", "/b.pt"), "vlm"),
        (_with(CLEAN, "inputs.vlm/tokens", {"sha256": "added"}), CONFIG, "different vlm files"),
        (_with(CLEAN, "inputs.checkpoint.path", "/moved.pt"), CONFIG, None),
        (_with(CLEAN, "inputs", {}), _with(CONFIG, "controller", "planner"), None),
    ],
)
def test_comparison_needs_the_same_code_simulator_and_inputs(tmp_path, capsys, provenance, config, reason) -> None:
    keys = [("PutSpoonOnTableClothInScene-v0", i) for i in range(12)]
    for name, success in (("new", True), ("base", False)):
        _write_run(tmp_path, name, [(t, i, success) for t, i in keys])
    write_manifest(tmp_path / "base", RunManifest("base", CONFIG, git_commit="abc", provenance=CLEAN))
    commit = provenance.get("commit", "unknown")
    write_manifest(tmp_path / "new", RunManifest("new", config, git_commit=commit, provenance=provenance))
    command = ["compare", str(tmp_path / "new"), str(tmp_path / "base")]
    if reason is None:
        main(command)
        assert capsys.readouterr().out.endswith("exact p = 0.000488) [SIGNIFICANT]\n")
        reason = "requested, although the recorded provenance matches"
    else:
        with pytest.raises(ValueError, match=rf"(?s)not comparable: .*{re.escape(reason)}.*--exploratory"):
            main(command)
        assert not capsys.readouterr().out
    main([*command, "--exploratory"])
    out = capsys.readouterr().out
    assert "exploratory, no significance claim: " in out and reason in out and "SIGNIFICANT" not in out


@pytest.mark.parametrize(
    ("changes", "allowed"),
    [
        ({}, False),
        ({"instruction_set": "synonyms"}, True),
        ({"instruction_set": "synonyms", "workers": 1, "name": "y"}, True),
        ({"instruction_set": "synonyms", "controller": "planner"}, False),
    ],
)
def test_other_instructions_must_be_the_only_change(tmp_path, changes, allowed) -> None:
    record = EpisodeRecord("t/iid1/0", "t", 0, 1, True, "put the spoon on the towel", True, 5, 1.0)
    base = Run(tmp_path, RunManifest("base", CONFIG, git_commit="abc", provenance=CLEAN), [record])
    manifest = RunManifest("new", {**CONFIG, **changes}, git_commit="abc", provenance=CLEAN)
    new = Run(tmp_path, manifest, [replace(record, instruction="set the spoon down on the towel")])
    if allowed:
        assert compare_runs(new, base, draws=50).exploratory is None
        return
    with pytest.raises(ValueError, match="different instructions in 1 of 1 trials"):
        compare_runs(new, base, draws=50)
    (reason,) = compare_runs(new, base, draws=50, exploratory=True).exploratory
    assert "different instructions" in reason


def test_exploratory_option_never_pairs_different_layouts(tmp_path) -> None:
    record = EpisodeRecord("t/iid1/0", "t", 0, 1, True, "put the spoon on the towel", True, 5, 1.0)
    base, other = Run(tmp_path, None, [record]), Run(tmp_path, None, [replace(record, layout_seed=2)])
    with pytest.raises(ValueError, match="Layout seed or mode mismatch"):
        compare_runs(other, base, exploratory=True)
    unproven = compare_runs(base, base, draws=50, exploratory=True)
    line = replace(unproven, p_value=0.0).format_line(significant=True)
    assert "SIGNIFICANT" not in line and "no provenance" in line
