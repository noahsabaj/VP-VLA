"""Tests for vpvla.analysis: stats, Run summaries, paired comparisons, Holm, offline ASM, and legacy importer."""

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
    holm,
    holm_report,
    import_legacy_run,
    mcnemar,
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
        ctrl = controller_fn(task, ep_id, ok) if controller_fn else {"mode": "planner"}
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
    better, worse, p_mc = mcnemar(base, new)
    assert (better, worse) == (8, 0)
    assert p_mc == pytest.approx(2 / 2**8)
    assert sign_flip(new - base, scale=1) == pytest.approx(p_mc)

    assert holm([0.001, 0.03, 0.2], alpha=0.05) == [True, False, False]


def test_run_summary_compare_holm_and_offline_asm(tmp_path) -> None:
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
            "mode": "planner",
            "task_source": "rule",
            "plans": [{"success": ok, "ee_path_length": 0.2, "ee_straight_length": 0.2}],
            "features": {"grasp_turn_rad": 0.1 if ok else 1.5, "grasp_reach_m": 0.2},
            "failure": None if ok else "pregrasp plan failed",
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

    flags, lines = holm_report([cmp_ep, compare_runs(p_run, v_run, draws=200)])
    assert flags == [True, False]
    assert "[SIGNIFICANT]" in lines[0] and "[ns]" in lines[1]

    asm = fit_two_model(
        p_run.records, np.array([float(v_run.by_key[(r.task, r.episode_id)].success) for r in p_run.records])
    )
    off = offline_asm_eval(p_run, v_run, asm)
    assert off["asm_rate"] == pytest.approx(1.0)
    assert off["oracle_rate"] == pytest.approx(1.0)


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
    _, (line,) = holm_report([replace(unproven, p_value=0.0)])
    assert "SIGNIFICANT" not in line and "no provenance" in line


def _write_costs(folder, rows: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "episode_costs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_legacy_import_refuses_repeated_episodes(tmp_path) -> None:
    task = "PutSpoonOnTableClothInScene-v0"
    rows = [{"env_name": task, "obj_episode_id": i, "success": i == 0, "steps": 5} for i in range(2)]
    for level in ("harsh", "none"):
        _write_costs(tmp_path / "levels" / level / task / "eps_0_2", rows)
    with pytest.raises(ValueError, match=r"harsh.*none.*one condition"):
        import_legacy_run(tmp_path / "levels", tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert import_legacy_run(tmp_path / "levels" / "harsh", tmp_path / "out") == 2

    _write_costs(tmp_path / "repeated" / task, [rows[0], rows[0]])
    with pytest.raises(ValueError, match="episode 0"):
        import_legacy_run(tmp_path / "repeated", tmp_path / "out_repeated")

    videos = tmp_path / "videos" / task
    videos.mkdir(parents=True)
    for outcome in ("success", "failure"):
        (videos / f"{outcome}_obj_episode_0.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match=r"failure_obj_episode_0.*success_obj_episode_0"):
        import_legacy_run(tmp_path / "videos", tmp_path / "out_videos")


def test_legacy_import_keeps_gpu_energy(tmp_path) -> None:
    task = "PutSpoonOnTableClothInScene-v0"
    row = {"env_name": task, "success": True, "steps": 5, "seconds": 2.0}
    metered, unmetered = {**row, "obj_episode_id": 0, "gpu_joules": 5000}, {**row, "obj_episode_id": 1}
    _write_costs(tmp_path / "run" / task, [metered, unmetered])
    assert import_legacy_run(tmp_path / "run", tmp_path / "costs_only") == 2
    records = Run.load(tmp_path / "costs_only").records
    assert [r.gpu_energy_joules for r in records] == [5000.0, None]
    assert [r.wall_seconds for r in records] == [2.0, 2.0]


def test_import_legacy_run(tmp_path) -> None:
    # Case 1: legacy planner_stats.jsonl + episode_costs.jsonl
    leg_p = tmp_path / "leg_planner"
    t_dir = leg_p / "PutSpoonOnTableClothInScene-v0"
    t_dir.mkdir(parents=True)
    (t_dir / "planner_stats.jsonl").write_text(
        json.dumps(
            {
                "mode": "planner",
                "env_name": "PutSpoonOnTableClothInScene-v0",
                "obj_episode_id": 0,
                "layout_seed": 16,
                "layout_per_episode": True,
                "task": "put the spoon on the towel",
                "success": True,
                "steps": 33,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (t_dir / "episode_costs.jsonl").write_text(
        json.dumps(
            {
                "env_name": "PutSpoonOnTableClothInScene-v0",
                "obj_episode_id": 0,
                "success": True,
                "steps": 33,
                "seconds": 4.2,
                "model": {"sam": {"calls": 2, "seconds": 0.4}},
                "gpu_joules": 5000.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    out_p = tmp_path / "v2_planner"
    assert import_legacy_run(leg_p, out_p) == 1
    loaded_p = Run.load(out_p)
    assert loaded_p.records[0].success is True and loaded_p.records[0].wall_seconds == pytest.approx(4.2)
    assert loaded_p.records[0].gpu_energy_joules == 5000.0
    assert loaded_p.records[0].model_calls == {"sam": {"calls": 2, "seconds": 0.4}}

    # Case 2: oldest legacy VLA run with .mp4 filenames only
    leg_v = tmp_path / "leg_vla"
    vid = leg_v / "PutCarrotOnPlateInScene-v0" / "eps_0_8" / "ckpt" / "failure_obj_episode_3_moved_False.mp4"
    vid.parent.mkdir(parents=True)
    vid.write_bytes(b"")
    out_v = tmp_path / "v2_vla"
    assert import_legacy_run(leg_v, out_v) == 1
    loaded_v = Run.load(out_v)
    assert loaded_v.records[0].episode_id == 3 and loaded_v.records[0].success is False
