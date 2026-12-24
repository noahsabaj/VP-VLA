"""Tests for vpvla.analysis: stats, Run summaries, paired comparisons and offline selector scoring."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from helpers import make_manifest, make_spec, make_trial, write_run

from vpvla.__main__ import main
from vpvla.analysis import (
    Run,
    compare_runs,
    offline_asm_eval,
    sign_flip,
)
from vpvla.analysis.compare import confounds
from vpvla.controllers.selector import fit_two_model
from vpvla.spec import (
    EpisodeSelector,
    Manifest,
    MeasureEnergy,
    MimicVideo,
    MimicWeights,
    Parallel,
    Planner,
    VpVla,
)

SPOON, CARROT = "PutSpoonOnTableClothInScene-v0", "PutCarrotOnPlateInScene-v0"
Outcomes = list[tuple[str, int, bool]]


def _write_run(root: Path, name: str, outcomes: Outcomes, controller_fn: Any = None, run: Manifest | None = None) -> Run:
    """A finished run of clean checkouts, or with the provenance of `run`."""
    records = [
        make_trial(task, i, 16, success=ok, controller=controller_fn(task, i, ok) if controller_fn else {"sessions": []})
        for task, i, ok in outcomes
    ]
    return Run.load(write_run(root / name, run or make_manifest(make_spec(name=name)), records))


def test_stats_core() -> None:
    base = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=float)
    new = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], dtype=float)
    assert sign_flip(new - base, scale=1) == pytest.approx(2 / 2**8)


def test_run_summary_compare_and_offline_asm(tmp_path) -> None:
    p_outcomes = [(SPOON, i, i % 2 == 0) for i in range(16)] + [(CARROT, i, i % 2 == 0) for i in range(16)]
    v_outcomes = [(SPOON, i, i % 2 == 1) for i in range(16)] + [(CARROT, i, i % 2 == 1) for i in range(16)]
    strong_outcomes = [(SPOON, i, True) for i in range(16)] + [(CARROT, i, True) for i in range(16)]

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
    assert summary.startswith("Run: planner (Planner) — 16/32 (50.0%), mean 0.3s/ep\n")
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


def test_older_runs_summarize_and_compare_but_train_no_selector(tmp_path, capsys) -> None:
    """The run.json and the records of the published runs."""
    controller = {"mode": "planner", "plans": [{"success": True}], "features": {}, "failure": "grasp missed"}
    for name, success in (("old", False), ("older", True)):
        run = _write_run(tmp_path, name, [(SPOON, i, success) for i in range(12)], lambda *_: controller)
        config = {"name": name, "controller": "planner", "policy": {"kind": "vpvla"}}
        manifest = {"run_name": name, "config": config, "git_commit": "abc", "schema_version": 2, "provenance": {}}
        (run.path / "run.json").write_text(json.dumps(manifest))
        lines = [json.loads(line) for line in (run.path / "episodes.jsonl").read_text().splitlines()]
        for line in lines:
            line["schema_version"] = 2
            del line["depth_faults"]
        (run.path / "episodes.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    main(["summarize", str(tmp_path / "old")])
    out = capsys.readouterr().out
    assert "Run: old (unknown) — 0/12" in out and "Failures: grasp missed: 12" in out
    command = ["compare", str(tmp_path / "older"), str(tmp_path / "old")]
    with pytest.raises(ValueError, match="older has no provenance that this version reads; old has no provenance"):
        main(command)
    main([*command, "--exploratory"])
    out = capsys.readouterr().out
    assert "+100.0 pp" in out and "no significance claim: older has no provenance" in out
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


POLICY = VpVla(ckpt=Path("/a.pt"))
DIGESTS = {"policy": "weights", "policy_config": "config", "vlm": "qwen"}
RUN = make_manifest(make_spec(POLICY, name="base"), DIGESTS)


def _run(controller: Any = POLICY, inputs: dict[str, str] | None = None, **changes: Any) -> Manifest:
    """`RUN` with another name, and with other settings, digests and provenance."""
    settings = {name: changes.pop(name) for name in ("instructions", "execution", "save_videos") if name in changes}
    spec = replace(RUN.spec, name="new", controller=controller, **settings)
    return replace(make_manifest(spec, {**DIGESTS, **(inputs or {})}), **changes)


UNKNOWN = "Modified or unknown source revision in new"
SOFTWARE = {"simpler": {"numpy": "1.26"}}
OTHER = VpVla(ckpt=Path("/b.pt"))
MIMIC = [MimicVideo(weights=MimicWeights(experiment=e, action_model=Path("/m.pt"), stats=Path("/s"))) for e in "ab"]


@pytest.mark.parametrize(
    ("new", "base", "reason"),
    [
        (_run(), RUN, None),
        (None, RUN, "new has no provenance that this version reads"),
        (_run(code=replace(RUN.code, sha256="newer")), RUN, "different source digests"),
        (_run(code=replace(RUN.code, commit="e" * 40)), RUN, None),  # only the documentation changed
        (_run(code=replace(RUN.code, dirty=True)), RUN, UNKNOWN),
        (_run(code=replace(RUN.code, dirty=None)), RUN, UNKNOWN),
        (_run(code=replace(RUN.code, commit="unknown")), RUN, UNKNOWN),
        (_run(simulator_code=replace(RUN.simulator_code, dirty=True)), RUN, UNKNOWN),
        (_run(simulator_code=replace(RUN.simulator_code, sha256="newer")), RUN, "different simulators"),
        (
            _run(environment={"simpler": {"numpy": "2.0"}}),
            replace(RUN, environment=SOFTWARE),
            "different software (simpler.numpy 1.26 -> 2.0)",
        ),
        # Only the new run uses this service.
        (_run(environment={**SOFTWARE, "mimic": {"numpy": "2.0"}}), replace(RUN, environment=SOFTWARE), None),
        (_run(simulator=Path("/other"), store=Path("/other"), gpu=3, created="later"), RUN, None),
        # Other weights are fine when they are what the runs compare, and a defect under one name.
        (_run(inputs={"policy": "other"}), RUN, "different policy files under the same settings"),
        (_run(inputs={"policy_config": "other"}), RUN, "different policy_config files under the same settings"),
        (_run(OTHER, {"policy": "other", "policy_config": "other"}), RUN, None),
        (_run(OTHER, {"vlm": "other"}), RUN, "different vlm files under the same settings"),
        (_run(replace(POLICY, action_stride=2), {"policy": "other"}), RUN, "different policy files"),
        (_run(MIMIC[0], {"policy": "other"}), RUN, None),
        (_run(MIMIC[0], {"policy": "other"}), _run(MIMIC[1]), "different policy files"),
        (_run(Planner(plan="rule")), RUN, None),
    ],
)
def test_comparison_needs_the_same_code_simulator_and_inputs(tmp_path, capsys, new, base, reason) -> None:
    for name, success, run in (("new", True, new), ("base", False, base)):
        write_run(tmp_path / name, run, [make_trial(SPOON, i, 16, success=success) for i in range(12)])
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


@pytest.mark.parametrize("role", ["vlm", "sam", "depth", "depth_bank", "policy_base", "policy_stats", "selector"])
def test_no_changed_input_of_a_comparison_is_missed(role) -> None:
    policy = VpVla(ckpt=Path("/a.pt"))
    spec = make_spec(EpisodeSelector(planner=Planner(plan="vlm"), policy=policy, model=Path("/asm.json")))
    other = replace(spec, controller=replace(spec.controller, planner=Planner(plan="vlm", planning_time=1.0)))
    old, new = make_manifest(spec, {role: "1"}), make_manifest(other, {role: "2"})
    assert list(confounds(new, old)) == [f"different {role} files under the same settings"]
    if role in ("policy_base", "policy_stats", "selector"):
        chosen = replace(spec.controller, policy=OTHER, model=Path("/other.json"))
        assert not list(confounds(make_manifest(replace(spec, controller=chosen), {role: "2"}), old))


@pytest.mark.parametrize(
    ("new", "allowed"),
    [
        (_run(), False),
        (_run(instructions="synonyms"), True),
        (_run(instructions="synonyms", execution=Parallel(workers=1), save_videos=False), True),
        (_run(instructions="synonyms", execution=MeasureEnergy()), True),
        (_run(Planner(plan="rule"), instructions="synonyms"), False),
        (_run(replace(POLICY, action_stride=2), instructions="synonyms"), False),
    ],
)
def test_other_instructions_must_be_the_only_change(tmp_path, new, allowed) -> None:
    trials = [make_trial(SPOON, 0, 16), make_trial(SPOON, 0, 16, instruction="set the spoon down on the towel")]
    base, reworded = Run(tmp_path, RUN, trials[:1]), Run(tmp_path, new, trials[1:])
    if allowed:
        assert compare_runs(reworded, base, draws=50).exploratory is None
        return
    with pytest.raises(ValueError, match="different instructions in 1 trials, and not as the only change"):
        compare_runs(reworded, base, draws=50)
    (reason,) = compare_runs(reworded, base, draws=50, exploratory=True).exploratory
    assert "different instructions" in reason


def test_exploratory_option_never_pairs_different_layouts(tmp_path) -> None:
    record = make_trial(SPOON, 0, 1)
    base, other = Run(tmp_path, None, [record]), Run(tmp_path, None, [replace(record, layout_seed=2)])
    with pytest.raises(ValueError, match="Layout seed or mode mismatch"):
        compare_runs(other, base, exploratory=True)
    unproven = compare_runs(base, base, draws=50, exploratory=True)
    line = replace(unproven, p_value=0.0).format_line(significant=True)
    assert "SIGNIFICANT" not in line and "no provenance" in line
