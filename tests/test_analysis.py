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
from vpvla.analysis.compare import Run, compare_arms, compare_runs, confounds, offline_asm_eval
from vpvla.analysis.stats import bootstrap_interval, cluster_bootstrap_interval, sign_flip
from vpvla.controllers.selector import fit_two_model
from vpvla.schema import EpisodeRecord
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
CLUTTERED, NEAR = "ClutteredSpoonOnTowel-v0", "CarrotOnNearPlate-v0"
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


# Successes by task and episode, with a gain that differs between the tasks
NEW = {SPOON: "1111111111101111", CARROT: "1101111011010111", NEAR: "0110010010"}
BASE = {SPOON: "0101010010101001", CARROT: "1101011001110111", NEAR: "0100110010"}


def _outcomes(runs: dict[str, str]) -> dict[tuple[str, int], float]:
    return {(task, i): float(ok) for task, successes in runs.items() for i, ok in enumerate(successes)}


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("episode", (42, 42, 11, 2, 0.21428571428571427, 0.07142857142857142, 0.35714285714285715, 0.0224609375)),
        ("index", (30, 10, 7, 0, 0.26666666666666666, 0.13333333333333333, 0.4, 0.015625)),
    ],
)
def test_a_comparison_repeats_the_audited_numbers(unit, expected) -> None:
    """The numbers are those of commit 841b1a2 for the same outcomes."""
    found = compare_arms(_outcomes(NEW), _outcomes(BASE), unit_mode=unit)
    counts = (found.n_episodes, found.n_units, found.units_up, found.units_down)
    assert (*counts, found.diff, found.ci_low, found.ci_high, found.p_value) == pytest.approx(expected, abs=1e-12)


def test_intervals_draw_within_strata_and_weigh_clusters_by_their_size() -> None:
    """The numbers are those of commit 841b1a2. A comparison by index has clusters of one size only."""
    change = np.array([1, 1, 0, 1, 1, 1, 0, 0, -1, 0, 0, 1, -1, 0, 0, 0], dtype=float)
    groups = np.array(list("aaaaaabbbcccdeef"))
    assert bootstrap_interval(change, groups) == pytest.approx((0.0625, 0.4375), abs=1e-12)
    assert cluster_bootstrap_interval(change, groups) == pytest.approx((-4 / 11, 7 / 11), abs=1e-12)


@pytest.mark.parametrize(
    ("options", "verdict"), [([], "[ns]"), (["--alpha", "0.1"], "[SIGNIFICANT]"), (["--alpha", "0.05"], "[ns]")]
)
def test_alpha_decides_what_is_significant(tmp_path, capsys, options, verdict) -> None:
    for name, successes in (("new", 5), ("base", 0)):
        _write_run(tmp_path, name, [(SPOON, i, i < successes) for i in range(8)])
    main(["compare", str(tmp_path / "new"), str(tmp_path / "base"), *options])
    assert capsys.readouterr().out.endswith(f"exact p = 0.0625) {verdict}\n")


def _selector_trials() -> list[tuple[str, int, int | None, bool, list[bool], dict[str, Any]]]:
    """Task, episode, layout seed, the successes of the planner and of two policies, and the planner's first look.

    The two turns of a fixed layout follow each other and look alike.
    """
    rng, trials = np.random.default_rng(305), []
    for task, layout, count in ((SPOON, 27, 20), (CLUTTERED, None, 32), (NEAR, None, 16)):
        for i in range(count):
            if layout or i % 2 == 0:
                planned, turn, reach, score = rng.random() < 0.7, *rng.uniform((0, 0.1, 0), (1.5, 0.4, 1))
                straight, detour = rng.uniform((0.1, 1.0), (0.3, 1.6))
                easy = rng.random() < 0.6
            plan = {"success": planned, "ee_path_length": straight * detour, "ee_straight_length": straight}
            features = {"grasp_turn_rad": turn, "grasp_reach_m": reach, "grasp_sam3_score": score}
            planner = bool(planned and rng.random() < (0.9 if easy else 0.4))
            policies = [bool(rng.random() < 0.8 - 0.4 * turn) for _ in range(2)]
            trials.append((task, i, layout, planner, policies, {"plans": [plan], "features": features}))
    return trials


COLUMNS = [NEAR, CLUTTERED, SPOON]
REACH, TURN = ["plan_ok", "grasp_reach_m"], ["grasp_turn_rad", "grasp_reach_m"]
# By model: its features, the tasks with a column, the weights of both, and the intercept
WITH_TASKS = {
    "planner": (REACH, COLUMNS, [1.91445101, 0.06416360, -0.21542801, 0.16098495, 0.02420246], -0.35890801),
    "vla": (TURN, COLUMNS, [-0.72652561, 0.08374425, 0.38884418, -0.04050332, -0.31762513], -0.11344414),
}
WITHOUT_TASKS = {
    "planner": (REACH, [], [1.87198464, 0.10328158], -0.36989946),
    "vla": (TURN, [], [-0.79668854, 0.07583088], -0.12393699),
}


@pytest.mark.parametrize(("options", "expected"), [([], WITH_TASKS), (["--no-task-columns"], WITHOUT_TASKS)])
def test_a_trained_selector_repeats_the_audited_fit(tmp_path, options, expected) -> None:
    """The numbers are those of commit 841b1a2 for the same trials.

    Another candidate would win with 3 folds instead of 10, or if the two turns of a layout were in different folds.
    """
    pairs = []
    for part, fixed in (("random", False), ("fixed", True)):
        records: dict[str, list[EpisodeRecord]] = {"planner": [], "first": [], "second": []}
        for task, i, layout, planner, policies, look in _selector_trials():
            if (layout is None) == fixed:
                for name, success in zip(records, (planner, *policies), strict=True):
                    controller = {"task_source": "rule", "sessions": [look] if name == "planner" else []}
                    trial = make_trial(task, i, 0, success=success, controller=controller, layout_truth=None)
                    records[name].append(replace(trial, layout_seed=layout, layout_per_episode=not fixed))
        folders = [write_run(tmp_path / f"{part}_{name}", None, found) for name, found in records.items()]
        pairs += ["--pair", ":".join(map(str, folders))]
    candidates = ["plan_ok,plan_path_ratio", "plan_ok,grasp_sam3_score", "plan_ok,grasp_reach_m"]
    out = tmp_path / "asm.json"
    main(["selector", "train", *pairs, "--candidates", *candidates, "--out", str(out), *options])
    made = json.loads(out.read_text())
    assert made["trained_on"]["matched_non_gated"] == 68
    for name, (features, tasks, weights, intercept) in expected.items():
        assert (made[name]["features"], made[name]["tasks"]) == (features, tasks)
        assert [*made[name]["w"], made[name]["b"]] == pytest.approx([*weights, intercept], abs=1e-7)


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
OTHER_STATS = MimicVideo(weights=replace(MIMIC[0].weights, stats=Path("/t")))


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


RELEASED, OWN = MimicVideo(), MIMIC[0]


@pytest.mark.parametrize(
    ("role", "old", "new", "excused"),
    [
        *((role, POLICY, OTHER, False) for role in ("vlm", "sam", "depth", "depth_bank", "policy_base", "selector")),
        *((role, POLICY, OTHER, True) for role in ("policy", "policy_config", "policy_stats")),
        *((role, RELEASED, OWN, True) for role in ("policy", "policy_stats")),
        ("policy_video", RELEASED, OWN, False),
        ("policy", OWN, OTHER_STATS, False),
        ("policy_stats", OWN, OTHER_STATS, True),
        ("policy", OWN, MIMIC[1], False),  # another network config names no file
        ("policy", RELEASED, replace(RELEASED, execute=8), False),
        ("policy_stats", POLICY, RELEASED, True),
    ],
)
def test_no_changed_input_of_a_comparison_is_missed(role, old, new, excused) -> None:
    """Only the setting that names a file excuses other bytes in it."""

    def found(policy: Any, other: Any, *more: str, planning_time: float = 2.0, asm: str = "/asm.json") -> list[str]:
        """What stops a comparison of runs with these policies, when only `role` and `more` have other bytes."""
        runs = []
        for chosen, planner, model, digest in (
            (policy, Planner(plan="vlm"), "/asm.json", "1"),
            (other, Planner(plan="vlm", planning_time=planning_time), asm, "2"),
        ):
            controller = EpisodeSelector(planner=planner, policy=chosen, model=Path(model))
            runs.append(make_manifest(make_spec(controller), dict.fromkeys((role, *more), digest)))
        return list(confounds(*reversed(runs)))

    reason = [f"different {role} files under the same settings"]
    assert found(old, old, planning_time=1.0) == reason
    assert found(old, new) == ([] if excused else reason)
    if role == "selector":
        assert found(old, old, asm="/other.json") == []
    if role == "policy_base":  # the config.yaml of the checkpoint names it
        assert found(old, new, "policy_config") == []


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
