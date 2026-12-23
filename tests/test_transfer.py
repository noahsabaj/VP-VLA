"""Prospective study controls, including checks against outcome and task-ID leakage."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from experiments.common import read_csv, read_jsonl, write_csv, write_immutable, write_json
from experiments.transfer.prepare import configs
from vpvla.analysis import Run, offline_asm_eval
from vpvla.controllers.selector import SuccessModel, TwoModelASM
from vpvla.controllers.support import TrainingSupport, geometric_choice
from vpvla.runner import plan_work_items
from vpvla.schema import EpisodeRecord


def _record() -> EpisodeRecord:
    return EpisodeRecord(
        "toy/e11/0",
        "toy",
        0,
        11,
        True,
        "place spoon on towel",
        False,
        5,
        0.1,
        controller={
            "task_source": "vlm",
            "vlm_plan_feasible": True,
            "vlm_plan": {"feasible": True, "steps": [{"object": "spoon", "target": "towel"}]},
            "plans": [{"success": True, "ee_path_length": 0.2, "ee_straight_length": 0.18}],
            "features": {"grasp_sam3_count": 1, "place_sam3_count": 1, "place_valid_depth_frac": 0.90},
        },
    )


def _model() -> TwoModelASM:
    def success(intercept):
        model = SuccessModel(["plan_ok"], tasks=[])
        model.model.mean, model.model.std, model.model.w = np.zeros(1), np.ones(1), np.zeros(1)
        model.model.b = intercept
        return model

    rec = _record()
    return TwoModelASM(success(-1), success(1), support=TrainingSupport.build([rec.instruction], [rec]))


def test_support_is_training_only_and_no_task_id(tmp_path):
    record = _record()
    data = record.controller
    invalid = replace(record, controller={})
    assert TrainingSupport.build(["a"], [record, invalid]).pairs == {("spoon", "towel")}
    with pytest.raises(ValueError, match="single-step"):
        TrainingSupport.build(["a"], [record, invalid, invalid])
    model = _model()
    loaded = TwoModelASM.load(model.save(tmp_path / "model.json"))
    assert loaded.to_json() == model.to_json()
    exact = loaded.decide(data, "unknown-id", instruction="PLACE, spoon  on towel!")
    assert (exact["choice"], exact["support"]) == ("vla", "wording")
    paraphrase = loaded.decide(data, "another-id", instruction="leave the utensil on the fabric")
    assert (paraphrase["choice"], paraphrase["support"]) == ("vla", "move")
    ambiguous = {**data, "features": {**data["features"], "grasp_sam3_count": 2}}
    longer = {**data, "vlm_plan": {**data["vlm_plan"], "steps": data["vlm_plan"]["steps"] * 2}}
    for other in (ambiguous, longer):
        decision = loaded.decide(other, "toy", instruction="new")
        assert decision == {"support": "none", "choice": "planner", "reason": "geometry"}
        changed = {
            **other,
            "target_depth_missing": True,
            "success": True,
            "failure": "grasp missed",
            "plans": [*other["plans"], {"success": False}],
        }
        assert loaded.decide(changed, "unseen", instruction="new") == decision
    with pytest.raises(ValueError, match="task-free"):
        TwoModelASM(SuccessModel(["plan_ok"]), loaded.vla, support=loaded.support)
    with pytest.raises(ValueError, match="instruction"):
        loaded.decide(data, "toy")


def test_geometric_fallback_uses_measured_depth_and_first_plan():
    data = _record().controller
    assert geometric_choice({**data, "features": {"place_valid_depth_frac": 0.30}}) == "planner"
    assert geometric_choice({**data, "features": {"place_valid_depth_frac": 0.29}}) == "vla"
    assert geometric_choice({**data, "features": {}}) == "vla"
    assert geometric_choice({**data, "vlm_plan_feasible": False}) == "vla"
    assert geometric_choice({**data, "plans": [{"success": False}, {"success": True}]}) == "vla"


def test_offline_support_uses_instruction_without_config_leakage(tmp_path):
    a = _record()
    a.controller["features"]["place_sam3_count"] = 2
    b = replace(a, episode_key="toy/e11/1", episode_id=1, instruction="new")
    model = _model()
    summary = offline_asm_eval(
        Run(tmp_path, None, [a, b]), Run(tmp_path, None, [replace(x, success=True) for x in (a, b)]), model
    )
    assert summary["choices"] == {("toy", 0): "vla", ("toy", 1): "planner"}


def test_frozen_config_schedule():
    schedule = {c.name: c for c in configs(Path("vlapl"), Path("guarded"), Path("rich"))}
    assert len(schedule) == 13
    for name, cfg in schedule.items():
        assert cfg.layouts.seed == 27 and cfg.gpu == 0 and cfg.planner.planning_time == 0.75
        assert cfg.workers == 4  # Every extractor requires this value.
        expected = 256 if name.startswith("t5") and cfg.controller != "selector" else 128
        assert len(plan_work_items(cfg)) == expected
        assert not cfg.measure_energy and not cfg.record_demos and not cfg.save_videos
        assert cfg.policy.action_stride == cfg.policy.sam_refresh_every == 1
    assert schedule["t2_vla"].instruction_set == "synonyms"
    assert not schedule["t5_guarded"].policy.handoff_first_look
    full, atomic = schedule["t5_prompt_episode"], schedule["t5_prompt_atomic"]
    assert full.per_subtask_routing and full.escalate_on_failure
    assert replace(full, name=atomic.name, subtask_prompt="atomic") == atomic


def test_compact_replay_uses_only_frame_zero(tmp_path):
    from experiments.transfer.export import paired
    from experiments.transfer.score import summarize

    record = _record()
    policy = replace(record, success=True)
    rows = paired(_model(), Run(tmp_path, None, [record]), Run(tmp_path, None, [policy]), "toy")
    assert rows[0].outcome("A") == rows[0].outcome("G") == 1
    assert rows[0].outcome("F") == 0
    summary = summarize(rows, clustered=False)
    assert summary["routes"]["G"] == {"to_policy": 1, "rescues": 1, "losses": 0}


def test_score_fails_closed_on_partial_or_misaligned_transfer_trials(tmp_path):
    from experiments.transfer.score import CELLS, Trial, score
    from vpvla.scenes import suite_tasks

    rows = []
    for condition in CELLS:
        tasks = suite_tasks("novel" if condition.startswith("t5") else "simpler")
        for task in tasks:
            for index in range(32):
                # Synthetic fixtures for analysis logic only. Use the same RGB outcome across conditions.
                novel = condition.startswith("t5")
                rows.append(
                    Trial(
                        condition,
                        task,
                        index,
                        int(novel),
                        int(not novel),
                        1,
                        1,
                        0.9,
                        0.1,
                        0.8,
                        "none" if novel else "move",
                    )
                )
    write_csv(tmp_path / "trial.csv", rows)
    assert rows == read_csv(tmp_path / "trial.csv", Trial)
    with pytest.raises(ValueError, match="Missing"):
        score(rows[:-1])
    with pytest.raises(ValueError, match="duplicated"):
        score([*rows, rows[0]])
    with pytest.raises(ValueError, match="Inconsistent"):
        score([replace(rows[0], policy=0), *rows[1:]])
    partial = score([row for row in rows if row.condition == "t1_harsh"])
    assert not partial["primary"] and "t5_harsh" in partial["missing"]
    report = score(rows)
    assert len(report["primary"]) == 4
    assert report["primary"]["t1_harsh_G_vs_F"]["units"] == 32
    assert report["primary"]["t5_harsh_G_vs_A"]["units"] == 256
    assert report["primary"]["t5_harsh_G_vs_A"]["pass"]
    assert not report["primary"]["t5_miss_G_vs_planner"]["pass"]
    assert report["primary"]["t5_miss_G_vs_planner"]["holm_p"] == 1.0


def test_calibration_uses_each_command_prefix_and_never_the_test_label():
    from experiments.transfer.calibration import choose_planner
    from experiments.transfer.score import Trial

    trial = Trial("t5_harsh", "redacted", 0, 1, 0, 1, 1, 0.95, 0.7, 0.8, "none", "Place Spoon!")
    probes = {"place spoon": [1] * 8 + [0] * 8}
    assert not choose_planner(trial, probes, 8)
    assert choose_planner(trial, probes, 16)
    assert not choose_planner(replace(trial, task="other", index=30, planner=0, policy=1), probes, 8)
    assert choose_planner(replace(trial, instruction="unknown"), probes, 8)
    assert not choose_planner(replace(trial, valid_depth=0), probes, 16)
    with pytest.raises(ValueError, match="probe history"):
        choose_planner(trial, probes, 32)


def test_complete_holes_can_be_a_much_simpler_problem():
    from experiments.transfer.depth_check import assigned, check_draws, evaluate
    from experiments.transfer.score import Trial

    summary = evaluate()
    novel = summary["t5"]["miss"]
    assert novel["assigned"]["n"] == novel["simple_switches"] == 146
    assert novel["unassigned"]["simple_switches"] == 0
    assert novel["learned_ok"] - novel["simple_ok"] == 1 and novel["actions_differ"] == 1
    # A sensor-only rule and a task-aware selector are very different on the historical familiar suite.
    familiar = summary["t1"]["harsh"]
    assert familiar["learned_ok"] - familiar["simple_ok"] == 132
    r = replace(_record(), layout_seed=18)
    key = (r.task, r.episode_id)
    trial = Trial("t5_miss", *key, 0, 1, 1, 1, 0.9, 0.2, 0.8, "none")
    r.controller.update(missing_depth="target", target_depth_missing=assigned(key, 18))
    check_draws(Run(Path("."), None, [r]), 18, [trial])
    with pytest.raises(ValueError, match="assignment"):
        check_draws(Run(Path("."), None, [r]), 18, [replace(trial, valid_depth=0.6)])


def test_partial_losses_use_the_same_layout_units_for_both_corrections(tmp_path):
    from experiments.transfer.partial import ELIGIBLE, KEYS, ORDER, PartialTrial, summarize

    rows = []
    for pattern, method in ORDER:
        for task, i in sorted(KEYS):
            eligible = (task, i) in ELIGIBLE
            side = pattern == "side"
            projected = eligible and method == "plane"
            ok = int(not side or projected)
            rows.append(
                PartialTrial(
                    f"target_{pattern}_80_{method}",
                    task,
                    i,
                    ok,
                    0,
                    1,
                    1,
                    0.2 if eligible else 1,
                    0.9,
                    0.5,
                    "none",
                    "move",
                    100 if eligible else 0,
                    80 if eligible else 0,
                    ("right" if side else "scatter") if eligible else "none",
                    int(projected),
                    error_mm=None if i == 1 else (1.0 if ok else 20.0),
                    shift_mm=19.0 if projected else None,
                )
            )
    path = tmp_path / "trials.csv"
    write_csv(path, rows)
    assert read_csv(path, PartialTrial) == rows
    report = summarize(rows, (80,))["80"]
    assert report["matched_error_n"] == 217 and report["same_mask_count"] == 224
    assert report["interaction"]["diff_pp"] == 100 and report["correction_side"]["positive"] == 224
    assert report["cells"]["scatter_raw"]["median_error_mm"] == 1
    assert report["side_routing"]["G"]["switched"] == 224
    assert report["max_visible_pixel_difference"] == 0
    assert report["same_count_successes"]["side_plane"] == report["cells"]["side_plane"]["success"]
    shifted = list(rows)
    index = next(i for i, r in enumerate(shifted) if r.visible)
    shifted[index] = replace(shifted[index], visible=101, removed=81)
    check = summarize(shifted, (80,))["80"]
    assert check["same_mask_count"] == 223 and check["max_visible_pixel_difference"] == 1
    assert check["interaction"] == report["interaction"]
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([*rows, rows[-1]], (80,))
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[:-1], (80,))
    i = next(i for i, r in enumerate(rows) if r.visible)
    rows[i] = replace(rows[i], removed=79)
    with pytest.raises(ValueError, match="Mask violates"):
        summarize(rows, (80,))


def test_extra_view_value_holds_the_number_of_reservations_fixed_within_tasks():
    from experiments.transfer.views import KEYS, allocation, summarize

    e = np.array([True, True, False])
    q = np.array([True, False, False])
    delta = np.array([1, -1, 1])
    observed, lottery, all_views = allocation(e, q, delta, np.array([[0, 1, 2], [0, 0, 1], [2, 2, 2]]))
    assert list(observed) == [1, 2, 0] and list(all_views) == [0, 1, 0]
    np.testing.assert_allclose(lottery, [0, 2 / 3, 0])

    rows = []
    for task, i in sorted(KEYS):
        rows.append(
            dict(
                task=task,
                index=i,
                raw=0,
                policy=1,
                second=i % 2,
                shared=0,
                plane=0,
                feasible=1,
                pregrasp=1,
                points=5,
                shift_m=0.015 if i % 2 else 0.014,
                second_seconds=0.012 if i < 24 else 0,
                second_filled=0,
                shared_seconds=0.025,
                shared_filled=0,
            )
        )
    summary = summarize(rows)
    assert summary["reserved"] == 112 and summary["fallback"] == 0
    assert summary["second"]["targeted"]["acquired"] == 84
    assert summary["second"]["net_vs_never"]["diff_pp"] == 50
    assert summary["second"]["net_vs_random"]["diff_pp"] == 25
    assert summary["second"]["net_vs_all"]["diff_pp"] == 0
    assert summary["shared"]["net_vs_random"]["diff_pp"] == 0
    # Failure to measure a center must choose the RGB-only outcome independent of the oracle label.
    summary = summarize([{**r, "points": 4} for r in rows])
    assert summary["no_look"] == summary["fallback"] == 224 and summary["reserved"] == 0
    with pytest.raises(ValueError, match="complete"):
        summarize(rows[:-1])


def test_shared_camera_extremes_match_all_assignments_on_reserved_trials():
    from itertools import combinations

    from experiments.transfer.views import shared_fault_bounds

    cells = [
        dict(reserve=1, second=1, shared=0, plane=0),
        dict(reserve=1, second=1, shared=0, plane=1),
        dict(reserve=1, second=1, shared=1, plane=0),
        dict(reserve=1, second=0, shared=1, plane=1),
        dict(reserve=0, second=1, shared=0, plane=0),
    ]
    report = shared_fault_bounds(cells)
    assert (report["q_only"], report["s_only"], report["reserved"]) == (2, 1, 4)
    for k, point in enumerate(report["over_plane"]):
        outcomes = [
            sum(r["shared" if i in mask else "second"] - r["plane"] for i, r in enumerate(cells) if r["reserve"])
            for mask in combinations(range(4), k)
        ]
        assert point == {"shared": k, "min": min(outcomes), "max": max(outcomes), "uniform_mean": np.mean(outcomes)}
    assert shared_fault_bounds(cells[-1:])["over_plane"] == [{"shared": 0, "min": 0, "max": 0, "uniform_mean": 0.0}]


def test_frequency_check_keeps_exempt_baskets_and_reweights_each_task():
    from experiments.transfer.depth_check import assigned, fixed_frequency
    from experiments.transfer.score import Trial

    task = "NovelSpongeOnPlate-v0"
    keys = [(task, i) for i in range(100)]
    positives = [k for k in keys if assigned(k, 27)]
    negatives = [k for k in keys if not assigned(k, 27)]
    cohort = [*positives[:7], negatives[0], *(("NovelCarrotInBasket-v0", i) for i in range(8))]
    data = {k: Trial("t5_miss", *k, int(not assigned(k, 27)), 0, 1, 1, 0.1, 0.3, 0.5, "none") for k in cohort}
    assert sum(t.planner for t in data.values()) == 9
    assert fixed_frequency(data, 27)["standardized_pct"]["planner"] == 75
    del data[negatives[0]]
    with pytest.raises(ValueError, match="Empty depth"):
        fixed_frequency(data, 27)


def test_equal_wording_rates_can_hide_changes_on_individual_layouts():
    from experiments.transfer.score import word_pairs

    first = {("task", i): x for i, x in enumerate([0, 1, 0, 1])}
    alternate = {("task", i): x for i, x in enumerate([1, 0, 0, 1])}
    paired = word_pairs(first, alternate)
    assert paired["diff_pp"] == 0 and paired["both"] == 1 and paired["neither"] == 1
    assert paired["gains"] == paired["losses"] == 1
    with pytest.raises(ValueError, match="matched"):
        word_pairs(first, {})


def test_uniform_calibration_counts_are_exact_and_shared_across_test_layouts():
    from collections import Counter
    from itertools import combinations, product

    from experiments.transfer.calibration import allocation_counts, choose_planner
    from experiments.transfer.score import Trial

    history = {"left": [0, 0, 1, 1], "right": [1, 0, 1, 1]}
    rows = [
        Trial("t5_harsh", "t", i, 1, 0, 1, 1, 0.95, 0.6, 0.8, "none", word)
        for i, word in enumerate(("left", "left", "right"))
    ]
    brute = Counter()
    for left, right in product(combinations(history["left"], 2), combinations(history["right"], 2)):
        h = {"left": left, "right": right}
        brute[sum(choose_planner(r, h, 2) for r in rows)] += 1
    assert sum(brute.values()) == 36 and len(brute) > 1
    assert allocation_counts(rows, history, 2) == brute
    assert allocation_counts(rows[:2], history, 2) == {0: 1, 2: 5}


def test_repeated_wording_contrast_is_symmetric_over_both_pairings():
    from itertools import product

    from experiments.transfer.repeat_words import disagreements, paired_summary

    for a, b, c, d in product((0, 1), repeat=4):
        across, within, excess = disagreements(a, b, c, d)
        assert excess == ((a - b) * (c - d) + (a - d) * (c - b)) / 2
        assert (across, within, excess) == disagreements(c, b, a, d) == disagreements(a, d, c, b)
    # A common shift between runs affects both wordings and can give a negative estimate.
    assert disagreements(1, 1, 0, 0) == (0.5, 1.0, -0.5)
    assert disagreements(1, 0, 1, 0) == (1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        disagreements(2, 1, 1, 0)
    rows = {("a", i): v for i, v in enumerate(((1, 0, 1, 0), (0, 1, 1, 0)))}
    r = paired_summary(rows)
    assert r["reversed"] == r["same_switch"] == 1 and r["excess_pp"] == 25


def test_rewording_check_rejects_changed_trials_and_sources(tmp_path, monkeypatch):
    import csv
    import json
    from shutil import copytree

    from experiments.transfer import repeat_words
    from vpvla.provenance import file_digest

    out = tmp_path / "rewording"
    copytree(repeat_words.OUT, out)
    monkeypatch.setattr("sys.argv", ["repeat_words", "--check", "--out", str(out)])
    repeat_words.main()

    # Exchange two layouts of one task. This leaves every published summary unchanged.
    sources = json.loads((out / "sources.json").read_text())
    with (out / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for row in rows:
        groups.setdefault((row["task"], tuple(row[name] for name in repeat_words.NAMES)), row)
    task = next(t for t, v in groups if v == ("0",) * 4 and (t, ("1",) * 4) in groups)
    pair = groups[task, ("0",) * 4], groups[task, ("1",) * 4]
    for name in repeat_words.NAMES:
        pair[0][name], pair[1][name] = "1", "0"
    write_csv(out / "trials.csv", rows)
    with pytest.raises(SystemExit, match="recorded digest"):
        repeat_words.main()
    write_json(out / "sources.json", {**sources, "trials": file_digest(out / "trials.csv")})
    with pytest.raises(SystemExit, match="standard outcomes differ"):
        repeat_words.main()

    (out / "trials.csv").write_bytes((repeat_words.OUT / "trials.csv").read_bytes())
    sources["synonym"]["episodes"] = "other"
    write_json(out / "sources.json", sources)
    with pytest.raises(SystemExit, match="synonym source"):
        repeat_words.main()

    # An export of the released trials restores every file exactly. Any other table gets its own digest.
    sources = json.loads((repeat_words.OUT / "sources.json").read_text())
    with (repeat_words.OUT / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    monkeypatch.setattr(repeat_words, "extract", lambda _: (rows, dict(sources)))
    monkeypatch.setattr("sys.argv", ["repeat_words", "--snapshot", "raw", "--out", str(out)])
    repeat_words.main()
    for path in repeat_words.OUT.iterdir():
        assert (out / path.name).read_bytes() == path.read_bytes()
    rows[0]["synonym_repeat"] = str(1 - int(rows[0]["synonym_repeat"]))
    repeat_words.main()
    assert json.loads((out / "sources.json").read_text())["trials"] == file_digest(out / "trials.csv")


def test_holm_adjustment_covers_any_family_and_keeps_the_input_order():
    from experiments.common import holm_adjusted
    from vpvla.analysis import holm

    assert holm_adjusted([0.01, 0.02, 0.03]) == pytest.approx([0.03, 0.04, 0.04])
    assert holm_adjusted([0.03, 0.01, 0.02]) == pytest.approx([0.04, 0.03, 0.04])
    assert holm_adjusted([0.02, 0.02, 0.9]) == pytest.approx([0.06, 0.06, 0.9])
    assert holm_adjusted([0.6, 0.7]) == [1.0, 1.0]
    rng = np.random.default_rng(0)
    for n in (1, 2, 4) * 50:
        ps = (rng.random(n) ** 3).tolist()
        assert [p < 0.05 for p in holm_adjusted(ps)] == holm(ps)


def test_shared_paired_summaries_weight_trials_and_resample_within_tasks():
    from experiments.common import leave_one_task_out, paired_effect

    assert leave_one_task_out({("a", 0): 1, ("a", 1): 0, ("b", 0): -1, ("c", 0): 0}) == [-50.0, 33.333]
    constant = paired_effect([1, 1, 0, 0, 0], ["a", "a", "b", "b", "b"])
    assert constant == {"diff_pp": 40.0, "ci_pp": [40.0, 40.0]}


def test_shuffle_exact_counts_and_forced_deferrals():
    from collections import Counter
    from itertools import combinations

    from experiments.transfer.calibration import _shuffled_gains, targeting
    from experiments.transfer.score import Trial

    deltas = [-1, -1, 0, 1, 1, 1]
    for k in range(len(deltas) + 1):
        assert _shuffled_gains(deltas, k) == Counter(sum(xs) for xs in combinations(deltas, k))
    assert _shuffled_gains([], 0) == Counter({0: 1})
    with pytest.raises(ValueError, match="switch count"):
        _shuffled_gains([1], 2)
    # A and B have one switch each, with only the first of two A layouts benefiting.
    # A separate failed pregrasp is forced to the policy even when that costs a win.
    a = Trial("t5_harsh", "t", 0, 0, 1, 1, 1, 0.99, 0.10, 0.85, "none", "A!")
    rows = [
        a,
        replace(a, index=1, instruction="a", planner=1, policy=0, p_planner=0.99),
        replace(a, index=2, pregrasp=0, planner=1, policy=0, p_planner=0.99),
        replace(a, index=3, instruction="B"),
        replace(a, index=4, instruction="C", valid_depth=0),
    ]
    history = {k: [0, 1] for k in "abc"}
    stats = targeting(rows, history, 2)
    assert stats["extra_switches"] == 2
    assert stats["G_successes"] == 2
    assert stats["successes"] == 4
    assert stats["best_fixed_after_F"] == 3
    assert stats["shuffled"]["mean_successes"] == 3
    assert stats["shuffled"]["central_95_counts"] == [2, 4]
    assert stats["per_request"]["a"]["eligible"] == 2
    assert stats["per_request"]["c"]["eligible"] == 0
    with pytest.raises(ValueError, match="matching"):
        targeting([replace(a, support="move")], history, 2)
    with pytest.raises(ValueError, match="distinct"):
        targeting([*rows, a], history, 2)


def test_first_look_recomputes_scores_and_support_without_reading_outcomes():
    from experiments.transfer.first_look import capture, verify_one
    from experiments.transfer.score import Trial

    record = _record()
    selector = _model()
    selector.planner.features = ["plan_path_ratio"]
    selector.planner.model.w[:] = 0.35
    a = selector.decide(record.controller, "toy", instruction="Lay down the spoon")
    row = Trial("t2_harsh", "toy", 0, 0, 1, 1, 1, 0.90, a["p_planner"], a["p_vla"], a["support"], "Lay down the spoon")
    view = capture(row, record.controller)
    model = selector.to_json()
    assert row.support == "move" and view.plan_path_ratio == pytest.approx(10 / 9)
    verify_one(row, view, model)
    verify_one(replace(row, planner=1, policy=0), view, model)
    verify_one(replace(row, instruction=record.instruction, support="wording"), view, model)
    with pytest.raises(ValueError, match="support"):
        verify_one(row, replace(view, source_instances=2), model)
    with pytest.raises(ValueError, match="scores"):
        verify_one(row, replace(view, plan_path_ratio=1.0), model)
    with pytest.raises(ValueError, match="Misaligned"):
        verify_one(row, replace(view, index=4), model)
    with pytest.raises(ValueError, match="Invalid"):
        verify_one(row, replace(view, grasp_turn_rad=float("nan")), model)
    rejected = replace(row, feasible=0, p_planner=0, p_policy=0, support="none")
    verify_one(rejected, replace(view, steps=0, source="", destination=""), model)
    with pytest.raises(ValueError, match="language decision"):
        capture(rejected, record.controller)


def test_execution_log_reconciles_the_nonduplicated_outcomes():
    import csv
    import json

    from experiments.transfer.profile import DATA, OUT, check_outcomes, summarize

    with (OUT / "calls.csv").open() as file:
        records = list(csv.DictReader(file))
    references = json.loads((DATA / "provenance.json").read_text())["runs"]
    check_outcomes(records)
    profile = summarize(records, references)
    assert len(records) == 2176
    assert profile["t5_guarded"]["controller_choices"] == {"planner": 124, "vla": 4}
    assert sum(item["success_with_error"] for item in profile.values()) == 18
    with pytest.raises(ValueError, match="outcomes"):
        check_outcomes(records[:-1])
    with pytest.raises(ValueError, match="time"):
        summarize([{**records[0], "sam_seconds": "nan"}, *records[1:]], references)


def test_shared_writers_reproduce_the_committed_files(tmp_path):
    import csv
    import json

    from experiments.depth_audit.transfer import SensorTrial
    from experiments.transfer.first_look import FirstLook
    from experiments.transfer.partial import PartialTrial
    from experiments.transfer.score import OnlineTrial, Trial

    root = Path(__file__).resolve().parents[1]
    released = root / "paper/data/transfer"
    diagnostics = root / "experiments/transfer/diagnostics"
    copy = tmp_path / "copy"
    for path, record_type in (
        (released / "paired.csv", Trial),
        (released / "first_look.csv", FirstLook),
        (released / "online.csv", OnlineTrial),
        (diagnostics / "partial/trials.csv", PartialTrial),
        (root / "experiments/depth_audit/stress/trials.csv", SensorTrial),
    ):
        write_csv(copy, read_csv(path, record_type))
        assert copy.read_bytes() == path.read_bytes()
    with (diagnostics / "second_view/trials.csv").open(newline="") as stream:
        write_csv(copy, list(csv.DictReader(stream)))
    assert copy.read_bytes() == (diagnostics / "second_view/trials.csv").read_bytes()
    write_json(copy, json.loads((released / "summary.json").read_text()))
    assert copy.read_bytes() == (released / "summary.json").read_bytes()


def test_shared_readers_reject_unexpected_input(tmp_path):
    from experiments.transfer.score import OnlineTrial

    path = tmp_path / "online.csv"
    row = dict(task="a", index=1, guard=1, chose_planner=0, episode_prompt=1, atomic_prompt=0)
    write_csv(path, [{**row, "episode_segments": 2, "atomic_segments": 0}])
    assert read_csv(path, OnlineTrial) == [OnlineTrial("a", 1, 1, 0, 1, 0, 2, 0)]
    write_csv(path, [{**row, "episode_segments": "", "atomic_segments": 0}])
    with pytest.raises(ValueError, match="invalid literal"):
        read_csv(path, OnlineTrial)
    write_csv(path, [row])
    with pytest.raises(ValueError, match="Unexpected columns"):
        read_csv(path, OnlineTrial)
    with pytest.raises(ValueError, match="JSON compliant"):
        write_json(tmp_path / "bad.json", {"x": float("nan")})

    frozen = tmp_path / "configs/run.json"
    write_immutable(frozen, {"seed": 1})
    write_immutable(frozen, {"seed": 1})
    with pytest.raises(FileExistsError, match="Study inputs changed"):
        write_immutable(frozen, {"seed": 2})
    assert frozen.read_text() == '{\n  "seed": 1\n}\n'

    log = tmp_path / "curve.jsonl"
    assert read_jsonl(log, allow_missing=True) == []
    with pytest.raises(FileNotFoundError):
        read_jsonl(log)
    log.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert read_jsonl(log) == [{"a": 1}, {"a": 2}]
