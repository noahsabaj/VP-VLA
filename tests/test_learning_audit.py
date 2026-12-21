"""Verify published cue contrasts and distinguish original and interrupted studies."""

import csv
import json
from pathlib import Path

import pytest

from experiments.ark_memory.cue_replay import COUNT, summarize

ROOT = Path(__file__).resolve().parents[1] / "experiments/learning_results"


def test_published_cue_measurements_are_matched_and_reproducible():
    files = list((ROOT / "cue").glob("*.csv"))
    from experiments.learning_audit import CUE

    assert {f.stem for f in files} == {*CUE, "p1_cue_markov_12m", "p1_cue_ark_12m"}
    observed = {r["name"]: r for r in json.loads((ROOT / "runs.json").read_text())}
    hashes = set()
    source_ids = set()
    for path in files:
        with path.open() as handle:
            rows = list(csv.DictReader(handle))
        record = json.loads(path.with_suffix(".json").read_text())
        if path.stem in CUE:
            last = observed[path.stem]["last"]
            assert record["grad_steps"] == record["grad_steps_at_probe_start"] == last["updates"]
            assert record["checkpoint"] == last["probe"] + ".pt"
        else:
            assert record["grad_steps"] == record["grad_steps_at_probe_start"] + 1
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


def test_placement_controls_are_paired_with_clashing_goals():
    from experiments.ark_memory.placement import ARMS, GOALS, TIMINGS, score_placement

    rows = []
    for i in range(160, 176):
        rows.append(dict(arm="reference", timing="reference", goal="far", index=i, on_far=1, on_near=0))
        for arm in ARMS:
            for timing in TIMINGS:
                for goal in GOALS:
                    far = int(goal == "far" or timing == "early")
                    rows.append(
                        dict(
                            arm=arm,
                            timing=timing,
                            goal=goal,
                            index=i,
                            on_far=far,
                            on_near=1 - far,
                            handoff=25,
                            rise_mm=20 if i == 160 else 45,
                            initial_error_m=0,
                        )
                    )
    result = score_placement(rows)
    assert result["reference_successes"] == 16
    assert result["markov_early"]["lift_at_least_30mm"] == 30
    assert result["markov_early"]["other"] == 16 and result["ark_early"]["both_goals"] == 0
    assert result["ark_refresh"]["both_goals"] == 16 and result["ark_change"]["diff_pp"] == 50
    with pytest.raises(ValueError, match="Incomplete"):
        score_placement(rows[1:])
    with pytest.raises(ValueError, match="Ambiguous"):
        score_placement([*rows[:-1], {**rows[-1], "on_far": 1, "on_near": 1}])
    with pytest.raises(ValueError, match="Mismatched"):
        score_placement([*rows[:-1], {**rows[-1], "handoff": 21}])


def test_rechecks_pair_an_override_to_its_own_native_checkpoint():
    from experiments.ark_memory.rechecks import BLACKOUT, design, summarize

    rows = [
        dict(
            arm=arm,
            layout_seed=seed,
            routing=mode,
            index=i,
            success=int(i == 0 and (mode == "all_linear" or arm == BLACKOUT[0])),
            mean_kv="",
            consecutive_grasp=1,
            src_on_target=0,
            spoon_on_towel=0,
            carrot_on_plate=0,
        )
        for arm, seed, mode in design()
        for i in range(16 if arm in BLACKOUT else 8)
    ]
    result = summarize(rows)
    assert len(rows) == 288 and len(result) == 22
    a = next(r for r in result if r["arm"] == BLACKOUT[1] and r["routing"] == "all_linear")
    assert a["reference"] == BLACKOUT[1] and a["paired"]["rescues"] == 1 and a["paired"]["diff_pp"] == 6.25
    b = next(r for r in result if r["arm"] == BLACKOUT[1] and r["routing"] == "native")
    assert b["reference"] == BLACKOUT[0] and b["paired"]["losses"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([*rows, rows[-1]])


def test_compact_learners_reject_changes_to_evaluation_or_training(tmp_path):
    from experiments.learning_audit import CUE, FAR, LIVE, NEAR, OVERRIDES, compact_analysis

    def save(path, rows):
        with (tmp_path / path).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)

    arms = []
    train = []
    tests = []
    for name in (*LIVE, *CUE):
        tasks = [NEAR, FAR] if name in CUE else ["spoon" if "spoon" in name else "carrot"]
        probe = dict(probe="ordinary", policy_version=6, train_n=1, successes=len(tasks), total=len(tasks) * 2)
        arms.append(
            dict(
                name=name,
                tasks=tasks,
                complete=True,
                changed_version=[],
                training_seed=100,
                eval_seed=16,
                curve=[probe],
                last=probe,
                probe_count=1,
                training_steps=3,
                planner_steps=2,
                assisted_training_successes=1,
                eval_episodes=2,
            )
        )
        train.append(dict(run=name, task=tasks[0], index=0, success=1, steps=3, interventions=2))
        tags = ["ordinary"]
        if name == CUE[1]:
            tags.extend("final_" + m for m in OVERRIDES)
        for t in tags:
            for i in range(len(tasks) * 2):
                tests.append(
                    dict(
                        run=name,
                        task=tasks[i // 2],
                        index=i % 2,
                        probe=t,
                        success=i % 2,
                        policy_version=6,
                        other_plate=0,
                        cue_seen=1,
                    )
                )
    (tmp_path / "runs.json").write_text(json.dumps(arms))
    save("training.csv", train)
    save("evaluation.csv", tests)
    result = compact_analysis(tmp_path)
    assert len(result) == len(LIVE) + len(CUE) + len(OVERRIDES)
    assert result["final_all_linear"]["paired"]["reference"] == "final_learned"
    assert result["offline_matched_carrot"]["paired"]["diff_pp"] == 0
    tests[-1]["policy_version"] = 7
    save("evaluation.csv", tests)
    with pytest.raises(ValueError, match="policy version"):
        compact_analysis(tmp_path)
    train[0]["interventions"] = 0
    save("training.csv", train)
    with pytest.raises(ValueError, match="training record"):
        compact_analysis(tmp_path)


def test_conflicting_requests_must_swap_destinations_on_the_same_layout():
    from types import SimpleNamespace

    from experiments.learning_audit import FAR, NEAR, check_plate_pairs, plate_outcomes

    a, b, c = [0.0, 1.0], [0.2, 0.0], [0.4, 0.0]

    def record(goal, other):
        return SimpleNamespace(layout_truth=dict(source_xy=a, source_yaw=0, target_xy=goal, objects_xy=[a, goal, other]))

    records = {(NEAR, 1): record(b, c), (FAR, 1): record(c, b)}
    check_plate_pairs(records)
    records[FAR, 1].layout_truth["source_yaw"] = 0.05
    with pytest.raises(ValueError, match="different physical"):
        check_plate_pairs(records)
    one = dict(cue_seen=1, success=1, other_plate=0)
    other = dict(cue_seen=1, success=0, other_plate=1)
    assert plate_outcomes({(NEAR, 1): one, (FAR, 1): one})["both_goals"] == 1
    assert plate_outcomes({(NEAR, 1): one, (FAR, 1): other})["same_destination_class"] == 1
    assert plate_outcomes({(NEAR, 1): other, (FAR, 1): other})["both_wrong"] == 1


def test_retarget_control_counts_the_requested_plate_and_keeps_all_layouts():
    from experiments.ark_memory.rechecks import score_retarget

    rows = []
    for i in range(160, 176):
        for goal in ("near", "far"):
            rows.append(
                dict(
                    goal=goal,
                    index=i,
                    steps=50,
                    handoff=22,
                    on_far=int(goal == "far"),
                    on_near=int(goal == "near" and i > 162),
                    rise_mm=42.5,
                    initial_error_m=0.0,
                )
            )
    result = score_retarget(rows)
    assert result["far_correct"] == 16 and result["near_correct"] == result["both_goals"] == 13
    rows[-1]["handoff"] = 21
    with pytest.raises(ValueError, match="Incomplete"):
        score_retarget(rows)


def test_action_probe_anchor_eligibility_and_identity():
    import numpy as np

    from experiments.live_imitation.fixed_actions import COUNT, aggregate, anchors

    starts = np.array([3, 5, 7, 10, 14, 17, 21, 23])
    assert anchors(starts).tolist() == [5, 10, 17, 23]
    with pytest.raises(ValueError, match="complete"):
        anchors(starts[:2])
    rows = [
        dict(
            probe=label,
            cohort=cohort,
            episode=i + base,
            input_sha256=f"{base + i:064x}",
            translation_mm=float(i),
            loss=1,
            grip_errors=0,
        )
        for label in ("a", "b")
        for cohort, base in (("replay", 0), ("archive", 600))
        for i in range(COUNT)
    ]
    assert aggregate(rows)["a"]["replay"]["median_translation_mm"] == 11.5
    with pytest.raises(ValueError, match="Incomplete"):
        aggregate(rows[:-1])
    rows[-1]["input_sha256"] = "z" * 64
    with pytest.raises(ValueError, match="changed"):
        aggregate(rows)


def test_action_probe_freezes_inputs_and_noise():
    import numpy as np
    import torch

    from experiments.live_imitation.fixed_actions import Sample, measure

    class Model:
        def compute_loss(self, x, s, y, m):
            assert x.shape[0] == 32 and m.sum().item() == 160
            return torch.rand(())

        def sample_chunks(self, *args, generator, **options):
            chunk = np.zeros((5, 7))
            chunk[:2, 0] = 0.003
            chunk[:2, 1] = 0.004
            chunk[1, 6] = 1
            return chunk, 0, None

    sample = Sample(
        6,
        np.array([1, 4, 8, 12]),
        np.zeros((4, 3, 160, 160), np.uint8),
        np.zeros((4, 8), np.float32),
        np.zeros((4, 5, 7), np.float32),
    )
    before = torch.random.get_rng_state().clone()
    result = measure(Model(), sample)
    assert result == measure(Model(), sample)
    assert result["translation_mm"] == pytest.approx(5) and result["grip_errors"] == 4
    assert torch.equal(torch.random.get_rng_state(), before)


def test_frozen_change_pairs_by_demo_not_by_row_order():
    from experiments.live_imitation.fixed_actions import translation_change

    rows = [
        dict(episode=i, input_sha256=str(i), translation_mm=i + 1, cohort="archive", probe="start") for i in range(24)
    ]
    comparisons = [{**row, "translation_mm": row["translation_mm"] - 1, "probe": "end"} for row in reversed(rows)]
    out = translation_change(rows + comparisons, "archive", "start", "end")
    assert out["improved"] == 24 and out["interval_mm"] == [-1, -1]
    comparisons[0]["input_sha256"] = "changed"
    with pytest.raises(ValueError, match="Changed matched"):
        translation_change(rows + comparisons, "archive", "start", "end")


def test_single_history_does_not_compare_two_test_goals():
    import numpy as np

    from experiments.ark_memory.single_history import gain, ridge, summary

    train = np.array([[[-1, 0], [1, 0]], [[-2, 3], [2, 3]]], float)
    test = np.array([[-1, 1], [2, 1], [0, 5]], float)
    scores = ridge(train, test)
    assert scores[0] < 0 < scores[1]
    assert scores[0] == pytest.approx(ridge(train, test[:1])[0])
    assert np.allclose(ridge(np.zeros_like(train), test), 0)
    # Two correct choices on layout 0, an always-near decision on layout 1.
    output = np.array([[-1, 1], [-1, -1.0]])
    paths = np.array([[[1, 0], [0, 1]], [[0, 0], [0, 1]]])
    r = summary(output, paths)
    assert (r["both_correct"], r["individual_correct"], r["same_choice"], r["ranked"]) == (1, 3, 1, 1.5)
    assert (r["oracle_execution_both"], r["oracle_execution_successes"]) == (1, 2)
    assert gain(output, np.zeros_like(output))["diff_pp"] == 25.0
    with pytest.raises(ValueError, match="teacher"):
        summary(output, np.ones_like(paths))


def test_recompute_single_history_results_with_disjoint_layouts(tmp_path):
    import numpy as np

    from experiments.ark_memory.single_history import CUE, score
    from vpvla.provenance import file_digest

    ids = np.array([*range(410, 506), *range(600, 632)])
    goals = np.tile(np.array([[0.5, 0.75], [0.5, 0.25]])[None], (128, 1, 1))
    empty = np.zeros_like(goals)
    csv_path = tmp_path / "paths.csv"
    csv_path.write_text(
        "index,goal,near,far\n"
        + "".join(f"{i},{g},{int(g == 'near')},{int(g == 'far')}\n" for i in ids[96:] for g in ("near", "far"))
    )
    inputs = {f"prefix_{i}": "paired" for i in ids[96:]}
    (tmp_path / "paths.json").write_text(json.dumps(dict(inputs=inputs, paths=file_digest(csv_path))))
    for i, model in enumerate(CUE):
        p = tmp_path / f"{model}.npz"
        np.savez(p, indices=ids, single=empty, difference=goals if i else empty, visible=goals, coordinates=goals)
        p.with_suffix(".json").write_text(
            json.dumps(
                dict(
                    features=file_digest(p),
                    inputs=inputs,
                    code="same",
                    recordings="same",
                    grad_steps=12,
                    grad_steps_at_probe_start=12,
                    policy_type="ark" if i else "markov",
                )
            )
        )
    report = score(tmp_path)
    assert report["oracle_both"] == 32
    assert report["arms"][CUE[0]]["single"]["oracle_execution_both"] == 0
    assert report["arms"][CUE[1]]["difference"]["oracle_execution_both"] == 32
    assert report["arms"][CUE[1]]["difference_minus_single"]["diff_pp"] == 50
    csv_path.write_text(csv_path.read_text()[:-3])
    with pytest.raises(ValueError, match="Unexpected physical"):
        score(tmp_path)


def test_single_history_uses_same_frozen_policies_and_records_both_failed_pickups():
    from experiments.learning_audit import CUE

    root = ROOT / "history"
    for arm in CUE:
        readout = json.loads((root / f"{arm}.json").read_text())
        replay = json.loads((ROOT / "cue" / f"{arm}.json").read_text())
        for k in ("grad_steps", "policy_type", "checkpoint", "sha256"):
            assert readout[k] == replay[k]
    with (root / "paths.csv").open() as file:
        paths = list(csv.DictReader(file))
    assert {row["goal"] for row in paths if int(row["index"]) == 607 and float(row["rise_mm"]) < 0} == {"near", "far"}
    failed = [(row["goal"], row["index"]) for row in paths if row["near"] == row["far"] == "0"]
    assert sorted(failed) == [("far", "607"), ("near", "607")]
