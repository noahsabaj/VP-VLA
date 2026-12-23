"""Time alignment is defined by the control clock, independent of when inference was requested."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vpvla.__main__ import _eval_config, build_parser
from vpvla.config import EvalConfig, PolicyConfig
from vpvla.controllers.vpvla_policy import AdaptiveEnsembler, AlignedEnsembler, VpvlaPolicyController


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_aligned_single_step_is_numerically_identical_to_original(dtype):
    original = AdaptiveEnsembler(7, 0.1)
    aligned = AlignedEnsembler(7, 0.1)
    rng = np.random.default_rng(142)
    for step in range(1, 251):
        chunk = rng.normal(0, 0.1, (16, 7)).astype(dtype)
        chunk[:, 6] = rng.integers(0, 2, len(chunk))
        expected = original.ensemble_action(chunk)
        np.testing.assert_array_equal(aligned.predict(step, chunk, 1)[0], expected)
    aligned.reset()
    np.testing.assert_array_equal(aligned.predict(1, chunk, 1)[0], chunk[0])


def test_clock_alignment_survives_early_replans_and_skips_old_rows():
    x = np.tile(np.arange(7)[:, None], (1, 7)).astype(float)
    ens = AlignedEnsembler(7, 0)
    ens.predict(1, x, 3)
    ens.predict(3, x + 10, 3)  # a gripper change forced a new query after two steps
    result = ens.predict(6, x + 20, 3)
    # t=6 uses offsets 5,3,0. At t=8 the first chunk no longer predicts an action.
    np.testing.assert_allclose(result[:, 0], [(5 + 13 + 20) / 3, (6 + 14 + 21) / 3, (15 + 22) / 2])
    with pytest.raises(ValueError, match="increasing"):
        ens.predict(6, x, 2)
    grip = AlignedEnsembler(7, 0, gripper_only=True)
    grip.predict(1, x, 2)
    update = grip.predict(3, x + 10, 2)
    np.testing.assert_array_equal(update[:, :6], x[:2, :6] + 10)
    np.testing.assert_array_equal(update[:, 6], [6, 7])


def test_queue_flushes_only_once_per_closed_transition_and_logs_late_openings():
    controller = VpvlaPolicyController(
        "unused", policy_rpc=object(), action_norm_stats={}, action_stride=2, action_aggregation="direct"
    )
    obs = SimpleNamespace(instruction="pick", rgb=np.zeros((32, 32, 3), np.uint8))
    controller.reset("test", obs.instruction)
    actions = np.zeros((7, 7))
    actions[:, 0] = np.arange(7)
    actions[2:, 6] = 1
    controller._call_policy = lambda *_: actions
    executed = [controller.step(obs) for _ in range(5)]
    np.testing.assert_array_equal([x.world_vector[0] for x in executed], [0, 0, 1, 0, 1])
    report = controller.finish_episode(False, {})
    assert report["command_changes"] == [(1, "CLOSED")]
    assert report["closed_queries"] == report["later_open"] == 2
    assert report["policy_queries"] == 3
    controller.reset("next", "pick")
    assert controller.finish_episode(False, {})["command_changes"] == []


def test_explicit_aggregation_roundtrip_leaves_old_configuration_unchanged():
    assert "action_aggregation" not in EvalConfig(name="original").to_dict()["policy"]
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


def test_seven_matched_controls_score_traces_and_resample_whole_layouts():
    from experiments.paper.chunk_control import CELLS, KEYS, config, summarize

    rows = []
    for arm, (stride, cadence, mode) in CELLS.items():
        cfg = config(arm, "frozen")
        assert cfg.policy.action_aggregation == mode and cfg.layouts.seed == 35
        assert cfg.layouts.episodes == 8 and cfg.workers == 4
        for task, i in sorted(KEYS):
            released = arm != "two_direct" and i > 1
            rows.append(
                dict(
                    arm=arm,
                    task=task,
                    index=i,
                    success=int(released),
                    grasp=1,
                    changes="11|24" if released else "14",
                    policy_calls=120 // stride,
                    sam_calls=120 // stride // cadence,
                    closed_queries=10,
                    later_open=4,
                    seconds=45.0,
                )
            )
    report = summarize(rows)
    assert report["arms"]["two_direct"]["grasp_without_reopen"] == 32
    assert report["arms"]["two_gripper"]["grasp_without_reopen"] == 8
    assert report["arms"]["one_direct"]["reopened"] == 24
    assert report["comparisons"]["two_aligned_vs_two_direct"]["units"] == 8
    assert report["comparisons"]["two_gripper_vs_two_direct"]["episodes_won"] == 24
    with pytest.raises(ValueError, match="Invalid"):
        summarize([{**rows[0], "changes": "33|32"}, *rows[1:]])
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[1:])
    with pytest.raises(ValueError, match="cadence"):
        summarize([{**rows[0], "sam_calls": 1}, *rows[1:]])


def test_chunk_confirmation_uses_both_order_blocks_and_paired_time_samples():
    from experiments.paper.chunk_control import schedule, summarize
    from vpvla.runner import plan_work_items

    rows = []
    sequence = []
    for block, arm, cfg in schedule("frozen", confirmation=True):
        sequence.append(cfg.name)
        assert cfg.layouts.seed == 37 and cfg.policy.action_aggregation == "aligned"
        assert cfg.episode_range == (8 * block, 8 * (block + 1))
        for task, i in plan_work_items(cfg):
            k = cfg.policy.action_stride
            rows.append(
                dict(
                    arm=arm,
                    task=task,
                    index=i,
                    success=1,
                    grasp=1,
                    changes="10|30",
                    policy_calls=120 // k,
                    sam_calls=120 // k,
                    closed_queries=10,
                    later_open=2,
                    seconds=(50 + i) / k,
                )
            )
    assert sequence == ["confirm_0_one", "confirm_0_two", "confirm_1_two", "confirm_1_one"]
    report = summarize(rows, confirmation=True)
    assert report["two_vs_one"]["passed_screen"] and report["two_vs_one"]["units"] == 16
    assert report["two_vs_one"]["speed_ratio_ci"] == [2, 2]
    assert report["blocks"][1]["one_aligned"]["mean_episode_s"] == 61.5
    next(r for r in rows if r["arm"] == "two_aligned")["success"] = 0
    report = summarize(rows, True)
    assert not report["two_vs_one"]["passed_screen"]
    assert report["two_vs_one"]["episodes_lost"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows[1:], True)


def test_chunk_export_accepts_only_one_clean_matched_study(tmp_path, monkeypatch):
    from experiments.paper import chunk_control
    from vpvla.runner import plan_work_items
    from vpvla.schema import EpisodeRecord, RunManifest, append_episode, read_manifest, write_manifest

    origin = json.loads((Path(chunk_control.__file__).parents[2] / "paper/data/transfer/provenance.json").read_text())[
        "sha256"
    ]
    raw, out = tmp_path / "raw", tmp_path / "out"
    for _, _, cfg in chunk_control.schedule("ckpt.pt", confirmation=True):
        stamp = {
            "dirty": False,
            "commit": "abc1234",
            "source_sha256": "code",
            "simulator": {"dirty": False, "commit": "def5678", "source_sha256": "sim"},
            "inputs": {k: {"sha256": origin[k]} for k in ("checkpoint", "config.yaml", "dataset_statistics.json")},
        }
        write_manifest(raw / cfg.name, RunManifest(cfg.name, cfg.to_dict(), "abc1234", provenance=stamp))
        policy = cfg.policy
        calls = 120 // policy.action_stride
        for task, i in plan_work_items(cfg):
            append_episode(
                raw / cfg.name,
                EpisodeRecord(
                    f"{task}/e37/{i}",
                    task,
                    i,
                    37,
                    True,
                    "place",
                    True,
                    120,
                    50.0 / policy.action_stride,
                    model_calls={"vla": {"calls": calls}},
                    episode_stats={"is_src_obj_grasped": True},
                    layout_truth={"source_xy": [0, i]},
                    controller={
                        "action_stride": policy.action_stride,
                        "sam_refresh_every": policy.sam_refresh_every,
                        "action_aggregation": policy.action_aggregation,
                        "command_changes": [[10, "CLOSED"], [30, "OPEN"]],
                        "policy_queries": calls,
                        "sam_queries": calls,
                        "closed_queries": 10,
                        "later_open": 2,
                    },
                ),
            )

    def run(*args):
        monkeypatch.setattr("sys.argv", ["chunk_control", "--confirmation", "--out", str(out), *map(str, args)])
        chunk_control.main()

    run("--raw", raw)
    run("--check")
    assert json.loads((out / "summary.json").read_text())["two_vs_one"]["speed_ratio"] == 2
    assert json.loads((out / "sources.json").read_text())["commit"] == "abc1234"

    # The checkpoint hash is compared with the published model on the first arm of the schedule.
    folder = raw / "confirm_0_one"

    def changed_manifest(edit, message):
        original = (folder / "run.json").read_text()
        manifest = read_manifest(folder)
        edit(manifest)
        write_manifest(folder, manifest)
        with pytest.raises(ValueError, match=message):
            run("--raw", raw)
        (folder / "run.json").write_text(original)

    def another_commit(manifest):
        manifest.git_commit = manifest.provenance["commit"] = "fff9999"

    changed_manifest(another_commit, "Mixed revisions")
    changed_manifest(lambda m: m.provenance["inputs"]["checkpoint"].update(sha256="other"), "Changed action model")
    changed_manifest(lambda m: m.provenance.update(dirty=None), "source revision")
    changed_manifest(lambda m: m.provenance["simulator"].update(dirty=None), "source revision")
    changed_manifest(lambda m: m.config["layouts"].update(seed=35), "layouts")

    episodes = folder / "episodes.jsonl"
    rows = [json.loads(line) for line in episodes.read_text().splitlines()]
    rows[0]["layout_seed"] = 35
    episodes.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="measured iid37 layouts"):
        run("--raw", raw)
