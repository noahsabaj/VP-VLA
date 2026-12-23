"""Tests for the paper's scorer: the selector's choice, the paired energy test, and the results ledger."""

from __future__ import annotations

import pytest

from experiments.paper.score_paper import (
    DEFAULT_VERIFIED_JSON,
    _choice_metrics,
    _controller_joules,
    _energy_test,
    _planner_share_pct,
    _run_summary,
    _score_energy_run,
    _sim_joules_per_step,
    score_final_tests,
    score_gap2,
    validate_verified_json,
)
from vpvla.analysis import Run
from vpvla.config import EvalConfig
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


@pytest.mark.parametrize(
    ("name", "depth", "missing_depth"),
    [("ablation_vlmplan_t5_harsh", "harsh", "none"), ("ablation_vlmplan_t5_miss", "none", "target")],
)
def test_t5_planner_baseline_configs_match_the_per_subtask_runs(name: str, depth: str, missing_depth: str) -> None:
    # The base of ablation_per_subtask_t5_*: the same scenes, layouts, noise and planner settings, with no policy.
    cfg = EvalConfig.load(DEFAULT_VERIFIED_JSON.parents[2] / "experiments" / "paper" / "configs" / f"{name}.json")
    cfg.validate()
    assert (cfg.name, cfg.controller, cfg.suite) == (name, "planner", "novel")
    assert (cfg.layouts.mode, cfg.layouts.seed, cfg.layouts.episodes) == ("iid", 18, 48)
    assert (cfg.noise.depth, cfg.noise.rgb, cfg.noise.missing_depth, cfg.noise.seed) == (depth, "none", missing_depth, 0)
    planner = cfg.planner
    assert (planner.task_source, planner.target_source, planner.planner_seed) == ("vlm", "camera", 0)
    assert (planner.planning_time, planner.use_screw_precheck, planner.fast) == (0.75, True, True)
    assert planner.depth_completion == "none"
    assert cfg.gpu == 0 and cfg.selector_path is None and not cfg.escalate_on_failure and not cfg.per_subtask_routing


def test_final_tests_score_the_t5_planner_baseline_when_its_run_is_there(tmp_path) -> None:
    final_dir, base_dir = tmp_path / "final", tmp_path / "base"
    episodes = range(8)
    _write_run(
        final_dir,
        "ablation_per_subtask_t5_harsh",
        [
            {"task": TASK_A, "episode_id": i, "success": i < 6, "controller": {"selector": {"choice": "planner"}}}
            for i in episodes
        ],
    )
    _write_run(
        final_dir, "ablation_vlmplan_t5_harsh", [{"task": TASK_A, "episode_id": i, "success": i < 2} for i in episodes]
    )
    _write_run(base_dir, "vlapl_novel_iid18", [{"task": TASK_A, "episode_id": i, "success": i < 1} for i in episodes])

    out = score_final_tests(final_dir, base_dir, final_dir / "models")

    assert out["runs"]["ablation_vlmplan_t5_harsh"]["success_pct"] == 25.0
    assert out["not_run"] == ["ablation_vlmplan_t5_miss"]
    vs_planner = out["tests"]["per_subtask_harsh_vs_vlmplan_T5"]
    assert (vs_planner["new_pct"], vs_planner["base_pct"], vs_planner["diff_pp"]) == (75.0, 25.0, 50.0)
    assert (vs_planner["up"], vs_planner["down"], vs_planner["units"]) == (4, 0, 8)
    assert vs_planner["p_value"] == pytest.approx(2 / 2**4)
    assert out["tests"]["per_subtask_harsh_vs_vlapl_T5"]["diff_pp"] == 62.5
    # No ASM file in this folder: the offline T5 cell cannot be made, and the report says which file is missing.
    assert "asm_unified_t5.json" in out["missing"] and "T5_harsh" not in out["offline"]


def test_choice_metrics_and_energy_ci(tmp_path) -> None:
    eps = [
        {"task": "ChoiceSpoonOnTowel-v0", "episode_id": 0, "success": True},
        {"task": "ChoiceSpoonOnTowel-v0", "episode_id": 1, "success": False},
        {"task": "ChoiceCarrotOnPlate-v0", "episode_id": 0, "success": True},
        {"task": "ChoiceCarrotOnPlate-v0", "episode_id": 1, "success": True},
        {"task": "ChoiceSpoonOnPlate-v0", "episode_id": 0, "success": True},
        {
            "task": "ChoiceSpoonOnPlate-v0",
            "episode_id": 1,
            "success": False,
            "episode_stats": {"spoon_on_towel": True},
        },
        {"task": "ChoiceCarrotOnTowel-v0", "episode_id": 0, "success": False},
        {"task": "ChoiceCarrotOnTowel-v0", "episode_id": 1, "success": True},
    ]
    d = tmp_path / "choice_run"
    write_manifest(d, RunManifest(run_name="choice_run", config={"controller": "vla"}))
    for ep in eps:
        append_episode(
            d,
            EpisodeRecord(
                episode_key=f"{ep['task']}/e19/{ep['episode_id']}",
                task=ep["task"],
                episode_id=ep["episode_id"],
                layout_seed=19,
                layout_per_episode=True,
                instruction="put object on target",
                success=ep["success"],
                steps=10,
                wall_seconds=1.0,
                episode_stats=ep.get("episode_stats", {}),
            ),
        )
    m = _choice_metrics(Run.load(d))
    assert m == {
        "trained_pct": 75.0,
        "unseen_pct": 50.0,
        "following_score": 50.0,
        "wrong_target_pct": 25.0,
        "wrong_target_count": 1,
    }

    null_run = _write_run(
        tmp_path, "null_ci", [{"task": TASK_A, "episode_id": i, "steps": 10, "joules": 500.0} for i in range(4)]
    )
    e_run = _write_run(
        tmp_path, "e_ci", [{"task": TASK_A, "episode_id": i, "steps": 10, "joules": 2500.0} for i in range(4)]
    )
    scored = _score_energy_run(e_run, null_run, 30.0)
    assert scored["controller_gpu_kj"] == 2.0 and scored["controller_gpu_kj_ci"] == [2.0, 2.0]


def test_energy_and_semantic_audit_reject_silent_substitution(tmp_path):
    from experiments.paper.audit import compare_tree, energy_sensitivity

    path = DEFAULT_VERIFIED_JSON.with_name("energy.csv")
    report = energy_sensitivity(path)
    assert report["original"]["clean"]["saving_pct"] == 68.0
    assert report["additional_idle_subtraction"]["clean"]["saving_pct"] == 67.9
    assert report["additional_idle_subtraction"]["harsh"]["saving_pct"] == 7.5
    broken = tmp_path / "energy.csv"
    broken.write_text("\n".join(path.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="complete"):
        energy_sensitivity(broken)
    with pytest.raises(ValueError, match="clean"):
        compare_tree({"clean": 94.2, "harsh": 82.5}, {"clean": 82.5, "harsh": 94.2})
    with pytest.raises(ValueError, match="reported"):
        compare_tree({"reported": False}, {"reported": 0})
    with pytest.raises(ValueError, match="p_value"):
        compare_tree({"p_value": 1.0e-42}, {"p_value": 1.0e-32})


def test_reject_missing_energy_and_missing_null(tmp_path):
    run = _write_run(tmp_path, "measured", [{"task": TASK_A, "episode_id": 0, "joules": 100}])
    with pytest.raises(ValueError, match="Missing simulator"):
        _controller_joules(run, {})
    run.records[0].gpu_energy_joules = None
    with pytest.raises(ValueError, match="Incomplete"):
        _controller_joules(run, {TASK_A: 10.0})
    null_run = _write_run(tmp_path, "null", [{"task": TASK_A, "episode_id": 0, "joules": 50}])
    with pytest.raises(ValueError, match="Incomplete GPU energy"):
        _score_energy_run(run, null_run, 30.0)


def test_unpaired_followup_is_never_silently_scored(tmp_path):
    _write_run(tmp_path, "ablation_per_subtask_t5_harsh", [{"task": TASK_A, "episode_id": 0}])
    _write_run(tmp_path, "ablation_vlmplan_t5_harsh", [{"task": TASK_A, "episode_id": i} for i in range(2)])
    with pytest.raises(ValueError, match="Unpaired"):
        score_final_tests(tmp_path, tmp_path, tmp_path / "models")


def test_short_runs_are_scored_but_reported_as_missing(tmp_path):
    short = [{"task": TASK_A, "episode_id": i} for i in range(8)]
    names = {
        "g2_mimic0_t1": 400,
        "g2_mimic0_choice": 192,
        "g2_mimicp_t1": 400,
        "g2_mimicp_choice": 192,
        "g2_closed_loop_mimic_asm_t1_harsh": 400,
    }
    for name in names:
        _write_run(tmp_path, name, short)
    out = score_gap2(tmp_path)
    assert out["status"] == "partial" and out["runs"].keys() == names.keys()
    assert out["missing"] == [f"{name}: expected {n} trials" for name, n in names.items()]

    _write_run(tmp_path, "g2_mimic0_iid11", short)
    _write_run(tmp_path, "ablation_escalate_t3_harsh", short)
    _write_run(tmp_path, "ablation_vlmplan_t5_miss", short)
    final = score_final_tests(tmp_path, tmp_path, tmp_path / "models")
    assert final["runs"]["g2_mimic0_iid11"]["episodes"] == 8
    assert {
        "g2_mimic0_iid11: expected 400 trials",
        "ablation_escalate_t3_harsh: expected 240 trials",
        "ablation_vlmplan_t5_miss: expected 384 trials",
    } <= set(final["missing"])
    assert final["not_run"] == ["ablation_vlmplan_t5_harsh"]


def test_halted_mimic_p_arm_has_no_test(tmp_path):
    for name, solved in (("g2_mimic0_t1", 0), ("g2_mimicp_t1", 80)):
        episodes = [
            {"task": t, "episode_id": i, "success": i < solved}
            for t in EvalConfig(name="t1").resolved_tasks()
            for i in range(100)
        ]
        _write_run(tmp_path, name, episodes)
    out = score_gap2(tmp_path)
    assert out["runs"]["g2_mimicp_t1"]["success_pct"] == 80.0
    assert out["tests"] == {}
    assert out["missing"] == ["g2_mimic0_choice", "g2_mimicp_choice", "g2_closed_loop_mimic_asm_t1_harsh"]


def test_demonstration_check_runs_from_any_folder(tmp_path, monkeypatch, capsys):
    from experiments.paper import demonstrations

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["demonstrations"])
    demonstrations.main()
    assert "shared_ids" in capsys.readouterr().out
