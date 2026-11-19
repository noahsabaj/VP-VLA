"""Tests for vpvla v2 foundation: scenes, noise, instructions, config, schema, and timing."""

from __future__ import annotations

import json

import numpy as np
import pytest

from vpvla.config import AgentConfig, EvalConfig, LayoutConfig, MachineConfig, NoiseConfig, PlannerConfig, PolicyConfig
from vpvla.scenes import (
    CUSTOM_TASKS,
    INSTRUCTION_SETS,
    SUITES,
    TASKS,
    DepthNoise,
    RGBNoise,
    draw_bridge_layouts,
    fixed_layout_group,
    fixed_layouts,
    get_task,
    instruction_for,
    random_layout,
    subtask_instruction,
    suite_tasks,
    sweep_level,
)
from vpvla.scenes.specs import CAMERA_XY, NEARER_BY, SIZES, apart
from vpvla.schema import (
    EpisodeRecord,
    RunManifest,
    append_episode,
    completed_episode_ids,
    load_episodes,
    make_episode_key,
    read_manifest,
    write_manifest,
)
from vpvla.sim.timing import ModelMeter


def test_task_registry_completeness() -> None:
    assert len(TASKS) == 21
    assert len(suite_tasks("simpler")) == 4
    assert len(suite_tasks("harder")) == 5
    assert len(suite_tasks("novel")) == 8
    assert len(suite_tasks("choice")) == 4
    assert len(CUSTOM_TASKS) == 17
    assert sum(len(v) for v in SUITES.values()) == len(TASKS)

    eggplant = get_task("PutEggplantInBasketScene-v0")
    assert eggplant.scene_type == "sink"
    assert eggplant.robot == "widowx_sink_camera_setup"
    assert eggplant.overlay == "bridge_sink.png"

    three = get_task("NovelThreeStep-v0")
    assert three.default_steps == 360
    assert not three.has_fixed_layouts
    assert three.kind == "long"

    two_step = get_task("TwoStepSpoonAndCarrot-v0")
    assert two_step.default_steps == 240
    assert two_step.fixed_episodes == 96


def test_harder_fixed_and_random_layouts() -> None:
    for name in suite_tasks("harder"):
        xys, quats = fixed_layouts(name)
        spec = get_task(name)
        assert len(xys) * len(quats) == spec.fixed_episodes
        assert fixed_layout_group(name, 0) == 0
        assert fixed_layout_group(name, 2) == 1

        xy1, q1 = random_layout(name, 17, 5)
        xy2, q2 = random_layout(name, 17, 5)
        np.testing.assert_allclose(xy1, xy2)
        np.testing.assert_allclose(q1, q2)
        assert xy1.shape == (len(spec.objects), 2)
        assert q1.shape == (len(spec.objects), 4)

    # Kitchen tasks share identical object positions (reordered per task)
    sp_xy, _ = random_layout("ClutteredSpoonOnTowel-v0", 17, 3)
    ca_xy, _ = random_layout("ClutteredCarrotOnPlate-v0", 17, 3)
    np.testing.assert_allclose(ca_xy[0], sp_xy[2])
    np.testing.assert_allclose(ca_xy[1], sp_xy[3])

    # Two-plates near/far swap plates and keep near plate closer to camera
    near_xy, _ = random_layout("CarrotOnNearPlate-v0", 17, 4)
    far_xy, _ = random_layout("CarrotOnFarPlate-v0", 17, 4)
    np.testing.assert_allclose(near_xy[1], far_xy[2])
    np.testing.assert_allclose(near_xy[2], far_xy[1])
    assert np.linalg.norm(near_xy[2] - CAMERA_XY) - np.linalg.norm(near_xy[1] - CAMERA_XY) >= 0.01


def test_choice_and_novel_random_layouts() -> None:
    # Choice scenes share exact kitchen layout at same seed/episode
    kit_xy, _ = random_layout("ClutteredSpoonOnTowel-v0", 19, 7)
    ch_xy, _ = random_layout("ChoiceSpoonOnPlate-v0", 19, 7)
    np.testing.assert_allclose(ch_xy[0], kit_xy[0])  # spoon
    np.testing.assert_allclose(ch_xy[1], kit_xy[3])  # plate

    for name in suite_tasks("novel"):
        spec = get_task(name)
        xy, q = random_layout(name, 18, 2)
        assert xy.shape == (len(spec.objects), 2)
        assert q.shape == (len(spec.objects), 4)
        if spec.scene_type == "table":
            yaws = np.zeros(len(spec.objects))
            assert apart(spec.objects, xy, yaws, gap=-0.05, sizes=SIZES)

    c_xy, _ = random_layout("NovelCarrotByTowelOnPlate-v0", 18, 9)
    assert np.linalg.norm(c_xy[2] - c_xy[3]) - np.linalg.norm(c_xy[0] - c_xy[3]) >= NEARER_BY


def test_draw_bridge_layouts_preserves_fixed_target() -> None:
    xy_configs = [np.array([[-0.1, 0.2], [-0.125, 0.025]]), np.array([[-0.11, 0.21], [-0.125, 0.025]])]
    quat_configs = [np.array([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=float)]
    new_xy, new_q = draw_bridge_layouts(xy_configs, quat_configs, np.random.default_rng(1), 4, 2)
    assert len(new_xy) == 4
    assert len(new_q) == 2
    for pair in new_xy:
        np.testing.assert_allclose(pair[1], [-0.125, 0.025])


def test_instructions_and_noise_determinism() -> None:
    for s in INSTRUCTION_SETS:
        assert instruction_for(s, "PutSpoonOnTableClothInScene-v0") is not None
    assert instruction_for("default", "PutSpoonOnTableClothInScene-v0") is None
    assert instruction_for("blank", "PutCarrotOnPlateInScene-v0") == ""
    assert subtask_instruction("orig", ["sub 1"], 0, from_vlm=True) == "sub 1"
    assert subtask_instruction("orig", ["sub 1"], 0, from_vlm=False) == "orig"

    dn1, dn2 = DepthNoise("harsh", seed=0), DepthNoise("harsh", seed=0)
    dn1.new_episode("PutSpoonOnTableClothInScene-v0/e16/0")
    dn2.new_episode("PutSpoonOnTableClothInScene-v0/e16/0")
    np.testing.assert_allclose(dn1.pose_error, dn2.pose_error)
    assert np.allclose(dn1.pose_error[:3, :3] @ dn1.pose_error[:3, :3].T, np.eye(3), atol=1e-12)
    depth = np.full((16, 16), 0.7, dtype=np.float64)
    np.testing.assert_allclose(dn1.apply(depth), dn2.apply(depth))
    assert sweep_level(0.5) in DepthNoise.LEVELS

    rn1, rn2 = RGBNoise("realistic", seed=0), RGBNoise("realistic", seed=0)
    rn1.new_episode("ep/0")
    rn2.new_episode("ep/0")
    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    np.testing.assert_array_equal(rn1.apply(img), rn2.apply(img))


def test_eval_config_validation_and_serialization(tmp_path) -> None:
    cfg = EvalConfig(
        name="demo_run",
        controller="planner",
        suite="novel",
        layouts=LayoutConfig.parse("iid18", episodes=12),
        noise=NoiseConfig(depth="harsh", rgb="same", seed=0),
        planner=PlannerConfig(task_source="vlm"),
    )
    cfg.validate()
    assert cfg.noise.resolved_rgb == "harsh"
    assert cfg.needs_planner_sam()
    assert cfg.needs_planner_vlm()
    assert not cfg.needs_policy_server()

    p = tmp_path / "run.json"
    p.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")
    loaded = EvalConfig.load(p)
    assert loaded.to_dict() == cfg.to_dict()

    # Invalid combos fail up front
    with pytest.raises(ValueError, match="requires iidN"):
        EvalConfig(name="bad", suite="novel", layouts=LayoutConfig.parse("paper")).validate()
    with pytest.raises(ValueError, match="selector_path"):
        EvalConfig(name="bad", controller="selector").validate()
    with pytest.raises(ValueError, match="takeover_steps"):
        EvalConfig(name="bad", controller="takeover").validate()
    with pytest.raises(ValueError, match=r"agent\.relay"):
        EvalConfig(name="bad", controller="agent", agent=AgentConfig(model_mode="relay", relay=None)).validate()
    with pytest.raises(ValueError, match="mimic"):
        EvalConfig(
            name="bad",
            controller="vla",
            policy=PolicyConfig(kind="mimic", action_instruction="subtask"),
        ).validate()


def test_machine_config_resolution(tmp_path) -> None:
    cfg_file = tmp_path / "machine.json"
    cfg_file.write_text(
        json.dumps({"conda_envs_root": "/opt/conda/envs", "runs_dir": "/data/runs", "off_limits_gpus": [2, 3]}),
        encoding="utf-8",
    )
    m = MachineConfig.resolve(config_file=cfg_file, env={"SIMPLER_PYTHON": "/custom/simpler/python"})
    assert m.simpler_python == "/custom/simpler/python"
    assert m.starvla_python.replace("\\", "/") == "/opt/conda/envs/starVLA/bin/python"
    assert m.runs_dir == "/data/runs"
    assert m.off_limits_gpus == [2, 3]


def test_schema_manifest_episodes_and_resume(tmp_path) -> None:
    run_dir = tmp_path / "my_run"
    manifest = RunManifest(run_name="my_run", config={"controller": "planner"}, git_commit="abc1234")
    write_manifest(run_dir, manifest)
    assert read_manifest(run_dir).run_name == "my_run"

    rec0 = EpisodeRecord(
        episode_key=make_episode_key("PutSpoonOnTableClothInScene-v0", 16, True, 0),
        task="PutSpoonOnTableClothInScene-v0",
        episode_id=0,
        layout_seed=16,
        layout_per_episode=True,
        instruction="put the spoon on the towel",
        success=True,
        steps=42,
        wall_seconds=1.5,
        controller={"mode": "planner", "failure": None},
    )
    append_episode(run_dir, rec0)
    assert completed_episode_ids(run_dir) == {("PutSpoonOnTableClothInScene-v0", 0)}
    assert load_episodes(run_dir)[0].success is True

    # Duplicate episode detection
    append_episode(run_dir, rec0)
    with pytest.raises(ValueError, match="duplicate record"):
        load_episodes(run_dir)


def test_model_meter() -> None:
    meter = ModelMeter()
    with meter.call("sam"):
        pass
    with meter.controller():
        pass
    snap = meter.snapshot()
    assert snap["sam"]["calls"] == 1
    assert meter.controller_seconds >= 0.0
    meter.reset()
    assert meter.snapshot() == {}
