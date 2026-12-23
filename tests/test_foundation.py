"""Tests for vpvla v2 foundation: scenes, noise, instructions, config, schema, and timing."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vpvla.config import (
    DEFAULT_VPVLA_CKPT,
    REPO_ROOT,
    EvalConfig,
    LayoutConfig,
    MachineConfig,
    NoiseConfig,
    PlannerConfig,
    PolicyConfig,
    _load_structured_file,
    checkpoint_sidecar,
)
from vpvla.files import atomic_write
from vpvla.scenes import (
    CONTROL_SETS,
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
from vpvla.scenes.instructions import SIMPLER_TASKS
from vpvla.scenes.specs import CAMERA_XY, NEARER_BY, SIZES, apart
from vpvla.schema import (
    EpisodeRecord,
    RunManifest,
    append_episode,
    load_episodes,
    make_episode_key,
    read_manifest,
    task_from_episode_key,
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


def test_instruction_sets_follow_the_registry_order() -> None:
    assert SIMPLER_TASKS == (
        "PutSpoonOnTableClothInScene-v0",
        "PutCarrotOnPlateInScene-v0",
        "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
        "PutEggplantInBasketScene-v0",
    )
    assert all(len(texts) == len(SIMPLER_TASKS) for texts in (*INSTRUCTION_SETS.values(), *CONTROL_SETS.values()))
    assert instruction_for("wrong", "PutSpoonOnTableClothInScene-v0") == "put carrot on plate"
    assert instruction_for("wrong", "PutEggplantInBasketScene-v0") == "stack the green block on the yellow block"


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
    with pytest.raises(ValueError, match="action_instruction"):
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
    # An empty variable means unset, so the file still protects its GPUs.
    assert MachineConfig.resolve(cfg_file, env={"OFF_LIMITS_GPUS": ""}).off_limits_gpus == [2, 3]
    assert MachineConfig.resolve(cfg_file, env={"OFF_LIMITS_GPUS": "0, 1"}).off_limits_gpus == [0, 1]


@pytest.mark.parametrize(("value", "expected"), [("1, 2", [1, 2]), (0, [0]), ([], []), ("", []), (None, [])])
def test_off_limits_gpus_from_the_machine_file(tmp_path, value, expected) -> None:
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"off_limits_gpus": value}))
    assert MachineConfig.resolve(path, env={}).off_limits_gpus == expected


def test_machine_file_rejects_typos_and_expands_home(tmp_path) -> None:
    path = tmp_path / "machine.json"
    for key in ("off_limit_gpus", "SIMPLER_PYTHON"):
        path.write_text(json.dumps({key: [1]}))
        with pytest.raises(ValueError, match=key):
            MachineConfig.resolve(path, env={})
    path.write_text(json.dumps({"off_limits_gpus": ["one"]}))
    with pytest.raises(ValueError, match="off_limits_gpus must be"):
        MachineConfig.resolve(path, env={})
    path.write_text(json.dumps({"runs_dir": "~/runs", "sam3_python": "~/sam3/python"}))
    machine = MachineConfig.resolve(path, env={"SIMPLERENV_PATH": "~/sim"})
    home = str(Path.home())
    assert (machine.runs_dir, machine.simplerenv_path) == (f"{home}/runs", f"{home}/sim")
    assert machine.vlm_python == f"{home}/sam3/python"


def test_default_checkpoint_precedence(tmp_path) -> None:
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"default_ckpt": "/file.pt"}))
    assert MachineConfig.resolve(path, env={"CKPT": "/env.pt"}).default_ckpt == "/env.pt"
    assert MachineConfig.resolve(path, env={}).default_ckpt == "/file.pt"
    machine = MachineConfig.resolve(env={})
    assert machine.default_ckpt == DEFAULT_VPVLA_CKPT
    cfg = EvalConfig(name="v", controller="vla")
    assert cfg.checkpoint(machine) == Path(DEFAULT_VPVLA_CKPT)
    cfg.policy.ckpt_path = "weights/a.pt"
    assert cfg.checkpoint(machine) == REPO_ROOT / "weights/a.pt"


def test_checkpoint_sidecar_prefers_the_run_folder(tmp_path) -> None:
    ckpt = tmp_path / "checkpoints/a.pt"
    ckpt.parent.mkdir()
    assert checkpoint_sidecar(ckpt, "config.yaml") is None
    beside = ckpt.parent / "config.yaml"
    beside.touch()
    assert checkpoint_sidecar(ckpt, "config.yaml") == beside
    (tmp_path / "config.yaml").touch()
    assert checkpoint_sidecar(ckpt, "config.yaml") == tmp_path / "config.yaml"


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"kind": "mimic", "ckpt_path": "/a.pt"}, "ckpt_path"),
        ({"kind": "mimic", "action_stride": 4}, "action_stride"),
        ({"mimic_execute": 4}, "mimic_execute"),
        ({"mimic_action_steps": 4}, "mimic_action_steps"),
        ({"mimic_compile": True}, "mimic_compile"),
        ({"mimic_visual_prompts": True}, "mimic_visual_prompts"),
        ({"policy_extra_args": ["--ckpt_path=/b.pt"]}, "ckpt_path"),
        ({"policy_extra_args": ["--ckpt", "/b.pt"]}, "ckpt_path"),
    ],
)
def test_policy_options_that_the_server_would_ignore_are_rejected(options, message) -> None:
    with pytest.raises(ValueError, match=message):
        EvalConfig(name="x", controller="vla", policy=PolicyConfig(**options)).validate()
    extra = PolicyConfig(kind="mimic", mimic_execute=4, policy_extra_args=["--action-model", "/b.pt"])
    EvalConfig(name="x", controller="vla", policy=extra).validate()


@pytest.mark.parametrize(
    "option",
    [
        {"selector_path": "/nope"},
        {"energy_lambda": 5.0},
        {"escalate_on_failure": True},
        {"escalate_margin": 0.5, "escalate_on_failure": True},
        {"vla_confidence_probe": True},
    ],
)
def test_selector_options_need_the_selector(option) -> None:
    with pytest.raises(ValueError, match=next(iter(option))):
        EvalConfig(name="x", controller="planner", **option).validate()
    EvalConfig(name="x", controller="selector", **{"selector_path": "asm.json", **option}).validate()


def test_recorded_policy_runs_keep_planner_settings_that_new_runs_may_not_have() -> None:
    from vpvla.__main__ import main

    recorded = EvalConfig(
        name="x",
        controller="vla",
        planner=PlannerConfig(task_source="vlm", planning_time=0.75),
        policy=PolicyConfig(handoff_first_look=False),
    )
    recorded.validate()
    with pytest.raises(ValueError, match=r"task_source='vlm' .*planning_time=0.75 .*handoff_first_look=False"):
        recorded.reject_ignored_settings()
    with pytest.raises(ValueError, match="retry_perturb_m"):
        replace(recorded, planner=PlannerConfig(retry_perturb_m=0.0)).validate()
    with pytest.raises(ValueError, match="task_source='vlm'"):
        main(["eval", "--name", "x", "--controller", "vla", "--task-source", "vlm", "--dry-run"])


@pytest.mark.parametrize(
    ("flags", "fast"),
    [
        (["--controller", "planner"], (True, False)),
        (["--controller", "vla"], (False, True)),
        (["--controller", "selector", "--selector", "asm.json"], (False, False)),
        (["--controller", "null"], None),
        (["--controller", "planner", "--target-source", "sim"], None),
    ],
)
def test_no_fast_changes_only_the_parts_that_run(flags, fast) -> None:
    from vpvla.__main__ import _eval_config, build_parser

    cfg = _eval_config(build_parser().parse_args(["eval", "--name", "x", "--no-fast", *flags]))
    if fast is None:
        with pytest.raises(ValueError, match="fast=False"):
            cfg.validate()
    else:
        cfg.validate()
        assert (cfg.policy.fast, cfg.planner.fast) == fast


def test_task_list_replaces_the_suite_of_a_config_file(tmp_path) -> None:
    from vpvla.__main__ import _eval_config, build_parser

    path = tmp_path / "run.json"
    path.write_text(json.dumps({"name": "x", "suite": "novel", "layouts": "iid18"}))
    cfg = _eval_config(build_parser().parse_args(["eval", "--config", str(path), "--tasks", "CarrotOnNearPlate-v0"]))
    cfg.validate()
    assert cfg.resolved_tasks() == ["CarrotOnNearPlate-v0"]
    cfg.suite = "novel"
    with pytest.raises(ValueError, match="suite='novel'"):
        cfg.validate()


def test_ignored_depth_completion_and_empty_tasks_are_rejected() -> None:
    planner = PlannerConfig(target_source="sim", depth_completion="monocular")
    with pytest.raises(ValueError, match="depth_completion"):
        EvalConfig(name="x", planner=planner).validate()
    empty = EvalConfig.from_dict({"name": "x", "tasks": []})
    assert empty.resolved_tasks() == []
    with pytest.raises(ValueError, match="tasks is empty"):
        empty.validate()


def test_episode_count_cannot_repeat_fixed_layouts() -> None:
    spoon, harder = "PutSpoonOnTableClothInScene-v0", "CarrotOnNearPlate-v0"
    limit = get_task(harder).fixed_episodes
    for task, layouts, most in ((spoon, "paper", 24), (harder, "paper", limit), (spoon, "heldout", 48)):
        LayoutConfig.parse(layouts, most).validate([task])
        with pytest.raises(ValueError, match=f"{task}' has only {most} distinct"):
            LayoutConfig.parse(layouts, most + 1).validate([task])
    LayoutConfig.parse("iid16", 100).validate([spoon])


def test_schema_manifest_episodes_and_resume(tmp_path) -> None:
    run_dir = tmp_path / "my_run"
    manifest = RunManifest(run_name="my_run", config={"controller": "planner"}, git_commit="abc1234")
    write_manifest(run_dir, manifest)
    assert read_manifest(run_dir).run_name == "my_run"
    archived = {**manifest.to_dict(), "server_metadata": {}}
    assert RunManifest.from_dict(archived) == manifest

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
    assert task_from_episode_key(rec0.episode_key) == rec0.task == task_from_episode_key(rec0.task)
    append_episode(run_dir, rec0)
    assert load_episodes(run_dir)[0].success is True

    # Duplicate episode detection
    append_episode(run_dir, rec0)
    with pytest.raises(ValueError, match="duplicate record"):
        load_episodes(run_dir)


def test_atomic_write_replaces_text_and_bytes(tmp_path, monkeypatch) -> None:
    path = tmp_path / "state.json"
    atomic_write(path, "é\n")
    assert path.read_bytes() == "é\n".encode()
    atomic_write(path, b"\x00\x01")
    assert path.read_bytes() == b"\x00\x01"

    def fail(*paths):
        raise OSError("disk full")

    monkeypatch.setattr("vpvla.files.os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        atomic_write(path, "new")
    assert path.read_bytes() == b"\x00\x01"
    assert list(tmp_path.iterdir()) == [path]


def test_model_meter(monkeypatch) -> None:
    wall, cpu = iter([1.0, 3.5, 10.0, 11.0]), iter([5.0, 5.25, 6.0, 6.5])
    clock = SimpleNamespace(perf_counter=lambda: next(wall), process_time=lambda: next(cpu))
    monkeypatch.setattr("vpvla.sim.timing.time", clock)
    meter = ModelMeter()
    for seconds in (0.25, 0.5):
        meter.record_call("sam", seconds)
        with meter.controller():
            pass
    assert meter.snapshot() == {"sam": {"calls": 2, "seconds": 0.75}}
    assert (meter.controller_seconds, meter.controller_cpu_seconds) == (3.5, 0.75)
    meter.reset()
    assert meter.snapshot() == {}
    assert (meter.controller_seconds, meter.controller_cpu_seconds) == (0.0, 0.0)


def test_only_the_two_python_packages_are_installed() -> None:
    project = _load_structured_file(REPO_ROOT / "pyproject.toml")
    assert "pyyaml" in project["project"]["dependencies"]  # finetune reads its accelerate config without any extra
    config = project["tool"]["setuptools"]
    find = config["packages"]["find"]
    # setuptools treats every folder as a namespace package and compares its dotted name with these patterns.
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=REPO_ROOT, text=True).split("\0")
    folders = {".".join(parent.parts) for name in tracked for parent in list(Path(name).parents)[:-1]}
    selected = {name for name in folders if any(fnmatchcase(name, pattern) for pattern in find["include"])}
    assert {name.partition(".")[0] for name in selected} == {"vpvla", "starVLA"}
    assert "exclude" not in find
    packaged = set()
    for package, patterns in config["package-data"].items():
        assert package in selected
        for pattern in patterns:
            matches = set((REPO_ROOT / package.replace(".", "/")).glob(pattern))
            assert matches
            packaged |= matches
    data = {REPO_ROOT / n for n in tracked if n.startswith(("vpvla/", "starVLA/")) and not n.endswith(".py")}
    assert data and data <= packaged
