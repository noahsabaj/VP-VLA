"""Tests of the foundation: scenes, noise, instructions, machine file, schema, and timing."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import fields, replace
from fnmatch import fnmatchcase
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

try:
    import tomllib
except ImportError:  # Python 3.10, where pytest brings it
    import tomli as tomllib

from vpvla.codec import SpecError
from vpvla.machine import Machine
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
    suite_tasks,
    sweep_level,
)
from vpvla.scenes.instructions import SIMPLER_TASKS
from vpvla.scenes.specs import CAMERA_XY, NEARER_BY, SIZES, apart
from vpvla.schema import EpisodeRecord, append_episode, load_episodes, make_episode_key, task_from_episode_key
from vpvla.sim.timing import ModelMeter
from vpvla.store import REPO_ROOT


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
    # Where the robot stands in SimplerEnv's own scenes
    stands = {(t.scene_type, t.robot_init_xy) for t in TASKS.values()}
    assert stands == {("table", (0.147, 0.028)), ("sink", (0.127, 0.06))}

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

    dn1, dn2 = (DepthNoise("harsh", "PutSpoonOnTableClothInScene-v0/e16/0") for _ in range(2))
    np.testing.assert_allclose(dn1.pose_error, dn2.pose_error)
    assert np.allclose(dn1.pose_error[:3, :3] @ dn1.pose_error[:3, :3].T, np.eye(3), atol=1e-12)
    depth = np.full((16, 16), 0.7, dtype=np.float64)
    np.testing.assert_allclose(dn1.apply(depth), dn2.apply(depth))
    assert not np.allclose(dn1.pose_error, DepthNoise("harsh", "PutSpoonOnTableClothInScene-v0/e16/1").pose_error)
    # The key of an episode seeds its noise as in the recorded runs.
    np.testing.assert_allclose(dn1.pose_error[:3, 3], [0.00991015, -0.01176829, -0.00571648], atol=1e-8)
    assert sweep_level(0.5) in DepthNoise.LEVELS

    rn1, rn2 = RGBNoise("realistic", "ep/0"), RGBNoise("realistic", "ep/0")
    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    np.testing.assert_array_equal(rn1.apply(img), rn2.apply(img))
    np.testing.assert_allclose(rn1.gain, [0.99133652, 0.98651197, 0.95457363], atol=1e-8)
    assert RGBNoise("none", "ep/0").apply(img) is img


def test_machine_file_variables_and_defaults(tmp_path) -> None:
    file = tmp_path / "machine.json"
    text = {"conda_envs_root": "/opt/envs", "runs_dir": "/data/runs", "store": "~/derived", "off_limits_gpus": [2, 3]}
    file.write_text(json.dumps(text))
    machine = Machine.load(file, env={"SIMPLER_PYTHON": "/custom/python", "SIMPLERENV_PATH": "~/sim"})
    pythons = {role: str(machine.python(role)) for role in ("simpler", "starvla", "sam31", "vlm", "mimic")}
    assert pythons == {
        "simpler": "/custom/python",
        "starvla": "/opt/envs/starVLA/bin/python",
        "sam31": "/opt/envs/sam31/bin/python",
        "vlm": "/opt/envs/sam3/bin/python",
        "mimic": "/opt/envs/mimic/bin/python",
    }
    home = Path.home()
    assert (machine.simplerenv_path, machine.store) == (home / "sim", home / "derived")
    assert machine.runs_dir == Path("/data/runs")
    # A variable wins over the file, except an empty one, which means unset. So the file still protects its GPUs.
    assert machine.off_limits_gpus == Machine.load(file, env={"OFF_LIMITS_GPUS": ""}).off_limits_gpus == (2, 3)
    assert Machine.load(file, env={"OFF_LIMITS_GPUS": "0, 1"}).off_limits_gpus == (0, 1)
    assert Machine.load(env={"VPVLA_MACHINE_CONFIG": str(file)}).runs_dir == Path("/data/runs")
    assert Machine.load(env={}) == Machine()
    assert (Machine().hf_home, Machine().store) == (home / ".cache/huggingface", home / ".cache/vpvla")
    # The lab keeps every cache off its small home disk with this variable. An explicit setting still wins.
    cache = {"XDG_CACHE_HOME": "/big/cache"}
    assert Machine.load(env=cache) == Machine(hf_home=Path("/big/cache/huggingface"), store=Path("/big/cache/vpvla"))
    assert Machine.load(file, env=cache).store == home / "derived"
    assert Machine.load(env={**cache, "HF_HOME": "/hf", "VPVLA_STORE": "/s"}) == Machine(
        hf_home=Path("/hf"), store=Path("/s")
    )


def test_every_machine_setting_has_a_variable(tmp_path) -> None:
    """scripts/gpu0.sh and the profile of the lab set these names."""
    names = {
        **{f"{role}_python": f"{role}_python".upper() for role in ("simpler", "starvla", "sam31", "vlm", "mimic")},
        **{n: n.upper() for n in ("conda_envs_root", "simplerenv_path", "mimic_checkpoints", "sam31_checkpoint")},
        **{n: n.upper() for n in ("hf_home", "runs_dir", "off_limits_gpus")},
        **{n: f"VPVLA_{n.upper()}" for n in ("output_root", "depth_bank", "store")},
    }
    assert names.keys() == {field.name for field in fields(Machine)}
    for name, variable in names.items():
        value = "7" if name == "off_limits_gpus" else "/set/here"
        machine = Machine.load(env={variable: value})
        assert machine == replace(Machine(), **{name: (7,) if name == "off_limits_gpus" else Path(value)}), name
    code = "".join(file.read_text() for file in (REPO_ROOT / "vpvla").rglob("*.py"))
    for name in names:  # the interpreters are read by their role
        assert name.endswith("_python") or re.search(rf"(?:machine|self|\.load\(\S+\))\.{name}\b", code), name
    # A relative path belongs to the checkout, wherever the command runs.
    file = tmp_path / "machine.json"
    file.write_text(json.dumps({"runs_dir": "out"}))
    assert Machine.load(file, env={"SIMPLERENV_PATH": "sim"}) == Machine(
        runs_dir=REPO_ROOT / "out", simplerenv_path=REPO_ROOT / "sim"
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('{"off_limit_gpus": [1]}', "There is no off_limit_gpus. Did you mean off_limits_gpus?"),
        ('{"SIMPLER_PYTHON": "/p"}', "There is no SIMPLER_PYTHON. "),
        ('{"off_limits_gpus": ["one"]}', 'off_limits_gpus[0] must be a whole number, not "one"'),
        ('{"off_limits_gpus": 0}', "off_limits_gpus must be a list, not 0"),
        ('{"runs_dir": "/a", "runs_dir": "/b"}', "runs_dir is given twice"),
        ("runs_dir: /a", "is not a valid JSON file"),
    ],
)
def test_a_wrong_machine_file_stops_the_launch(tmp_path, text, message) -> None:
    file = tmp_path / "machine.json"
    file.write_text(text)
    with pytest.raises(SpecError, match=re.escape(message)) as error:
        Machine.load(file, env={})
    assert str(file) in str(error.value)


def test_an_off_limits_gpu_is_refused() -> None:
    machine = Machine(off_limits_gpus=(1,))
    machine.check_gpu(0)
    for gpu in (1, -1):
        with pytest.raises(SpecError, match=f"GPU {gpu} is unavailable or off limits"):
            machine.check_gpu(gpu)


def test_episodes_are_written_once(tmp_path) -> None:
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
    append_episode(tmp_path, rec0)
    assert load_episodes(tmp_path)[0].success is True

    # A record after one that a full disk cut starts on a line of its own.
    with (tmp_path / "episodes.jsonl").open("a") as out:
        out.write('{"episode_key": "x')
    append_episode(tmp_path, rec0)
    lines = (tmp_path / "episodes.jsonl").read_text().splitlines()
    assert len(lines) == 3 and lines[0] == lines[2]
    (tmp_path / "episodes.jsonl").write_text(lines[0] + "\n")

    # Duplicate episode detection
    append_episode(tmp_path, rec0)
    with pytest.raises(ValueError, match="duplicate record"):
        load_episodes(tmp_path)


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
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    assert "omegaconf" in project["project"]["dependencies"]  # both launchers read the config.yaml of a checkpoint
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
