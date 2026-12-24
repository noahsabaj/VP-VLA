"""Tests for custom scene registration and success checks, and the raw simulator conversion, with stub simulators."""

from __future__ import annotations

import importlib
import json
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

import vpvla.scenes
from vpvla.config import NoiseConfig
from vpvla.controllers.base import Episode, Executed, Frame, StepAction
from vpvla.controllers.geometry import mat_to_pose, pose_to_mat
from vpvla.scenes import CUSTOM_TASKS, DepthNoise, RGBNoise, fixed_layouts, get_task, random_layout
from vpvla.scenes.specs import CAN, CARROT, PLATE, UPRIGHT, object_turn, yaw_quat
from vpvla.sim.adapter import CAMERA_NAME, EpisodeCameras, SimplerAdapter, episode_layout_truth, extract_frame


class _Pose:
    def __init__(self, p=(0.0, 0.0, 0.0), q=(1.0, 0.0, 0.0, 0.0)) -> None:
        self.p = np.asarray(p, dtype=float)
        self.q = np.asarray(q, dtype=float)

    def transform(self, other: _Pose) -> _Pose:
        both = mat_to_pose(pose_to_mat(np.r_[self.p, self.q]) @ pose_to_mat(np.r_[other.p, other.q]))
        return _Pose(both[:3], both[3:])


def _actor(actor_id: int, xyz, name: str = "", q=(1.0, 0.0, 0.0, 0.0)) -> SimpleNamespace:
    return SimpleNamespace(id=actor_id, name=name, pose=_Pose(xyz, q), cmass_local_pose=_Pose())


def _contact(first: int, second: int, impulse=(0.0, 0.0, 1.0)) -> SimpleNamespace:
    return SimpleNamespace(
        actor0=SimpleNamespace(id=first),
        actor1=SimpleNamespace(id=second),
        points=[SimpleNamespace(impulse=np.asarray(impulse, dtype=float))],
    )


class _BaseSceneEnv:
    def reset(self, seed=None, options=None):
        self.reset_options = options
        return {}, {}

    def _load_model(self) -> None:
        pass

    def _initialize_actors(self) -> None:
        pass


class _PutOnBridgeInSceneEnv(_BaseSceneEnv):
    def __init__(self, source_obj_name, target_obj_name, xy_configs, quat_configs, **kwargs) -> None:
        self.names = (source_obj_name, target_obj_name)
        self._xy_configs, self._quat_configs = xy_configs, quat_configs
        self.kwargs = kwargs

    @property
    def unwrapped(self):
        return self

    def set_episode_rng(self, seed) -> None:
        self._episode_seed = seed
        self._episode_rng = np.random.RandomState(seed)


class _PutEggplantInBasketScene(_PutOnBridgeInSceneEnv):
    pass


@pytest.fixture
def scenes(monkeypatch, tmp_path):
    """`vpvla.scenes.envs` imported against stub ManiSkill2 modules, plus everything it registered."""
    (tmp_path / "custom").mkdir()
    (tmp_path / "custom" / "info_pick_custom_v0.json").write_text(
        json.dumps({"sponge": {"density": 1}, "opened_coke_can": {"density": 2}})
    )
    registered: dict[str, tuple[type, int]] = {}

    def register_env(name, max_episode_steps):
        def keep(cls):
            registered[name] = (cls, max_episode_steps)
            return cls

        return keep

    contents = {
        "mani_skill2_real2sim": {"ASSET_DIR": tmp_path},
        "mani_skill2_real2sim.envs": {},
        "mani_skill2_real2sim.envs.custom_scenes": {},
        "mani_skill2_real2sim.envs.custom_scenes.put_on_in_scene": {
            "PutEggplantInBasketScene": _PutEggplantInBasketScene,
            "PutOnBridgeInSceneEnv": _PutOnBridgeInSceneEnv,
        },
        "mani_skill2_real2sim.utils": {},
        "mani_skill2_real2sim.utils.registration": {"register_env": register_env},
        "transforms3d": {},
        "transforms3d.quaternions": {"quat2mat": lambda q: pose_to_mat(np.r_[np.zeros(3), q])[:3, :3]},
    }
    for name, members in contents.items():
        module = ModuleType(name)
        module.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules.pop("vpvla.scenes.envs", None)
    try:
        module = importlib.import_module("vpvla.scenes.envs")
        yield SimpleNamespace(module=module, registered=registered)
    finally:
        sys.modules.pop("vpvla.scenes.envs", None)
        if hasattr(vpvla.scenes, "envs"):
            del vpvla.scenes.envs


def _scene(scenes, task: str, positions, sizes, contacts=(), q=(1.0, 0.0, 0.0, 0.0)):
    """One settled scene. Actor ids are 10, 11, ... in the task's object order, and the robot link is 1."""
    env = scenes.registered[task][0]()
    env.agent = SimpleNamespace(robot=SimpleNamespace(get_links=lambda: [SimpleNamespace(id=1)]))
    env.contacts = list(contacts)
    env._scene = SimpleNamespace(get_contacts=lambda: env.contacts)
    env.episode_objs = [_actor(10 + i, xyz, env.task.objects[i], q) for i, xyz in enumerate(positions)]
    env.episode_model_bbox_sizes = [np.asarray(s, dtype=float) for s in sizes]
    env.episode_obj_xyzs_after_settle = [np.array(xyz, dtype=float) for xyz in positions]
    env._load_model()
    env._initialize_actors()
    env._initialize_episode_stats()
    return env


CARROT_SIZE, PLATE_SIZE = (0.1, 0.04, 0.03), (0.1, 0.1, 0.02)


def test_every_custom_task_is_registered_with_its_scene_and_step_budget(scenes) -> None:
    module, registered = scenes.module, scenes.registered
    assert set(registered) == set(CUSTOM_TASKS) and len(registered) == 17
    for name, (cls, steps) in registered.items():
        spec = CUSTOM_TASKS[name]
        assert steps == spec.default_steps
        assert issubclass(cls, module.CustomSinkScene) == (spec.scene_type == "sink")
        env = cls()
        assert env.names == spec.objects[:2]
        assert env.get_language_instruction() == spec.default_instruction
    sink = registered["NovelCarrotInBasket-v0"][0]()
    assert sink.kwargs["rgb_always_overlay_objects"] == ["sink", "dummy_sink_target_plane"]
    sponge = registered["NovelSpongeOnPlate-v0"][0]()
    assert sponge.kwargs["model_db_override"] == {"sponge": {"density": 1, "scales": [0.6]}}
    module.register_all()
    assert len(registered) == 17


def test_on_checks_horizontal_and_vertical_limits(scenes) -> None:
    env = _scene(scenes, "ClutteredCarrotOnPlate-v0", [(0, 0, 0.025), (0, 0, 0)], [CARROT_SIZE, PLATE_SIZE])
    carrot = env.episode_objs[0]
    reach = np.hypot(0.05, 0.05) + 0.003
    touching = 0.01 + 0.015
    for xyz, expected in (
        ((reach - 1e-6, 0, touching), True),
        ((reach + 1e-6, 0, touching), False),
        ((0, 0, touching + 0.02 - 1e-6), True),
        ((0, 0, touching + 0.02 + 1e-6), False),
        ((0, 0, -0.001), False),
    ):
        carrot.pose = _Pose(xyz)
        assert env._on(0, 1, False) is expected, xyz
    carrot.pose = _Pose((0, 0, touching + 0.05))
    assert env._on(0, 1, False, z_offset=0.06) and not env._on(0, 1, False)


@pytest.mark.parametrize(("task", "gap"), [("NovelCarrotInBasket-v0", 0.06), ("ClutteredCarrotOnPlate-v0", 0.02)])
def test_success_uses_the_vertical_limit_of_the_task(scenes, task, gap) -> None:
    for extra, expected in ((-1e-6, True), (1e-6, False)):
        height = 0.01 + 0.015 + gap + extra
        env = _scene(scenes, task, [(0, 0, height), (0, 0, 0)], [CARROT_SIZE, PLATE_SIZE])
        assert env.evaluate()["success"] is expected


def test_limits_use_the_sizes_of_the_turned_objects(scenes) -> None:
    # UPRIGHT swaps the y and z sizes: the can is 0.12 m high and the towel 0.02 m.
    sizes = [(0.05, 0.12, 0.05), (0.2, 0.02, 0.1)]
    env = _scene(scenes, "NovelCanOnTowel-v0", [(0, 0, 0), (0, 0, 0)], sizes, q=UPRIGHT)
    reach, height = np.hypot(0.1, 0.05) + 0.003, 0.06 + 0.01 + 0.02
    for xyz, expected in (
        ((reach - 1e-6, 0, height - 1e-6), True),
        ((reach + 1e-6, 0, height - 1e-6), False),
        ((reach - 1e-6, 0, height + 1e-6), False),
    ):
        env.episode_objs[0].pose = _Pose(xyz, UPRIGHT)
        assert env._on(0, 1, False) is expected, xyz


@pytest.mark.parametrize("flip", [False, True])
def test_completely_on_rejects_contact_with_anything_but_the_target_and_robot(scenes, flip) -> None:
    env = _scene(scenes, "ClutteredCarrotOnPlate-v0", [(0, 0, 0.025), (0, 0, 0)], [CARROT_SIZE, PLATE_SIZE])

    def touches(other: int, **kwargs) -> list[SimpleNamespace]:
        return [_contact(*((other, 10) if flip else (10, other)), **kwargs)]

    for contacts, expected in (
        ([], True),
        (touches(11), True),
        (touches(1), True),
        (touches(99), False),
        (touches(99, impulse=(0, 0, 1e-7)), True),
        ([_contact(11, 99)], True),
    ):
        env.contacts = contacts
        assert env._on(0, 1, True) is expected
    env.contacts = touches(99)
    assert env._on(0, 1, False)


def test_multi_goal_success_needs_every_pair(scenes) -> None:
    # spoon on towel, carrot on plate
    positions = [(0, 0, 0.02), (0, 0, 0), (0.3, 0, 0.025), (0.3, 0, 0)]
    sizes = [(0.1, 0.03, 0.02), PLATE_SIZE, CARROT_SIZE, PLATE_SIZE]
    env = _scene(scenes, "TwoStepSpoonAndCarrot-v0", positions, sizes)
    assert env.episode_stats == {"spoon_on_towel": False, "carrot_on_plate": False, "moved_other_obj": False}
    result = env.evaluate()
    assert result["success"] is True
    assert result["episode_stats"] == {"spoon_on_towel": True, "carrot_on_plate": True, "moved_other_obj": False}

    env.contacts = [_contact(12, 99)]
    result = env.evaluate()
    assert result["success"] is False
    assert result["spoon_on_towel"] is True and result["carrot_on_plate"] is False


def test_logged_pair_and_moved_objects_do_not_count_as_success(scenes) -> None:
    # The carrot starts on the plate that the instruction does not name.
    positions = [(0.3, 0, 0.025), (0, 0, 0), (0.3, 0, 0)]
    env = _scene(scenes, "CarrotOnNearPlate-v0", positions, [CARROT_SIZE, PLATE_SIZE, PLATE_SIZE])
    assert [o.name for o in env.episode_objs] == [CARROT, PLATE, f"{PLATE}_2"]
    result = env.evaluate()
    assert result["success"] is False
    assert result["carrot_on_other_plate"] is True and result["carrot_on_plate"] is False
    assert result["moved_other_obj"] is False

    env.episode_objs[1].pose = _Pose((0.1, 0, 0))  # a goal object may move
    assert env.evaluate()["moved_other_obj"] is False
    env.episode_objs[2].pose = _Pose((0.3, 0.029, 0))
    assert env.evaluate()["moved_other_obj"] is False
    env.episode_objs[2].pose = _Pose((0.3, 0.031, 0))
    assert env.evaluate()["moved_other_obj"] is True


@pytest.mark.parametrize("episode_id", [0, 1, 2, 95, 96, 99])
def test_reset_and_layout_truth_index_the_same_layout(scenes, episode_id) -> None:
    name = "ClutteredSpoonOnTowel-v0"
    env = scenes.registered[name][0]()
    _, info = env.reset(seed=0, options={"obj_init_options": {"episode_id": episode_id}})
    assert info["episode_id"] == episode_id
    init = env.reset_options["obj_init_options"]
    xys, quats = fixed_layouts(name)
    np.testing.assert_array_equal(init["init_xys"], xys[(episode_id % 96) // 2])
    np.testing.assert_array_equal(init["init_rot_quats"], quats[episode_id % 2])
    assert (init["source_obj_id"], init["target_obj_id"]) == (0, 1)
    assert env.reset_options["model_ids"] == list(CUSTOM_TASKS[name].objects)

    truth = episode_layout_truth(env, episode_id)
    assert truth["objects_xy"] == init["init_xys"].tolist()
    assert truth["source_xy"] == truth["objects_xy"][0] and truth["target_xy"] == truth["objects_xy"][1]
    np.testing.assert_allclose(yaw_quat(truth["source_yaw"]), init["init_rot_quats"][0], atol=1e-12)


def test_layout_truth_reads_the_yaw_of_an_upright_can(scenes) -> None:
    env = scenes.registered["NovelCanOnTowel-v0"][0]()
    xy, quats = random_layout("NovelCanOnTowel-v0", 18, 5)
    for yaw in (-2.0, 0.7):
        turned = quats.copy()
        turned[0] = object_turn(CAN, yaw)
        env._xy_configs, env._quat_configs = [xy], [turned]
        assert episode_layout_truth(env, 5)["source_yaw"] == pytest.approx(yaw)
    assert episode_layout_truth(SimpleNamespace(unwrapped=SimpleNamespace()), 0) is None


@pytest.fixture
def raw_scene(monkeypatch):
    """A robot base at (1, 2, 0) turned 90 degrees left, with a camera, gripper and two objects in the world frame."""
    for name in ("simpler_env", "simpler_env.utils", "simpler_env.utils.env"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    module = ModuleType("simpler_env.utils.env.observation_utils")
    module.get_image_from_maniskill2_obs_dict = lambda env, obs, camera_name=None: obs["image"][CAMERA_NAME]["rgb"]
    monkeypatch.setitem(sys.modules, module.__name__, module)

    segmentation = np.zeros((4, 6, 4), dtype=np.uint32)
    segmentation[1:3, 2:4, 1] = 21
    world_from_cam = np.eye(4)
    world_from_cam[:3, 3] = [1.0, 3.0, 0.5]
    raw = {
        "image": {
            CAMERA_NAME: {
                "rgb": np.full((4, 6, 3), 120, dtype=np.uint8),
                "depth": np.full((4, 6, 1), 0.5, dtype=np.float32),
                "Segmentation": segmentation,
            }
        },
        "camera_param": {
            CAMERA_NAME: {"extrinsic_cv": np.linalg.inv(world_from_cam), "intrinsic_cv": np.diag([50.0, 50.0, 1.0])}
        },
        "agent": {
            "base_pose": np.r_[1.0, 2.0, 0.0, yaw_quat(np.pi / 2)],
            "qpos": np.r_[np.zeros(6), 0.01, 0.03],
            "controller": {"arm": {"target_pose": np.r_[0.2, 0.0, 0.3, 1.0, 0.0, 0.0, 0.0]}},
        },
        "extra": {"tcp_pose": np.r_[1.0, 2.5, 0.3, yaw_quat(np.pi / 2)]},
    }
    contacts: list[SimpleNamespace] = []
    links = [SimpleNamespace(id=1), SimpleNamespace(id=2)]
    unwrapped = SimpleNamespace(
        agent=SimpleNamespace(
            robot=SimpleNamespace(get_links=lambda: links), control_mode="arm_and_gripper", controllers={}
        ),
        _scene=SimpleNamespace(get_contacts=lambda: contacts),
        episode_source_obj=_actor(20, (1.0, 2.4, 0.1)),
        episode_target_obj=_actor(21, (0.8, 2.3, 0.05)),
        episode_source_obj_bbox_world=np.array([0.1, 0.1, 0.04]),
        episode_target_obj_bbox_world=np.array([0.1, 0.1, 0.02]),
    )
    return SimpleNamespace(env=SimpleNamespace(unwrapped=unwrapped), raw=raw, contacts=contacts)


def _frame(scene: SimpleNamespace, step: int = 0, last: Executed | None = None, **noise: str) -> Frame:
    return extract_frame(scene.env, scene.raw, step, last, EpisodeCameras(NoiseConfig(**noise), None, "task/e1/0"))


def test_a_frame_is_expressed_in_the_robot_base_frame(raw_scene) -> None:
    frame = _frame(raw_scene)
    picture = frame.look()
    np.testing.assert_allclose(picture.base_from_cam[:3, 3], [1.0, 0.0, 0.5], atol=1e-12)
    np.testing.assert_allclose(picture.base_from_cam[:3, :3], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-12)
    np.testing.assert_allclose(frame.robot.ee_pose, [0.5, 0, 0.3, 1, 0, 0, 0], atol=1e-12)
    assert frame.robot.finger_mean == pytest.approx(0.02)
    assert picture.depth.shape == (4, 6) and picture.depth.dtype == np.float64
    assert np.all(frame.look().depth == 0.5)

    # The arm's controller knows its own end-effector pose and gripper reading, which take precedence.
    agent = raw_scene.env.unwrapped.agent
    parts = {
        "arm": SimpleNamespace(ee_pose_at_base=_Pose((0.4, 0.1, 0.2))),
        "gripper": SimpleNamespace(qpos=np.array([0.03, 0.035])),
    }
    agent.controllers = {agent.control_mode: SimpleNamespace(controllers=parts)}
    robot = _frame(raw_scene).robot
    np.testing.assert_allclose(robot.ee_pose, [0.4, 0.1, 0.2, 1, 0, 0, 0])
    assert robot.finger_mean == pytest.approx(0.0325) and robot.control_mode == "arm_and_gripper"


def test_the_simulator_changes_no_earlier_frame(raw_scene) -> None:
    frame = _frame(raw_scene)
    raw_scene.raw["agent"]["controller"]["arm"]["target_pose"][3:] = [0.0, 1.0, 0.0, 0.0]
    raw_scene.raw["agent"]["qpos"][:] = 9.0
    np.testing.assert_array_equal(Episode("k", "put", frame).home, [1.0, 0.0, 0.0, 0.0])
    assert frame.robot.qpos.max() == 0.03


def test_camera_noise_reaches_every_picture_of_the_episode(raw_scene) -> None:
    clean = raw_scene.raw["image"][CAMERA_NAME]["rgb"]
    assert _frame(raw_scene).rgb is clean
    cameras = EpisodeCameras(NoiseConfig(rgb="harsh", depth="harsh"), None, "task/e1/0")
    colors, depth = RGBNoise("harsh", "task/e1/0"), DepthNoise("harsh", "task/e1/0")
    raw_depth = np.full((4, 6), 0.5)
    for step in range(2):
        frame = extract_frame(raw_scene.env, raw_scene.raw, step, None, cameras)
        np.testing.assert_array_equal(frame.rgb, colors.apply(clean))  # drawn once for each frame
        for _ in range(2):  # and once for each look
            picture = frame.look()
            np.testing.assert_array_equal(picture.depth, depth.apply(raw_depth))
            assert np.all(raw_scene.raw["image"][CAMERA_NAME]["depth"] == 0.5)
    np.testing.assert_allclose(picture.base_from_cam, _frame(raw_scene).look().base_from_cam @ depth.pose_error)


def test_the_target_loses_the_pixels_that_the_simulator_shows(raw_scene) -> None:
    depth = _frame(raw_scene, missing_depth="target_side_50").look().depth
    assert np.count_nonzero(depth == 0) == 2 and np.all(depth[1:3, 2:4].min(axis=1) == 0)


def test_the_adapter_says_what_was_executed(raw_scene) -> None:
    class Env:
        unwrapped = raw_scene.env.unwrapped
        spoken = "put the spoon on the towel"

        def reset(self, options: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
            self.options, self.received = options, []
            return raw_scene.raw, {}

        def step(self, action: np.ndarray) -> tuple[Any, ...]:
            self.received.append(action)
            return raw_scene.raw, 0.0, np.bool_(True), False, {}

        def get_language_instruction(self) -> str:
            return self.spoken

    adapter = object.__new__(SimplerAdapter)
    adapter.spec, adapter.env = get_task("PutSpoonOnTableClothInScene-v0"), Env()
    adapter._orig_xy_configs = adapter._orig_quat_configs = []

    def cameras() -> EpisodeCameras:
        return EpisodeCameras(NoiseConfig(), None, "k/e1/0")

    episode = adapter.reset(3, "k/e1/0", None, None, cameras())
    assert (episode.key, episode.instruction) == ("k/e1/0", "put the spoon on the towel")
    assert adapter.env.options["obj_init_options"] == {"episode_id": 3}
    assert (episode.first.step, episode.first.last, episode.first.holding) == (0, None, False)
    close = StepAction(np.array([0.01, 0.0, 0.0]), np.zeros(3), -1.0)
    for step in (1, 2):
        frame, done, truncated, _ = adapter.step(close)
        assert (frame.step, frame.last, done, truncated) == (step, Executed(close), True, False)
        assert frame.holding  # the fingers are at 2 cm
    np.testing.assert_array_equal(adapter.env.received[0], [0.01, 0, 0, 0, 0, 0, -1])
    # The next episode starts again, with the instruction that the run asks for.
    again = adapter.reset(4, "k/e1/1", None, "tidy up", cameras())
    assert (again.instruction, again.first.step, again.first.last) == ("tidy up", 0, None)
    assert adapter.step(close)[0].step == 1


def test_sim_truth_boxes_and_contact_filter(raw_scene) -> None:
    truth = _frame(raw_scene).truth
    np.testing.assert_allclose(truth.grasp_object["center3"], [0.4, 0.0, 0.1], atol=1e-12)
    np.testing.assert_allclose(truth.place_target["center"], [0.3, 0.2], atol=1e-12)
    assert (truth.grasp_object["bottom"], truth.grasp_object["top"]) == pytest.approx((0.08, 0.12))

    for contact, carrying, expected in (
        (_contact(1, 30), False, True),
        (_contact(30, 2), True, True),
        (_contact(1, 2), False, False),
        (_contact(30, 31), False, False),
        (_contact(1, 30, impulse=(0, 0, 1e-7)), False, False),
        (_contact(1, 20), False, True),
        (_contact(1, 20), True, False),
        (_contact(20, 30), True, False),
    ):
        raw_scene.contacts[:] = [contact]
        assert truth.touches(carrying) is expected
