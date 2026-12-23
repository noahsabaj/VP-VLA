"""Tests for vpvla.controllers and vpvla.sim.evaluator (pure CPU, no simulator required)."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import make_obs

from vpvla.controllers import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    CameraView,
    LocatedObject,
    MimicPolicyController,
    MotionExecutor,
    MoveStep,
    MultiStepRuleTaskPlanner,
    ObjectLocalizer,
    Observation,
    PickAndPlaceController,
    PlanResult,
    RuleTaskPlanner,
    SelectorController,
    SimTruth,
    StepAction,
    TakeoverController,
    TaskPlan,
    TwoModelASM,
    VlmTaskPlanner,
    VpMarksTaskPlanner,
    VpvlaPolicyController,
)
from vpvla.controllers.base import MIN_GRIP_M, gripper_holds
from vpvla.controllers.geometry import (
    corridor_points,
    depth_roughness,
    ee_delta_action,
    interpolate_poses,
    mat_to_pose,
    pose_to_mat,
    resample_poses,
    rotate_z_quat,
)
from vpvla.controllers.selector import TrainingPair, fit_two_model, train_two_model_from_runs
from vpvla.controllers.task_planners import parse_vlm_plan
from vpvla.controllers.vpvla_policy import (
    AdaptiveEnsembler,
    euler_xyz_to_axangle,
    load_action_norm_stats,
    unnormalize_actions,
)
from vpvla.scenes import TASKS
from vpvla.schema import EpisodeRecord, append_episode, load_episodes
from vpvla.services.mimic_video import MimicRpcClient, MimicSessions
from vpvla.services.rpc import RpcClient, packb, unpackb
from vpvla.sim.evaluator import evaluate_episode
from vpvla.sim.timing import ModelMeter


@pytest.mark.parametrize("first", ["vpvla.controllers", "vpvla.controllers.live_imitation", "vpvla.training.demos"])
def test_controllers_do_not_depend_on_the_training_package(first: str) -> None:
    code = f"import sys, {first}\nassert {first!r}.startswith('vpvla.training') or 'vpvla.training' not in sys.modules"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", code], cwd=root, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


class _FakePlanner:
    name = "fake_mplib"

    def __init__(self, succeed: bool = True) -> None:
        self.succeed = succeed
        self.last_seed: int | None = None

    def seed(self, value: int) -> None:
        self.last_seed = value

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        return np.array([q_arm[0], q_arm[1], q_arm[2], 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def plan(self, qpos: np.ndarray, goal_pose: np.ndarray, view: CameraView) -> PlanResult:
        if not self.succeed:
            return PlanResult(False, None, 0.01, "NoPath")
        start_q = np.zeros(6, dtype=np.float64)
        start_q[:3] = [0.1, 0.0, 0.2]
        end_q = np.zeros(6, dtype=np.float64)
        end_q[:3] = goal_pose[:3]
        return PlanResult(True, np.stack([start_q, end_q]), 0.01, "Success")


class _FakeSAM:
    model_name = "SAM31Model"

    def segment(self, image: np.ndarray, text_prompt: str, threshold: float = 0.5, mask_threshold: float = 0.5):
        h, w = image.shape[:2]
        mask = np.zeros((1, h, w), dtype=np.uint8)
        mask[0, 10:22, 10:22] = 1
        return {
            "masks": mask,
            "boxes": np.array([[10, 10, 22, 22]], dtype=np.float32),
            "scores": np.array([0.9], dtype=np.float32),
            "num_masks": 1,
        }

    def segment_many(self, image, text_prompts, threshold=0.5, mask_threshold=0.5):
        return [self.segment(image, p, threshold, mask_threshold) for p in text_prompts]


class _FakeAdapter:
    """Minimal synthetic adapter moving ee_pose toward commanded deltas."""

    def __init__(self, max_steps: int = 80, finger_on_close: float = 0.025, succeed_on_terminate: bool = True) -> None:
        self.max_steps = max_steps
        self.finger_on_close = finger_on_close
        self.succeed_on_terminate = succeed_on_terminate
        self.pos = np.array([0.1, 0.0, 0.2], dtype=np.float64)
        self.finger = 0.037
        self.steps = 0

    def reset(self, episode_id: int, **kwargs) -> Observation:
        self.pos = np.array([0.1, 0.0, 0.2], dtype=np.float64)
        self.finger = 0.037
        self.steps = 0
        inst = kwargs.get("instruction_override") or "put the spoon on the towel"
        truth = SimTruth(
            grasp_object={
                "center": np.array([0.2, 0.0]),
                "center3": np.array([0.2, 0.0, 0.02]),
                "top": 0.04,
                "bottom": 0.0,
            },
            place_target={
                "center": np.array([0.2, 0.1]),
                "center3": np.array([0.2, 0.1, 0.02]),
                "top": 0.03,
                "bottom": 0.0,
            },
        )
        return make_obs(ee_xyz=tuple(self.pos), finger_mean=self.finger, instruction=inst, sim_truth=truth)

    def step(self, action: StepAction, **kwargs):
        self.steps += 1
        self.pos = self.pos + action.world_vector
        self.finger = 0.037 if action.gripper > 0 else self.finger_on_close
        done = bool(action.terminate and self.succeed_on_terminate)
        truncated = self.steps >= self.max_steps
        info = {"success": done, "episode_stats": {"spoon_on_towel": done}}
        truth = SimTruth(
            grasp_object={
                "center": np.array([0.2, 0.0]),
                "center3": np.array([0.2, 0.0, 0.02]),
                "top": 0.04,
                "bottom": 0.0,
            },
            place_target={
                "center": np.array([0.2, 0.1]),
                "center3": np.array([0.2, 0.1, 0.02]),
                "top": 0.03,
                "bottom": 0.0,
            },
        )
        obs = make_obs(
            ee_xyz=tuple(self.pos),
            finger_mean=self.finger,
            instruction=kwargs.get("current_instruction", "put the spoon on the towel"),
            step_info=info,
            sim_truth=truth,
        )
        return obs, done, truncated, info

    def layout_truth(self, episode_id: int):
        return {"source_xy": [0.2, 0.0], "target_xy": [0.2, 0.1], "source_yaw": 0.0}


def test_geometry_and_camera_view() -> None:
    q = rotate_z_quat(np.array([1.0, 0.0, 0.0, 0.0]), np.pi / 4)
    pose = np.r_[0.1, -0.2, 0.3, q]
    rt = mat_to_pose(pose_to_mat(pose))
    np.testing.assert_allclose(rt[:3], pose[:3], atol=1e-12)
    assert abs(float(np.dot(rt[3:], pose[3:]))) == pytest.approx(1.0, abs=1e-12)

    desired = np.r_[0.15, -0.15, 0.32, rotate_z_quat(q, 0.1)]
    wv, ax = ee_delta_action(pose, desired, pose[:3])
    np.testing.assert_allclose(wv, desired[:3] - pose[:3], atol=1e-12)
    assert np.linalg.norm(ax) == pytest.approx(0.1, abs=1e-6)

    wps = interpolate_poses(pose, desired, max_pos=0.02, max_rot=0.05)
    assert len(wps) >= 4
    resampled = resample_poses([pose, *wps], max_pos=0.02, max_rot=0.05)
    assert len(resampled) <= len(wps)

    obs = make_obs()
    view = CameraView(obs.camera)
    pts = view.pixel_points()
    assert pts.shape == (32, 32, 3)
    assert depth_roughness(view.depth, np.ones((32, 32), dtype=bool)) == pytest.approx(0.0)
    assert corridor_points(np.array([[0.15, 0.0, 0.2]]), np.array([0.0, 0.0, 0.2]), np.array([0.3, 0.0, 0.2])) == 1


def test_task_planners() -> None:
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    rule_plan = RuleTaskPlanner().plan("k", "put the spoon on the towel", img)
    assert rule_plan.feasible and rule_plan.steps[0].object_name == "spoon" and rule_plan.steps[0].target_name == "towel"

    raw = (
        '{"feasible": true, "steps": [{"object": "the carrot", "object_point": [500, 500], '
        '"target": "a plate", "target_point": [100, 200]}]}'
    )
    parsed = parse_vlm_plan(raw, 200, 100)
    assert parsed.feasible and parsed.steps[0].object_name == "carrot"
    assert parsed.steps[0].object_point == pytest.approx((99.5, 49.5))

    fake_vlm = SimpleNamespace(
        generate=lambda images, prompt: {"text": raw},
        decompose_task=lambda inst: ["pick up spoon", "place spoon on towel"],
        detect_subtask=lambda **kw: (
            {"target_object": "spoon", "target_location": None, "raw_response": "{}"}
            if "pick" in kw["current_subtask"]
            else {"target_object": "spoon", "target_location": "towel", "raw_response": "{}"}
        ),
    )
    assert VlmTaskPlanner(fake_vlm).plan("k", "put carrot on plate", img).feasible
    vp_plan = VpMarksTaskPlanner(fake_vlm).plan("k", "put spoon on towel", img)
    assert vp_plan.feasible and len(vp_plan.steps) == 1 and vp_plan.steps[0].target_name == "towel"


def test_pick_and_place_end_to_end_via_evaluator(tmp_path) -> None:
    motion = MotionExecutor(planner=_FakePlanner(True), robot_spheres=lambda q: np.zeros((1, 4)))
    localizer = ObjectLocalizer(sam_client=_FakeSAM(), target_source="sim")
    ctrl = PickAndPlaceController(motion, localizer, RuleTaskPlanner())
    adapter = _FakeAdapter(max_steps=120)
    videos: list[str] = []

    rec = evaluate_episode(
        adapter,
        ctrl,
        "PutSpoonOnTableClothInScene-v0",
        0,
        tmp_path,
        layout_seed=16,
        layout_per_episode=True,
        save_video=True,
        video_writer=lambda p, frames, fps: videos.append(str(p)),
    )
    assert rec.success is True
    assert rec.controller["mode"] == "planner"
    assert rec.controller["failure"] is None
    assert len(videos) == 1
    assert len(load_episodes(tmp_path)) == 1


class _MeteredController:
    """Ends after two steps. Every step and the closing request count as one model call."""

    def __init__(self, meter: ModelMeter) -> None:
        self.meter = meter

    def reset(self, episode_key: str, instruction: str) -> None:
        self.steps = 0

    def step(self, obs: Observation) -> StepAction:
        self.steps += 1
        self.meter.record_call("vla", 0.01)
        return StepAction.hold(terminate=self.steps == 2)

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        self.meter.record_call("vla", 0.2)
        return {}


def test_model_calls_cover_the_same_window_as_wall_time(tmp_path) -> None:
    meter = ModelMeter()
    rec = evaluate_episode(
        _FakeAdapter(),
        _MeteredController(meter),
        "PutSpoonOnTableClothInScene-v0",
        0,
        tmp_path,
        save_video=False,
        meter=meter,
    )
    assert rec.steps == 2
    assert rec.model_calls == {"vla": {"calls": 2, "seconds": pytest.approx(0.02)}}


def test_failed_video_leaves_the_episode_to_be_resumed(tmp_path) -> None:
    def run(writer, succeed: bool) -> None:
        meter = ModelMeter()
        evaluate_episode(
            _FakeAdapter(succeed_on_terminate=succeed),
            _MeteredController(meter),
            "PutSpoonOnTableClothInScene-v0",
            0,
            tmp_path,
            meter=meter,
            video_writer=writer,
        )

    def partial_write(path: Path, frames, fps) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cut")
        raise RuntimeError("ffmpeg missing")

    with pytest.raises(RuntimeError, match="ffmpeg missing"):
        run(partial_write, succeed=True)
    assert load_episodes(tmp_path, allow_missing=True) == []

    run(lambda path, frames, fps: path.write_bytes(b"mp4"), succeed=False)
    assert [r.success for r in load_episodes(tmp_path)] == [False]
    videos = [p for p in (tmp_path / "videos").rglob("*") if p.is_file()]
    assert [p.name for p in videos] == ["ep_0000_failure.mp4"]


def test_vpvla_policy_and_mimic_policy() -> None:
    stats = {"q01": np.zeros(7), "q99": np.ones(7)}
    norm = np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8]])
    unnorm = unnormalize_actions(norm, stats)
    assert unnorm[0, 6] == pytest.approx(1.0)
    np.testing.assert_allclose(euler_xyz_to_axangle(0.0, 0.0, 0.5), [0.0, 0.0, 0.5], atol=1e-12)

    ens = AdaptiveEnsembler(3, 0.1)
    a1 = ens.ensemble_action(np.ones((3, 7)))
    assert a1.shape == (7,)

    class _FakePolicyWs:
        def __init__(self) -> None:
            self._reply = None

        def send(self, b: bytes) -> None:
            self._reply = packb({"ok": True, "data": {"normalized_actions": np.zeros((1, 4, 7), dtype=np.float32)}})

        def recv(self) -> bytes:
            assert self._reply is not None
            return self._reply

        def close(self) -> None:
            pass

    rpc = RpcClient("127.0.0.1", 0, meter_kind="vla", meter=ModelMeter(), _ws=_FakePolicyWs())
    pol = VpvlaPolicyController("unused.pt", policy_rpc=rpc, action_norm_stats=stats)
    pol.reset("ep/0", "put spoon on towel")
    act = pol.step(make_obs())
    assert act.gripper == GRIPPER_CLOSED  # normalized 0.0 < 0.5 -> 0 -> -1.0

    # Mimic policy via in-memory MimicSessions
    class _FakeVAM:
        action_buffer = None

        def reset(self, task: str) -> None:
            pass

        def step(self, image, task, pose, gripper):
            return {
                "world_vector": np.array([0.01, 0.0, 0.0]),
                "rot_axangle": np.zeros(3),
                "gripper": np.array([1.0]),
                "terminate_episode": np.array([0.0]),
            }

    sessions = MimicSessions(_FakeVAM)

    class _MimicWs:
        def __init__(self) -> None:
            self._reply = None

        def send(self, b: bytes) -> None:
            self._reply = packb(sessions.handle(unpackb(b)))

        def recv(self) -> bytes:
            assert self._reply is not None
            return self._reply

    m_rpc = MimicRpcClient(rpc=RpcClient("127.0.0.1", 0, meter_kind="vla", meter=ModelMeter(), _ws=_MimicWs()))
    mpol = MimicPolicyController(rpc_client=m_rpc)
    mpol.reset("ep/0", "put spoon on towel")
    m_act = mpol.step(make_obs())
    assert m_act.gripper == GRIPPER_OPEN
    assert mpol.finish_episode(True, {})["chunks"] == 1


def test_selector_training_and_meta_controller(tmp_path) -> None:
    p_dir = tmp_path / "planner_run"
    v_dir = tmp_path / "vla_run"
    task = "PutSpoonOnTableClothInScene-v0"
    for i in range(12):
        ok = i % 2 == 0
        append_episode(
            p_dir,
            EpisodeRecord(
                episode_key=f"{task}/e11/{i}",
                task=task,
                episode_id=i,
                layout_seed=11,
                layout_per_episode=True,
                instruction="put spoon on towel",
                success=ok,
                steps=20,
                wall_seconds=1.0,
                controller={
                    "task_source": "rule",
                    "plans": [{"success": ok, "ee_path_length": 0.3, "ee_straight_length": 0.25}],
                    "features": {"grasp_turn_rad": 0.1 if ok else 1.4, "grasp_reach_m": 0.2},
                },
            ),
        )
        append_episode(
            v_dir,
            EpisodeRecord(
                episode_key=f"{task}/e11/{i}",
                task=task,
                episode_id=i,
                layout_seed=11,
                layout_per_episode=True,
                instruction="put spoon on towel",
                success=not ok,
                steps=20,
                wall_seconds=1.0,
            ),
        )

    asm = train_two_model_from_runs([TrainingPair(p_dir, (v_dir,))])
    saved = asm.save(tmp_path / "asm.json")
    loaded = TwoModelASM.load(saved)
    assert (
        loaded.decide(
            {
                "plans": [{"success": True, "ee_path_length": 0.25, "ee_straight_length": 0.25}],
                "features": {"grasp_turn_rad": 0.1, "grasp_reach_m": 0.2},
            },
            task,
        )["choice"]
        == "planner"
    )
    assert (
        loaded.decide({"plans": [{"success": False}], "features": {"grasp_turn_rad": 1.4, "grasp_reach_m": 0.2}}, task)[
            "choice"
        ]
        == "vla"
    )

    # SelectorController routes infeasible VLM plan to policy
    class _CountingPolicy:
        def __init__(self) -> None:
            self.steps = 0

        def reset(self, k, i) -> None:
            self.steps = 0

        def step(self, obs) -> StepAction:
            self.steps += 1
            return StepAction.hold(terminate=True)

        def finish_episode(self, s, info) -> dict[str, Any]:
            return {"policy_steps": self.steps}

    motion = MotionExecutor(planner=_FakePlanner(False), robot_spheres=lambda q: np.zeros((1, 4)))
    planner = PickAndPlaceController(motion, ObjectLocalizer(_FakeSAM(), target_source="sim"), RuleTaskPlanner())
    policy = _CountingPolicy()
    sel = SelectorController(planner, policy, loaded)
    sel.reset(f"{task}/e11/0", "put the spoon on the towel")
    sel.step(
        make_obs(
            sim_truth=SimTruth(
                grasp_object={
                    "center": np.array([0.2, 0.0]),
                    "center3": np.array([0.2, 0.0, 0.02]),
                    "top": 0.04,
                    "bottom": 0.0,
                }
            )
        )
    )
    assert sel.choice == "vla" and policy.steps == 1
    records = load_episodes(p_dir)
    assert fit_two_model(records, np.zeros(12)).describe()

    # A candidate must be recorded in at least one training episode
    records[0].controller["features"]["grasp_valid_depth_frac"] = 0.4
    found = fit_two_model(records, np.zeros(12), planner_candidates=[["plan_time", "grasp_valid_depth_frac"]])
    assert found.planner.features == ["plan_time", "grasp_valid_depth_frac"]
    with pytest.raises(ValueError, match=r"candidate feature grasp_valid_dept_frac$"):
        fit_two_model(records, np.zeros(12), planner_candidates=[["plan_ok"], ["plan_ok", "grasp_valid_dept_frac"]])


def test_action_statistics_are_read_beside_the_checkpoint(tmp_path: Path) -> None:
    ckpt = tmp_path / "run" / "checkpoints" / "steps_1.pt"
    ckpt.parent.mkdir(parents=True)
    with pytest.raises(FileNotFoundError) as missing:
        load_action_norm_stats(ckpt)
    assert str(ckpt.parent) in str(missing.value) and f"{ckpt.parent.parent} or" in str(missing.value)
    for folder, value in ((ckpt.parent, 1), (ckpt.parent.parent, 2)):  # the run folder comes first
        (folder / "dataset_statistics.json").write_text(json.dumps({"oxe_bridge": {"action": {"q01": value}}}))
        assert load_action_norm_stats(ckpt) == {"q01": value}


def test_takeover_controller() -> None:
    class _StubPolicy:
        def __init__(self) -> None:
            self.steps = 0

        def reset(self, k, i) -> None:
            self.steps = 0

        def step(self, obs) -> StepAction:
            self.steps += 1
            return StepAction.hold(gripper=GRIPPER_CLOSED)

        def finish_episode(self, s, info) -> dict[str, Any]:
            return {"steps": self.steps}

    motion = MotionExecutor(planner=_FakePlanner(True), robot_spheres=lambda q: np.zeros((1, 4)))
    planner = PickAndPlaceController(motion, ObjectLocalizer(_FakeSAM(), target_source="sim"), RuleTaskPlanner())
    ctrl = TakeoverController(_StubPolicy(), planner, (2, 2), seed=0)
    ctrl.reset("PutSpoonOnTableClothInScene-v0/e11/0", "put the spoon on the towel")
    truth = SimTruth(
        grasp_object={"center": np.array([0.2, 0.0]), "center3": np.array([0.2, 0.0, 0.02]), "top": 0.04, "bottom": 0.0},
        place_target={"center": np.array([0.2, 0.1]), "center3": np.array([0.2, 0.1, 0.02]), "top": 0.03, "bottom": 0.0},
    )
    ctrl.step(make_obs(finger_mean=0.025, sim_truth=truth))
    ctrl.step(make_obs(finger_mean=0.025, sim_truth=truth))
    assert ctrl.phase == "policy"
    ctrl.step(make_obs(finger_mean=0.025, sim_truth=truth))
    assert ctrl.phase == "planner" and ctrl.takeover_kind == "holding"
    assert ctrl.demo_metadata()["first_step"] == 2


class _RecordingPlanner(_FakePlanner):
    """Keeps every goal pose handed to the motion planner."""

    def __init__(self) -> None:
        super().__init__(True)
        self.goals: list[np.ndarray] = []

    def plan(self, qpos: np.ndarray, goal_pose: np.ndarray, view: CameraView) -> PlanResult:
        self.goals.append(np.array(goal_pose))
        return super().plan(qpos, goal_pose, view)


def _motion(planner: _FakePlanner) -> MotionExecutor:
    return MotionExecutor(planner=planner, robot_spheres=lambda q: np.zeros((1, 4)))


@pytest.mark.parametrize(("gripper", "kind"), [(GRIPPER_OPEN, "grasp"), (GRIPPER_CLOSED, "holding")])
def test_takeover_keeps_the_first_frame_hand_orientation(gripper: float, kind: str) -> None:
    policy = SimpleNamespace(reset=lambda k, i: None, step=lambda obs: StepAction.hold(gripper=gripper))
    planner = _RecordingPlanner()
    ctrl = TakeoverController(
        policy, PickAndPlaceController(_motion(planner), ObjectLocalizer(target_source="sim")), (2, 2)
    )
    ctrl.reset("PutSpoonOnTableClothInScene-v0/e11/0", "put the spoon on the towel")
    truth = SimTruth(
        grasp_object={"center": np.array([0.2, 0.0]), "top": 0.04, "bottom": 0.0},
        place_target={"center": np.array([0.2, 0.1]), "top": 0.03, "bottom": 0.0},
    )
    upright = make_obs(finger_mean=0.025, sim_truth=truth)
    tilted = make_obs(finger_mean=0.025, sim_truth=truth)
    tilted.robot.target_pose[3:] = [np.cos(0.3), np.sin(0.3), 0.0, 0.0]
    ctrl.step(upright)
    ctrl.step(tilted)
    for _ in range(20):
        ctrl.step(tilted)
        if planner.goals:
            break
    assert ctrl.takeover_kind == kind
    np.testing.assert_array_equal(ctrl.planner.motion.home_orientation, upright.robot.target_pose[3:])
    ctrl.planner.inspect_step(tilted, 0)
    for goal in (planner.goals[0], planner.goals[-1]):  # of the takeover and of the inspected move
        np.testing.assert_allclose(goal[3:], upright.robot.target_pose[3:], atol=1e-12)


class _NamedLocalizer:
    """Returns fixed objects by name, each given as (x, y, bottom, top), and keeps each request."""

    sam_model = None

    def __init__(self, **objects: tuple[float, float, float, float]) -> None:
        self.objects = {
            name: LocatedObject(center=np.array([x, y]), top=top, bottom=bottom)
            for name, (x, y, bottom, top) in objects.items()
        }
        self.calls: list[tuple[str, str, int]] = []

    def locate(self, obs, view, name, which, *, step_index=0, **_kw) -> LocatedObject | None:
        self.calls.append((name, which, step_index))
        return self.objects.get(name)


@pytest.mark.parametrize(
    ("spoon", "carrot", "step", "goal_xy"),
    [
        ((0.2, 0.1, 0.03, 0.05), (0.1, 0.0, 0.15, 0.19), 1, (0.3, -0.1)),  # spoon placed, carrot in the hand
        ((0.2, 0.1, 0.15, 0.19), (0.1, -0.02, 0.0, 0.03), 0, (0.2, 0.1)),  # spoon in the hand, above the towel
    ],
)
def test_takeover_continues_with_the_object_in_the_hand(spoon, carrot, step, goal_xy) -> None:
    localizer = _NamedLocalizer(spoon=spoon, carrot=carrot, towel=(0.2, 0.1, 0.0, 0.01), plate=(0.3, -0.1, 0.0, 0.02))
    planner = _RecordingPlanner()
    ctrl = PickAndPlaceController(_motion(planner), localizer, MultiStepRuleTaskPlanner())
    text = "put the spoon on the towel and the carrot on the plate"
    ctrl.reset("TwoStepSpoonAndCarrot-v0/e11/0", text)
    ctrl.first_look(make_obs(text))
    planner.goals.clear()
    hand_xy = (carrot if step else spoon)[:2]
    held = make_obs(text, ee_xyz=(*hand_xy, 0.17), finger_mean=0.025)
    assert ctrl.begin_takeover(held, GRIPPER_CLOSED)["takeover"] == "holding"
    assert ctrl.step_index == step
    assert (ctrl.place is None) == (step == 1)  # the target of the first move is not that of the second
    assert ctrl.hold_offset == pytest.approx(0.02)
    for _ in range(20):
        ctrl.step(held)
        if planner.goals:
            break
    np.testing.assert_allclose(planner.goals[0][:2], goal_xy)


@pytest.mark.parametrize(
    ("spoon", "failure"),
    [
        ({}, "held object not found"),  # hidden by the fingers
        ({"spoon": (0.4, 0.0, 0.0, 0.02)}, None),  # the current move's object has no distance limit
    ],
)
def test_takeover_never_continues_with_a_distant_later_object(spoon, failure) -> None:
    localizer = _NamedLocalizer(**spoon, carrot=(0.3, 0.0, 0.0, 0.02))
    ctrl = PickAndPlaceController(_motion(_FakePlanner()), localizer, MultiStepRuleTaskPlanner())
    text = "put the spoon on the towel and the carrot on the plate"
    ctrl.reset("TwoStepSpoonAndCarrot-v0/e11/0", text)
    ctrl.begin_takeover(make_obs(text, ee_xyz=(0.1, 0.0, 0.17), finger_mean=0.025), GRIPPER_CLOSED)
    assert (ctrl.step_index, ctrl.runtime_failure) == (0, failure)
    assert ctrl.grasp is localizer.objects.get("spoon")


def test_takeover_of_a_single_move_locates_the_held_object_once() -> None:
    localizer = _NamedLocalizer(spoon=(0.2, 0.0, 0.15, 0.19))  # accepted at any distance
    ctrl = PickAndPlaceController(_motion(_FakePlanner()), localizer)
    ctrl.reset("PutSpoonOnTableClothInScene-v0/e11/0", "put the spoon on the towel")
    ctrl.begin_takeover(make_obs(ee_xyz=(0.1, 0.0, 0.17), finger_mean=0.025), GRIPPER_CLOSED)
    assert ctrl.phase == "lift" and ctrl.hold_offset == pytest.approx(0.02)
    assert localizer.calls == [("spoon", "grasp", 0)]


def test_completed_step_check_names_the_step_it_looks_at() -> None:
    placed = {"spoon": (0.2, 0.1, 0.01, 0.03), "carrot": (0.3, 0.0, 0.01, 0.03)}
    localizer = _NamedLocalizer(**placed, towel=(0.2, 0.1, 0.0, 0.01), plate=(0.3, 0.0, 0.0, 0.01))
    ctrl = PickAndPlaceController(_motion(_FakePlanner()), localizer)
    ctrl.steps = [MoveStep("spoon", "towel"), MoveStep("carrot", "plate"), MoveStep("cube", "block")]
    assert ctrl._advance_completed_steps(make_obs()) == 2
    assert localizer.calls == [
        ("spoon", "grasp", 0),
        ("towel", "place", 0),
        ("carrot", "grasp", 1),
        ("plate", "place", 1),
    ]


class _LookalikeSAM:
    """Two similar objects for every prompt. The better score belongs to the one the point does not mark."""

    model_name = "SAM31Model"

    def segment(self, image: np.ndarray, prompt: str, threshold: float = 0.5) -> dict[str, Any]:
        masks = np.zeros((2, *image.shape[:2]), dtype=np.uint8)
        masks[0, 4:14, 4:14] = masks[1, 18:28, 18:28] = 1
        return {"masks": masks, "scores": np.array([0.95, 0.90])}


def test_later_looks_keep_the_marked_lookalike() -> None:
    plan = TaskPlan("vlm", True, [MoveStep("cube", "plate", object_point=(23, 23), target_point=(23, 23))])
    task_planner = SimpleNamespace(source="vlm", plan=lambda key, text, image: plan)
    ctrl = PickAndPlaceController(_motion(_FakePlanner()), ObjectLocalizer(_LookalikeSAM()), task_planner)
    ctrl.reset("StackGreenCubeOnYellowCubeBakedTexInScene-v0/e11/0", "put the cube on the plate")
    obs = make_obs()
    marked = [0.265, 0.065]

    ctrl.first_look(obs)
    np.testing.assert_allclose(ctrl.grasp.center, marked, atol=1e-6)
    ctrl.grasp, ctrl.phase = None, "reopen"
    ctrl._advance_phase(obs)
    np.testing.assert_allclose(ctrl.grasp.center, marked, atol=1e-6)
    ctrl.inspect_step(obs, 0)
    np.testing.assert_allclose([ctrl.grasp.center, ctrl.place.center], [marked, marked], atol=1e-6)
    ctrl.grasp = ctrl.place = None
    ctrl.begin_takeover(obs, GRIPPER_OPEN)
    np.testing.assert_allclose([ctrl.grasp.center, ctrl.place.center], [marked, marked], atol=1e-6)


def test_looking_at_a_later_move_starts_without_the_earlier_failure() -> None:
    planner = _FakePlanner(succeed=False)
    ctrl = PickAndPlaceController(_motion(planner), ObjectLocalizer(_FakeSAM()), MultiStepRuleTaskPlanner())
    obs = make_obs("put the spoon on the towel and the carrot on the plate")
    ctrl.reset("TwoStepSpoonAndCarrot-v0/e11/0", obs.instruction)
    assert ctrl.first_look(obs)["failure"] == "pregrasp plan failed: NoPath"
    planner.succeed = True
    found = ctrl.inspect_step(obs, 1)
    assert found["failure"] is ctrl.stats["failure"] is None
    assert [plan["success"] for plan in found["plans"]] == [True]


def test_contact_on_the_way_is_recorded(tmp_path) -> None:
    motion = MotionExecutor(planner=_FakePlanner(True), robot_spheres=lambda q: np.zeros((1, 4)))
    adapter, asked = _FakeAdapter(max_steps=120), []
    step = adapter.step

    def step_with_contact(*args, **kwargs):
        obs, *rest = step(*args, **kwargs)
        obs.sim_truth.check_transit_contact = lambda holding: asked.append(holding) or holding
        return obs, *rest

    adapter.step = step_with_contact
    ctrl = PickAndPlaceController(motion, ObjectLocalizer(target_source="sim"), RuleTaskPlanner())
    record = evaluate_episode(adapter, ctrl, "PutSpoonOnTableClothInScene-v0", 0, tmp_path, save_video=False)
    assert record.controller["transit_contact"] is True and set(asked) == {True, False}


def test_only_points_of_the_planned_frame_lower_the_sam_threshold() -> None:
    lowered: set[str] = set()

    class _SAM(_LookalikeSAM):
        def segment(self, image: np.ndarray, prompt: str, threshold: float = 0.5) -> dict[str, Any]:
            found = super().segment(image, prompt)
            if threshold == 0.5:  # the marked object appears only below this
                return {key: value[:1] for key, value in found.items()}
            lowered.add(prompt)
            return found

    marks = {"object_point": (23, 23), "target_point": (23, 23)}
    plan = TaskPlan("vlm", True, [MoveStep("cube", "plate", **marks), MoveStep("ball", "bowl", **marks)])
    task_planner = SimpleNamespace(source="vlm", plan=lambda key, text, image: plan)
    obs, held = make_obs(), make_obs(finger_mean=0.025)

    def start() -> PickAndPlaceController:
        ctrl = PickAndPlaceController(_motion(_FakePlanner()), ObjectLocalizer(_SAM()), task_planner)
        ctrl.reset("NovelStackOnPlate-v0/e11/0", "put the cube on the plate and the ball in the bowl")
        return ctrl

    def prompts_lowered_by(call: Callable[..., Any], *args: Any) -> set[str]:
        lowered.clear()
        call(*args)
        return set(lowered)

    ctrl = start()
    assert prompts_lowered_by(ctrl.first_look, obs) == {"cube", "plate"}
    ctrl.phase = "reopen"
    assert prompts_lowered_by(ctrl._advance_phase, obs) == set()
    assert prompts_lowered_by(ctrl.inspect_step, obs, 0) == set()
    assert "cube" not in prompts_lowered_by(ctrl.begin_takeover, obs, GRIPPER_OPEN)
    assert prompts_lowered_by(ctrl.begin_takeover, held, GRIPPER_CLOSED) == set()
    assert prompts_lowered_by(start().begin_takeover, held, GRIPPER_CLOSED) == {"cube", "ball"}


def test_point_from_an_earlier_frame_only_breaks_ties() -> None:
    thresholds: list[float] = []

    class _SAM(_LookalikeSAM):
        def segment(self, image: np.ndarray, prompt: str, threshold: float = 0.5) -> dict[str, Any]:
            thresholds.append(threshold)
            found = super().segment(image, prompt)
            if threshold > 0.03:
                return found
            table = np.zeros((1, *image.shape[:2]), dtype=np.uint8)
            table[0, 14:18, 24:32] = 1
            return {"masks": np.concatenate([found["masks"], table]), "scores": np.append(found["scores"], 0.04)}

    obs = make_obs()
    localizer, view, point = ObjectLocalizer(_SAM()), CameraView(obs.camera), (27, 16)
    moved = localizer.locate(obs, view, "cube", "grasp", point=point, point_is_hint=True)
    assert moved is not None and moved.sam_score == pytest.approx(0.90) and thresholds == [0.5]
    first = localizer.locate(obs, view, "cube", "grasp", point=point)
    assert first is not None and first.sam_score == pytest.approx(0.04)


def test_each_task_planner_reports_its_own_failure() -> None:
    def start(task_planner) -> PickAndPlaceController:
        ctrl = PickAndPlaceController(_motion(_FakePlanner()), ObjectLocalizer(_FakeSAM()), task_planner)
        ctrl.reset("PutSpoonOnTableClothInScene-v0/e11/0", "put the spoon on the towel")
        return ctrl

    def failure(task_planner) -> str:
        return start(task_planner).first_look(make_obs())["failure"]

    def vlm(text: str) -> VlmTaskPlanner:
        return VlmTaskPlanner(SimpleNamespace(generate=lambda images, prompt: {"text": text}))

    marks = SimpleNamespace(decompose_task=lambda text: [text], detect_subtask=lambda **kw: {"target_location": "null"})
    plates = TaskPlan("rule_depth", False, error="plate masks not found")
    depth = SimpleNamespace(source="rule_depth", plan=lambda key, text, image: plates)
    assert failure(vlm('{"feasible": false, "steps": []}')) == "VLM plan: not pick-and-place"
    assert failure(vlm("no")) == "VLM plan: not pick-and-place (no JSON in the answer)"
    assert failure(VpMarksTaskPlanner(marks)) == "VLM marks: no target"
    assert failure(depth) == "rule_depth: plate masks not found"

    ctrl = start(depth)
    ctrl.begin_takeover(make_obs(finger_mean=0.025), GRIPPER_CLOSED)
    assert ctrl.runtime_failure == "takeover: no feasible plan"


@pytest.mark.parametrize(
    ("text", "steps_done"),
    [("put the spoon on the towel", 1), ("lift the spoon", None)],  # the second falls back to the plain rule
)
def test_plain_rule_plans_record_no_step_count(text: str, steps_done: int | None) -> None:
    ctrl = PickAndPlaceController(_motion(_FakePlanner()), ObjectLocalizer(_FakeSAM()), MultiStepRuleTaskPlanner())
    ctrl.reset("PutSpoonOnTableClothInScene-v0/e11/0", text)
    ctrl.first_look(make_obs(text))
    ctrl.phase = "open"
    ctrl._advance_phase(make_obs(text))
    assert ctrl.stats.get("steps_done") == steps_done


def test_marks_planner_splits_compound_instructions_without_a_vlm_answer() -> None:
    vlm = SimpleNamespace(decompose_task=lambda text: [], detect_subtask=lambda **kw: {"target_object": "x"})
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    parts = {
        task: VpMarksTaskPlanner(vlm).plan("k", spec.default_instruction, image).metadata["vp_subtasks"]
        for task, spec in TASKS.items()
    }
    assert {task: found for task, found in parts.items() if len(found) > 1} == {
        "TwoStepSpoonAndCarrot-v0": ["put the spoon on the towel", "the carrot on the plate"],
        "NovelStackOnPlate-v0": ["put the yellow cube on the plate", "then stack the green cube on it"],
        "NovelThreeStep-v0": [
            "put the spoon on the towel",
            "the carrot on the plate",
            "the green cube on the yellow cube",
        ],
    }


def test_gripper_holds_from_the_minimum_grip_width() -> None:
    assert gripper_holds(MIN_GRIP_M, GRIPPER_CLOSED)
    assert not gripper_holds(np.nextafter(MIN_GRIP_M, 0.0), GRIPPER_CLOSED)
    assert not gripper_holds(MIN_GRIP_M, GRIPPER_OPEN)
