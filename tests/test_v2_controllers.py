"""Tests for vpvla.controllers and vpvla.sim.evaluator (pure CPU, no simulator required)."""

from __future__ import annotations

import json
import threading
import urllib.request
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from vpvla.controllers import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    AgentController,
    CameraObservation,
    CameraView,
    FrameExporter,
    FrontierRelay,
    HttpRelay,
    MimicPolicyController,
    MotionExecutor,
    ObjectLocalizer,
    Observation,
    PickAndPlaceController,
    PlanResult,
    RobotState,
    RuleTaskPlanner,
    SavedAnswers,
    SavedAnswersTaskPlanner,
    SelectorController,
    SimTruth,
    StepAction,
    TakeoverController,
    TwoModelASM,
    VlmTaskPlanner,
    VpMarksTaskPlanner,
    VpvlaPolicyController,
    scripted_reach,
)
from vpvla.controllers.frontier import collect_answers, make_relay_server, read_frames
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
from vpvla.controllers.task_planners import parse_vlm_plan, vlm_plan_prompt
from vpvla.controllers.vpvla_policy import AdaptiveEnsembler, euler_xyz_to_axangle, unnormalize_actions
from vpvla.schema import EpisodeRecord, append_episode, load_episodes
from vpvla.services.mimic_video import CONTROL_MODE, MimicRpcClient, MimicSessions
from vpvla.services.rpc import RpcClient, packb, unpackb
from vpvla.sim.evaluator import evaluate_episode
from vpvla.sim.timing import ModelMeter


def _make_obs(
    ee_pos=(0.1, 0.0, 0.2),
    finger_mean: float = 0.037,
    instruction: str = "put the spoon on the towel",
    step_info: dict[str, Any] | None = None,
    sim_truth: SimTruth | None = None,
) -> Observation:
    h, w = 32, 32
    rgb = np.full((h, w, 3), 100, dtype=np.uint8)
    depth = np.full((h, w), 0.5, dtype=np.float64)
    intrinsic = np.array([[50.0, 0.0, 16.0], [0.0, 50.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    base_from_cam = np.eye(4, dtype=np.float64)
    base_from_cam[:3, 3] = [0.2, 0.0, 0.0]
    pose = np.array([*ee_pos, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    qpos = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, finger_mean, finger_mean], dtype=np.float64)
    return Observation(
        rgb=rgb,
        camera=CameraObservation(rgb=rgb, depth=depth, intrinsic=intrinsic, base_from_cam=base_from_cam),
        robot=RobotState(
            qpos=qpos,
            target_pose=pose.copy(),
            ee_pose=pose.copy(),
            finger_mean=finger_mean,
            control_mode=CONTROL_MODE,
        ),
        instruction=instruction,
        step_info=step_info,
        sim_truth=sim_truth,
    )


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
        return _make_obs(ee_pos=tuple(self.pos), finger_mean=self.finger, instruction=inst, sim_truth=truth)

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
        obs = _make_obs(
            ee_pos=tuple(self.pos),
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

    obs = _make_obs()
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
    act = pol.step(_make_obs())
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
    m_act = mpol.step(_make_obs())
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
        _make_obs(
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
    assert fit_two_model(load_episodes(p_dir), np.zeros(12)).describe()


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
    ctrl.step(_make_obs(finger_mean=0.025, sim_truth=truth))
    ctrl.step(_make_obs(finger_mean=0.025, sim_truth=truth))
    assert ctrl.phase == "policy"
    ctrl.step(_make_obs(finger_mean=0.025, sim_truth=truth))
    assert ctrl.phase == "planner" and ctrl.takeover_kind == "holding"
    assert ctrl.demo_metadata()["first_step"] == 2


def test_agent_frontier_frames_answers_and_relay(tmp_path) -> None:
    # 1. AgentController sharing MotionExecutor with scripted_reach
    motion = MotionExecutor(planner=_FakePlanner(True), robot_spheres=lambda q: np.zeros((1, 4)))
    agent = AgentController(motion, scripted_reach(), tmp_path / "agent_run")
    adapter = _FakeAdapter(max_steps=60)
    rec = evaluate_episode(
        adapter,
        agent,
        "PutSpoonOnTableClothInScene-v0",
        0,
        tmp_path / "agent_run",
        save_video=False,
    )
    assert rec.controller["mode"] == "agent"
    assert rec.controller["end"] == "done"
    assert (tmp_path / "agent_run" / "transcripts").is_dir()

    # 2. FrameExporter -> collect_answers -> SavedAnswersTaskPlanner
    frames_dir = tmp_path / "frames_run"
    exporter = FrameExporter(frames_dir)
    obs0 = adapter.reset(0)
    exporter.reset("PutSpoonOnTableClothInScene-v0/e18/0", obs0.instruction)
    assert exporter.step(obs0).terminate is True
    frames = read_frames(frames_dir)
    assert len(frames) == 1

    ans_path = tmp_path / "answers.jsonl"
    fake_msg = SimpleNamespace(
        content=[
            SimpleNamespace(
                type="text",
                text=(
                    '{"feasible": true, "steps": [{"object": "spoon", "object_point": [500, 500], '
                    '"target": "towel", "target_point": [500, 500]}]}'
                ),
            )
        ],
        stop_reason="end_turn",
        model="claude-mythos-5-2",
        id="msg_1",
        usage=SimpleNamespace(
            input_tokens=100, output_tokens=20, cache_creation_input_tokens=0, cache_read_input_tokens=0
        ),
    )
    counts = collect_answers(frames, ans_path, lambda kw: fake_msg, (RuntimeError,), log=lambda _: None)
    assert counts["asked"] == 1
    saved = SavedAnswers(ans_path)
    plan = SavedAnswersTaskPlanner(saved).plan("PutSpoonOnTableClothInScene-v0/e18/0", obs0.instruction, obs0.rgb)
    assert plan.feasible and plan.steps[0].object_name == "spoon"

    # 3. FrontierRelay + HttpRelay over loopback HTTP
    relay = FrontierRelay(
        ask=lambda req: {
            "id": "msg_r",
            "model": req["model"],
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "ok"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        },
        errors=(RuntimeError,),
        log_path=tmp_path / "relay.jsonl",
        limit_usd=10.0,
    )
    server = make_relay_server(relay, port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        http_client = HttpRelay(f"127.0.0.1:{port}", tries=1)
        reply = http_client(
            {
                "model": "claude-mythos-5-2",
                "output_config": {"effort": "high"},
                "messages": [{"role": "user", "content": "hi"}],
            }
        )
        assert reply["id"] == "msg_r"
        # Bad model rejected with 400
        req_bad = urllib.request.Request(
            f"http://127.0.0.1:{port}/",
            data=json.dumps({"model": "wrong", "output_config": {"effort": "high"}, "messages": []}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req_bad)
        assert exc_info.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
    assert vlm_plan_prompt("x")
