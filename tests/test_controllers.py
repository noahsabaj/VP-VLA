"""Tests for vpvla.controllers and vpvla.sim.evaluator (pure CPU, no simulator required)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import (
    KEY,
    FixedObjects,
    FixedSam,
    PolicyServers,
    Robot,
    StraightMplib,
    make_frame,
    make_planner,
    make_selector,
    play,
    rpc_server,
)

from vpvla.config import EvalConfig, LayoutConfig, NoiseConfig
from vpvla.controllers.base import (
    GRIPPER_CLOSED,
    Episode,
    Frame,
    Move,
    Point,
    Ref,
    Session,
    SimTruth,
    StepAction,
)
from vpvla.controllers.geometry import (
    CameraView,
    corridor_points,
    depth_roughness,
    ee_delta_action,
    interpolate_poses,
    mat_to_pose,
    pose_to_mat,
    resample_poses,
    rotate_z_quat,
)
from vpvla.controllers.perception import ObjectLocalizer
from vpvla.controllers.selector import (
    TrainingPair,
    TwoModelASM,
    first_look,
    fit_two_model,
    train_two_model_from_runs,
)
from vpvla.controllers.task_planners import RuleTaskPlanner, TaskPlan, VlmTaskPlanner, parse_vlm_plan
from vpvla.scenes import DepthNoise, RGBNoise, get_task
from vpvla.schema import EpisodeRecord, append_episode, load_episodes
from vpvla.services.policy import PolicyClient
from vpvla.sim import evaluator
from vpvla.sim.evaluator import evaluate_episode
from vpvla.sim.timing import METER

SPOON_TASK = "PutSpoonOnTableClothInScene-v0"
SPOON = Move(0, Ref("spoon"), Ref("towel"))
CARROT = Move(1, Ref("carrot"), Ref("plate"))
# (x, y, bottom, top) of the objects in meters
TABLE = {"spoon": (0.2, 0.0, 0.0, 0.04), "towel": (0.2, 0.1, 0.0, 0.03)}


@pytest.mark.parametrize("first", ["vpvla.controllers.selector", "vpvla.training.demos"])
def test_controllers_do_not_depend_on_the_training_package(first: str) -> None:
    code = f"import sys, {first}\nassert {first!r}.startswith('vpvla.training') or 'vpvla.training' not in sys.modules"
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-c", code], cwd=root, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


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

    view = CameraView(make_frame().look())
    pts = view.pixel_points()
    assert pts.shape == (32, 32, 3)
    assert depth_roughness(view.depth, np.ones((32, 32), dtype=bool)) == pytest.approx(0.0)
    assert corridor_points(np.array([[0.15, 0.0, 0.2]]), np.array([0.0, 0.0, 0.2]), np.array([0.3, 0.0, 0.2])) == 1


def _episode(instruction: str = "put the spoon on the towel", **frame: Any) -> Episode:
    return Episode(KEY, instruction, make_frame(**frame))


def test_task_planners() -> None:
    episode = _episode(size=100)
    (rule,) = RuleTaskPlanner().plan(episode).moves
    assert (rule.index, rule.object, rule.target) == (0, Ref("spoon"), Ref("towel"))
    assert RuleTaskPlanner().plan(_episode("lift the spoon")).moves == (Move(0, Ref("spoon"), None),)

    raw = (
        '{"feasible": true, "steps": [{"object": "the carrot", "object_point": [500, 500], '
        '"target": "a plate", "target_point": [100, 200]}]}'
    )
    asked = []
    vlm = SimpleNamespace(generate=lambda images, prompt: asked.append((images, prompt)) or {"text": raw})
    plan = VlmTaskPlanner(vlm).plan(episode)
    (move,) = plan.moves
    assert (move.object.phrase, move.target.phrase) == ("carrot", "plate")
    # Pixels of the first frame, which the points name in thousandths of its size.
    assert move.object.point == pytest.approx((49.5, 49.5, 0)) and move.target.point == pytest.approx((9.9, 19.8, 0))
    assert asked[0][0][0] is episode.first.rgb and episode.instruction in asked[0][1]
    assert plan.outcome() == {"task_source": "vlm", "vlm_plan_feasible": True}
    step = {"object": "carrot", "target": "plate", "object_point": (49.5, 49.5), "target_point": (9.9, 19.8)}
    assert plan.record()["vlm_plan"] == {"feasible": True, "steps": [step], "error": None}
    assert plan.record()["vlm_plan_text"] == raw


@pytest.mark.parametrize("name", ["null", "None", " NULL ", "", None])
def test_a_plan_without_a_name_has_no_moves(name: str | None) -> None:
    for step in ({"object": "carrot", "target": name}, {"object": name, "target": "plate"}):
        text = json.dumps({"feasible": True, "steps": [step]})
        assert parse_vlm_plan(text, 32, 32) == ((), "a step has no object or no target")


# ---- The episode loop -------------------------------------------------------


class _Table:
    """The simulator's part of an evaluation, with the stand-in arm on an empty table. Ending counts as success."""

    def __init__(self, robot: Robot | None = None, *, succeed: bool = True, max_steps: int = 200) -> None:
        self.robot, self.succeed, self.max_steps = robot or Robot(), succeed, max_steps
        self.spec = get_task(SPOON_TASK)

    def reset(
        self, episode_id: int, key: str, layout_seed: int | None, instruction: str | None, cameras: Any
    ) -> Episode:
        self.cameras = cameras
        return Episode(key, instruction or "put the spoon on the towel", self.robot.frame)

    def step(self, action: StepAction) -> tuple[Frame, bool, bool, dict[str, Any]]:
        frame, done = self.robot.execute(action), action.terminate and self.succeed
        return frame, done, frame.step >= self.max_steps, {"episode_stats": {"spoon_on_towel": np.bool_(done)}}

    def layout_truth(self, episode_id: int) -> dict[str, Any]:
        return {"source_xy": [0.2, 0.0], "target_xy": [0.2, 0.1], "source_yaw": 0.0}


def _evaluate(table: _Table, controller: Any, out: Path, **settings: Any) -> EpisodeRecord:
    spec = EvalConfig("x", layouts=LayoutConfig.parse("iid16"), **settings)
    return evaluate_episode(table, controller, spec, 0, out, bank=None, recorder=None, energy=None)


def test_pick_and_place_end_to_end_via_evaluator(tmp_path, monkeypatch) -> None:
    filmed: list[tuple[str, int]] = []
    monkeypatch.setattr(evaluator, "_write_video", lambda path, frames: filmed.append((path.name, len(frames))))
    record = _evaluate(_Table(), make_planner(localizer=FixedObjects(**TABLE)), tmp_path)
    assert record.success is True and record.episode_key == f"{SPOON_TASK}/e16/0"
    assert record.episode_stats == {"spoon_on_towel": True}
    assert record.controller["failure"] is None and record.controller["task_source"] == "rule"
    (session,) = record.controller["sessions"]
    assert (session["driver"], session["move"], session["first_step"]) == ("planner", 0, 0)
    assert session["placed"] and session["steps"] == record.steps
    assert filmed == [("ep_0000_success.mp4", record.steps + 1)]
    (stored,) = load_episodes(tmp_path)
    assert (stored.schema_version, stored.controller["sessions"][0]["placed"]) == (3, True)
    assert stored.depth_faults == {"target_depth_missing": False}


class _Metered:
    """Ends after two steps. Every step and the closing request count as one model call."""

    def start(self, episode: Episode) -> Session:
        return _Metered()

    def step(self, frame: Frame) -> StepAction:
        METER.record_call("vla", 0.01)
        return StepAction.hold(terminate=frame.step == 1)

    def result(self) -> dict[str, Any]:
        METER.record_call("vla", 0.2)
        return {"driver": "test"}


def test_model_calls_cover_the_same_window_as_wall_time(tmp_path) -> None:
    METER.record_call("vla", 5.0)  # of an earlier episode
    record = _evaluate(_Table(), _Metered(), tmp_path, save_videos=False)
    assert record.steps == 2
    assert record.model_calls == {"vla": {"calls": 2, "seconds": pytest.approx(0.02)}}
    assert record.controller == {"sessions": [{"driver": "test"}]}  # a policy that drives alone


def test_failed_video_leaves_the_episode_to_be_resumed(tmp_path, monkeypatch) -> None:
    def partial_write(path: Path, frames: list[np.ndarray]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"cut")
        raise RuntimeError("ffmpeg missing")

    monkeypatch.setattr(evaluator, "_write_video", partial_write)
    with pytest.raises(RuntimeError, match="ffmpeg missing"):
        _evaluate(_Table(), _Metered(), tmp_path)
    assert load_episodes(tmp_path, allow_missing=True) == []

    monkeypatch.setattr(evaluator, "_write_video", lambda path, frames: path.write_bytes(b"mp4"))
    _evaluate(_Table(succeed=False), _Metered(), tmp_path)
    assert [r.success for r in load_episodes(tmp_path)] == [False]
    videos = [p for p in (tmp_path / "videos").rglob("*") if p.is_file()]
    assert [p.name for p in videos] == ["ep_0000_failure.mp4"]


def test_each_episode_has_cameras_of_its_own(tmp_path) -> None:
    table, noise = _Table(), NoiseConfig(depth="harsh", rgb="harsh")
    spec = EvalConfig("x", layouts=LayoutConfig.parse("iid16"), noise=noise, save_videos=False)
    for episode_id in (0, 1):
        evaluate_episode(table, _Metered(), spec, episode_id, tmp_path, bank=None, recorder=None, energy=None)
        key = f"{SPOON_TASK}/e16/{episode_id}"
        np.testing.assert_array_equal(table.cameras.depth.pose_error, DepthNoise("harsh", key).pose_error)
        np.testing.assert_array_equal(table.cameras.rgb.gain, RGBNoise("harsh", key).gain)
        table.robot = Robot()


def test_an_episode_ends_at_its_step_limit(tmp_path) -> None:
    record = _evaluate(_Table(max_steps=7), make_planner(SPOON), tmp_path, save_videos=False)
    assert (record.steps, record.success, record.controller["sessions"][0]["steps"]) == (7, False, 7)


def test_vpvla_policy_asks_its_server() -> None:
    asked = []

    def answer(req: dict[str, Any]) -> dict[str, Any]:
        asked.append([example["lang"] for example in req["examples"]])
        return {"ok": True, "data": {"normalized_actions": np.zeros((1, 4, 7), dtype=np.float32)}}

    with rpc_server(answer) as path:
        policy = replace(PolicyServers(0.0).policy(), client=PolicyClient(path))
        (action,), _ = play(policy, Robot(), "put spoon on towel", steps=1)
    assert action.gripper == GRIPPER_CLOSED  # normalized 0.0 < 0.5 -> 0 -> -1.0
    assert len(asked) == 1 and len(asked[0]) == 1 and asked[0][0].endswith("put spoon on towel")


# ---- The selector's model ---------------------------------------------------


def test_selector_training_and_meta_controller(tmp_path) -> None:
    p_dir = tmp_path / "planner_run"
    v_dir = tmp_path / "vla_run"
    task = SPOON_TASK

    def look(ok: bool, turn: float) -> dict[str, Any]:
        plan = {"success": ok, "ee_path_length": 0.3, "ee_straight_length": 0.25}
        features = {"grasp_turn_rad": turn, "grasp_reach_m": 0.2}
        # The first session of the episode decides. A later move has other values.
        sessions = [{"plans": [plan], "features": features}, {"plans": [{"success": not ok}], "features": {}}]
        return {"task_source": "rule", "vlm_plan_feasible": True, "sessions": sessions}

    for i in range(12):
        ok = i % 2 == 0
        trial = EpisodeRecord(f"{task}/e11/{i}", task, i, 11, True, "put spoon on towel", ok, 20, 1.0)
        append_episode(p_dir, replace(trial, controller=look(ok, 0.1 if ok else 1.4)))
        append_episode(v_dir, replace(trial, success=not ok))

    asm = train_two_model_from_runs([TrainingPair(p_dir, (v_dir,))])
    loaded = TwoModelASM.load(asm.save(tmp_path / "asm.json"))
    assert loaded.decide(first_look(look(True, 0.1)), task, "")["choice"] == "planner"
    assert loaded.decide(first_look(look(False, 1.4)), task, "")["choice"] == "vla"

    # The selector starts the policy on the first frame when the planner finds no way.
    servers = PolicyServers(1.0)
    selector = make_selector(make_planner(mplib=StraightMplib(0)), servers.policy(), per_move=False)
    actions, record = play(
        replace(selector, asm=loaded), Robot(), "put the spoon on the towel", f"{task}/e11/0", steps=3
    )
    assert record["routes"][0]["choice"] == "vla" and len(servers.examples) == len(actions) == 3
    assert [(s["driver"], s["steps"]) for s in record["sessions"]] == [("planner", 0), ("vpvla", 3)]
    assert record["failure"] == "pregrasp plan failed: NoPath"
    records = load_episodes(p_dir)
    assert fit_two_model(records, np.zeros(12)).describe()

    # A candidate must be recorded in at least one training episode
    records[0].controller["sessions"][0]["features"]["grasp_valid_depth_frac"] = 0.4
    found = fit_two_model(records, np.zeros(12), planner_candidates=[["plan_time", "grasp_valid_depth_frac"]])
    assert found.planner.features == ["plan_time", "grasp_valid_depth_frac"]
    with pytest.raises(ValueError, match=r"candidate feature grasp_valid_dept_frac$"):
        fit_two_model(records, np.zeros(12), planner_candidates=[["plan_ok"], ["plan_ok", "grasp_valid_dept_frac"]])


def test_selector_training_refuses_records_of_an_older_format(tmp_path) -> None:
    old = {"mode": "planner", "task_source": "rule", "plans": [{"success": True}], "features": {}}
    record = EpisodeRecord(KEY, SPOON_TASK, 0, 11, True, "put spoon on towel", True, 20, 1.0, controller=old)
    for folder in ("planner", "vla"):
        append_episode(tmp_path / folder, record)
    with pytest.raises(ValueError, match="older record format"):
        train_two_model_from_runs([TrainingPair(tmp_path / "planner", (tmp_path / "vla",))])


# ---- The planner's looks ----------------------------------------------------


class _LookalikeSam(FixedSam):
    """Two similar objects for every phrase. The better score belongs to the one the point does not mark.

    `below` is the threshold from which on SAM returns the marked one.
    """

    def __init__(self, below: float = 0.5) -> None:
        super().__init__()
        self.below = below
        self.lowered: set[str] = set()

    def segment(self, image: np.ndarray, phrase: str, *, threshold: float = 0.5, **_kw: Any) -> dict[str, Any]:
        masks = np.zeros((2, *image.shape[:2]), dtype=np.uint8)
        masks[0, 4:14, 4:14] = masks[1, 18:28, 18:28] = 1
        if threshold < 0.5:
            self.lowered.add(phrase)
        found = 2 if threshold <= self.below else 1
        return {"masks": masks[:found], "scores": np.array([0.95, 0.90])[:found]}


MARK = Point(23, 23, step=0)
MARKED_XY = [0.265, 0.065]  # meters, of the block that MARK lies on
MARKED = Move(0, Ref("cube", MARK), Ref("plate", MARK))


def _planner_move(planner: Any, *moves: Move, frame: Frame, episode: Episode | None = None) -> dict[str, Any]:
    """What a later look of per-move routing finds."""
    return planner.start_move(episode or _episode(), frame, moves, describe=True).result()


def test_retries_and_later_moves_keep_the_marked_lookalike() -> None:
    mplib = StraightMplib()
    planner = make_planner(MARKED, mplib=mplib, localizer=_LookalikeSam())
    _, record = play(planner, Robot(0.002, 0.025))  # the first grasp misses
    (session,) = record["sessions"]
    assert session["grasp_retries"] == 1 and session["placed"]
    first, retry, place = (goal[:2] for goal in mplib.goals)
    np.testing.assert_allclose(first, MARKED_XY, atol=1e-6)
    np.testing.assert_allclose(retry - session["retry_offsets_xy"][0], MARKED_XY, atol=1e-6)
    np.testing.assert_allclose(place, MARKED_XY, atol=1e-6)
    assert [f["covers_point"] for f in session["sam"]] == [True] * 4

    later = _planner_move(planner, replace(MARKED, index=1), frame=make_frame(40))
    np.testing.assert_allclose(mplib.goals[-1][:2], MARKED_XY, atol=1e-6)
    assert [(f["which"], f["score"], f["covers_point"]) for f in later["sam"]] == [
        ("grasp", 0.90, True),
        ("place", 0.90, True),
    ]


def test_only_points_of_the_frame_they_mark_lower_the_sam_threshold() -> None:
    sam = _LookalikeSam(below=0.3)  # the marked object appears only below the first threshold
    second = Move(1, Ref("ball", MARK), Ref("bowl", MARK))
    planner = make_planner(MARKED, second, localizer=sam)
    robot, episode = Robot(0.002, 0.025), _episode()
    session = planner.start(episode)
    assert sam.lowered == {"cube", "plate"}
    lowered = {}
    for _ in range(250):  # the first move with a missed grasp, and then the second move
        sam.lowered.clear()
        action = session.step(robot.frame)
        if sam.lowered:
            lowered[robot.frame.step] = set(sam.lowered)
        robot.execute(action)
        if action.terminate:
            break
    # A retried or later grasp may be of an object that has moved. A target counts as exact once the object is lifted.
    assert list(lowered.values()) == [{"plate"}, {"bowl"}]
    first, later = session.result()["sessions"]
    assert first["grasp_retries"] == 1 and first["placed"] and later["placed"]
    sam.lowered.clear()
    _planner_move(planner, MARKED, frame=make_frame(9))
    assert sam.lowered == set()


def test_point_from_an_earlier_frame_only_breaks_ties() -> None:
    thresholds: list[float] = []

    class Sam(_LookalikeSam):
        def segment(self, image: np.ndarray, phrase: str, *, threshold: float = 0.5, **_kw: Any) -> dict[str, Any]:
            thresholds.append(threshold)
            found = super().segment(image, phrase)
            if threshold > 0.03:
                return found
            table = np.zeros((1, *image.shape[:2]), dtype=np.uint8)
            table[0, 14:18, 24:32] = 1
            return {"masks": np.concatenate([found["masks"], table]), "scores": np.append(found["scores"], 0.04)}

    localizer, frame, cube = ObjectLocalizer(Sam(), None, EvalConfig("x")), make_frame(5), Ref("cube", Point(27, 16, 0))
    options: dict[str, Any] = {"truth": None, "features": None, "sam_log": []}
    moved = localizer.locate(frame, CameraView(frame.look()), cube, "grasp", **options)
    assert moved is not None and moved.sam_score == pytest.approx(0.90) and thresholds == [0.5]
    exact = localizer.locate(frame, CameraView(frame.look()), cube.seen_at(5), "grasp", **options)
    assert exact is not None and exact.sam_score == pytest.approx(0.04)
    assert cube.point == (27, 16, 0)


def test_looking_at_a_later_move_starts_without_the_earlier_failure() -> None:
    planner = make_planner(SPOON, CARROT, mplib=StraightMplib(0))
    first = planner.start(_episode()).result()["sessions"][0]
    assert first["failure"] == "pregrasp plan failed: NoPath"
    later = _planner_move(planner, CARROT, frame=make_frame(30))
    assert later["failure"] is None and [plan["success"] for plan in later["plans"]] == [True]
    assert (later["move"], later["first_step"]) == (1, 30) and first["failure"] == "pregrasp plan failed: NoPath"


def test_each_task_planner_reports_its_own_failure() -> None:
    def played(task_planner: Any) -> tuple[list[StepAction], dict[str, Any]]:
        return play(replace(make_planner(), task_planner=task_planner), Robot())

    def failure(text: str) -> str:
        actions, record = played(VlmTaskPlanner(SimpleNamespace(generate=lambda images, prompt: {"text": text})))
        assert [a.terminate for a in actions] == [True] and not record["vlm_plan_feasible"] and not record["sessions"]
        return record["failure"]

    assert failure('{"feasible": false, "steps": []}') == "VLM plan: not pick-and-place"
    assert failure("no") == "VLM plan: not pick-and-place (no JSON in the answer)"
    plan = TaskPlan("other", (), "plate masks not found")
    assert played(SimpleNamespace(source="other", plan=lambda episode: plan))[1]["failure"] == "plate masks not found"


# ---- The planner's motions --------------------------------------------------


def test_each_episode_seeds_mplib_with_its_key() -> None:
    mplib = StraightMplib()
    planner = make_planner(SPOON, mplib=mplib)
    for key in ("TwoStepSpoonAndCarrot-v0/e5/0", "CarrotOnNearPlate-v0/e5/0", "TwoStepSpoonAndCarrot-v0/e5/0"):
        play(planner, Robot(), key=key)
    assert mplib.seeds == [1115061642, 506798025, 1115061642]  # as in the recorded runs


def _heights_at_release(**objects: tuple[float, float, float, float]) -> tuple[float, float]:
    """Heights of the hand when it reaches the target and when it opens above it."""
    mplib, robot = StraightMplib(), Robot()
    session = make_planner(SPOON, mplib=mplib, localizer=FixedObjects(**objects)).start(_episode())
    while True:
        action = session.step(robot.frame)
        if len(mplib.goals) == 2 and not action.closed:
            return mplib.goals[1][2], robot.frame.robot.ee_pose[2]
        robot.execute(action)


def test_a_high_grasp_is_released_without_lowering() -> None:
    arrived, opened = _heights_at_release(**TABLE)
    assert opened == pytest.approx(0.03 + 0.02 + 0.01) and arrived > opened + 0.03
    # The object hangs so far below the hand that it is below its place on the target already.
    arrived, opened = _heights_at_release(spoon=(0.2, 0.0, 0.0, 0.1), towel=(0.2, 0.1, 0.0, 0.08))
    assert opened == pytest.approx(arrived) and opened < 0.08 + 0.05 + 0.01 - 1e-6


def test_later_moves_keep_the_first_frame_hand_orientation() -> None:
    mplib, upright = StraightMplib(), [1.0, 0.0, 0.0, 0.0]
    objects = {**TABLE, "carrot": (0.3, 0.0, 0.0, 0.04), "plate": (0.3, 0.1, 0.0, 0.03)}
    planner = make_planner(SPOON, CARROT, mplib=mplib, localizer=FixedObjects(**objects))
    episode = _episode(ee_quat=upright)
    planner.start(episode)
    tilted = Robot(ee_quat=(np.cos(0.3), np.sin(0.3), 0.0, 0.0))  # as a policy may leave the hand
    move = planner.start_move(episode, replace(tilted.frame, step=30), (CARROT,), describe=True)
    while len(mplib.goals) < 3:
        tilted.execute(move.step(tilted.frame))
    for goal in mplib.goals:
        np.testing.assert_allclose(goal[3:], upright, atol=1e-12)


def test_a_retried_grasp_moves_along_the_object() -> None:
    long = np.column_stack([np.linspace(-0.04, 0.04, 40), np.linspace(-0.005, 0.005, 40)])
    objects = FixedObjects(**TABLE)
    objects.objects["spoon"].points_xy = long + np.array([0.2, 0.0])
    mplib = StraightMplib()
    _, record = play(make_planner(SPOON, mplib=mplib, localizer=objects), Robot(0.002))
    (session,) = record["sessions"]
    ((along, across),) = session["retry_offsets_xy"]
    assert 0.012 < abs(along) <= 0.015 and 0 < across / along < 0.2
    np.testing.assert_allclose(mplib.goals[1][:2] - mplib.goals[0][:2], [along, across], atol=1e-12)
    # One retry for each move, and then the episode ends.
    assert session["grasp_retries"] == 1 and record["failure"] == session["failure"] == "grasp missed"
    assert session["grip_after_lift"] == [0.002, 0.002] and not session["placed"]


def test_the_carried_object_is_no_obstacle() -> None:
    nearest: list[float] = []

    class Mplib(StraightMplib):
        def plan(self, qpos: np.ndarray, goal: np.ndarray, view: CameraView) -> Any:
            nearest.append(float(np.linalg.norm(view.obstacle_cloud() - qpos[:3], axis=1).min()))
            return super().plan(qpos, goal, view)

    # The picture shows a surface at 50 cm. The hand starts there, and it lifts the spoon to that height.
    objects = FixedObjects(spoon=(0.2, 0.0, 0.40, 0.44), towel=(0.2, 0.1, 0.40, 0.43))
    play(make_planner(SPOON, mplib=Mplib(), localizer=objects), Robot(ee_xyz=(0.2, 0.0, 0.5)))
    assert nearest[0] < 0.01 and nearest[1] == pytest.approx(0.08, abs=0.01)


def test_every_move_may_retry_its_grasp_once() -> None:
    objects = FixedObjects(**TABLE, carrot=(0.3, 0.0, 0.0, 0.04), plate=(0.3, 0.1, 0.0, 0.03))
    _, record = play(make_planner(SPOON, CARROT, localizer=objects), Robot(0.002, 0.025, 0.002, 0.025))
    assert [(s["grasp_retries"], s["placed"]) for s in record["sessions"]] == [(1, True), (1, True)]


def test_a_later_move_of_the_planner_alone_looks_only_for_its_object() -> None:
    _, record = play(make_planner(SPOON, CARROT), Robot())
    first, second = record["sessions"]
    assert [f["name"] for f in first["sam"]] == ["spoon", "towel", "towel"] and first["features"]
    assert [f["name"] for f in second["sam"]] == ["carrot", "plate"] and second["features"] == {}


def test_the_hand_rests_while_the_fingers_move_and_the_next_way_is_planned() -> None:
    actions, _ = play(make_planner(SPOON, localizer=FixedObjects(**TABLE)), Robot())
    moving = "".join("m" if np.linalg.norm(a.world_vector) > 1e-9 else "c" if a.closed else "o" for a in actions)
    # Six steps each: five for the fingers, and one more while the lift or the next move is planned. Then the end.
    assert re.fullmatch("m+c{6}m+o{6}o", moving)


@pytest.mark.parametrize(("follow", "settled"), [(1.0, 0), (0.6, 1), (0.05, 3)])
def test_the_hand_gets_up_to_three_steps_to_arrive(follow: float, settled: int) -> None:
    class Lagging(Robot):
        """The target of the arm's controller arrives, and the hand covers only a part of its way in each step."""

        def execute(self, action: StepAction) -> Frame:
            before = self.frame.robot
            target = before.target_pose[:3] + action.world_vector
            hand = before.ee_pose[:3] + follow * (target - before.ee_pose[:3])
            frame, still = super().execute(action), before.ee_pose[3:]
            robot = replace(frame.robot, ee_pose=np.r_[hand, still], target_pose=np.r_[target, still])
            self.frame = replace(frame, robot=robot)
            return self.frame

    robot, steps = Lagging(ee_xyz=(0.1, 0.0, 0.1)), 0
    session = make_planner(SPOON, localizer=FixedObjects(**TABLE)).start(_episode(ee_xyz=(0.1, 0.0, 0.1)))
    while robot.frame.robot.target_pose[2] >= 0.1 - 1e-9:  # above the object, before the way down
        robot.execute(session.step(robot.frame))
        steps += 1
    assert steps - 1 == 5 + settled  # 10 cm in steps of 2 cm


def test_a_retry_grasps_lower() -> None:
    robot = Robot(0.002)
    actions, _ = play(make_planner(SPOON, localizer=FixedObjects(**TABLE)), robot)
    heights = np.cumsum([0.2, *(a.world_vector[2] for a in actions)])
    closed = [heights[i] for i in range(1, len(actions)) if actions[i].closed and not actions[i - 1].closed]
    np.testing.assert_allclose(closed, [0.02, 0.015], atol=1e-9)


def test_a_plan_of_one_row_takes_one_step() -> None:
    class Arrived(StraightMplib):
        """The hand is already there, so the path is only its start."""

        def plan(self, qpos: np.ndarray, goal: np.ndarray, view: CameraView) -> Any:
            return replace(super().plan(qpos, goal, view), path=np.r_[goal[:3], np.zeros(3)][None])

    above = (0.2, 0.0, 0.10)
    actions, record = play(
        make_planner(SPOON, mplib=Arrived(), localizer=FixedObjects(**TABLE)), Robot(ee_xyz=above), steps=3
    )
    assert record["sessions"][0]["plans"][0]["joint_path_length"] == 0.0
    np.testing.assert_array_equal(actions[0].world_vector, 0.0)
    np.testing.assert_allclose(actions[1].world_vector, [0.0, 0.0, -0.02])  # already on the way down


def test_contact_on_the_way_is_recorded(tmp_path) -> None:
    asked: list[bool] = []
    truth = SimTruth(None, None, lambda carrying: asked.append(carrying) or carrying)
    objects = FixedObjects(**TABLE, carrot=(0.3, 0.0, 0.0, 0.04), plate=(0.3, 0.1, 0.0, 0.03))
    record = _evaluate(_Table(Robot(truth=truth)), make_planner(localizer=objects), tmp_path, save_videos=False)
    assert record.controller["sessions"][0]["transit_contact"] is True and set(asked) == {True, False}
    first = len(asked)
    _, both = play(make_planner(SPOON, CARROT, localizer=objects), Robot(truth=truth))
    # Only the simulator's own pair counts, which is that of the first move.
    assert [s["transit_contact"] for s in both["sessions"]] == [True, False] and len(asked) == 2 * first


def test_errors_against_the_simulator_are_recorded_for_its_own_pair() -> None:
    def box(x: float, y: float) -> dict[str, Any]:
        return {"center": np.array([x, y]), "center3": np.array([x, y, 0.5]), "top": 0.5, "bottom": 0.5}

    truth = SimTruth(box(0.2, 0.0), box(0.2, 0.0), lambda carrying: False)
    _, record = play(make_planner(SPOON, CARROT), Robot(truth=truth))
    first, second = record["sessions"]
    assert first["grasp_error_xy"] == pytest.approx(np.hypot(0.005, 0.005))
    assert first["initial_place_error_xy"] == first["place_error_xy"] == first["grasp_error_xy"]
    assert first["placed"] and second["placed"] and not [key for key in second if "error_xy" in key]
