"""Everything that changes during an episode lives in its session, and only the simulator says what was executed."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import (
    KEY,
    PolicyServers,
    Robot,
    StraightMplib,
    make_frame,
    make_planner,
    make_selector,
    play,
)

from vpvla.config import PolicyConfig
from vpvla.controllers.base import MIN_GRIP_M, Episode, Executed, Frame, Move, Ref, StepAction
from vpvla.controllers.mimic_policy import MimicPolicyController
from vpvla.controllers.perception import ObjectLocalizer
from vpvla.controllers.planner import PickAndPlaceController
from vpvla.controllers.selector import OPTIMISTIC_MARGIN, SUBTASK_POLICY_STEPS, SelectorController
from vpvla.controllers.task_planners import VlmTaskPlanner
from vpvla.controllers.vpvla_policy import VpvlaPolicyController
from vpvla.sim.energy import NullController

SOURCE = Path(__file__).resolve().parents[1] / "vpvla"
OPEN, CLOSE = StepAction.hold(1.0), StepAction.hold(-1.0)
MOVES = (Move(0, Ref("a"), Ref("b")), Move(1, Ref("c"), Ref("d")))
TEXT = "put a on b and c on d"
CONTROLLERS = (
    PickAndPlaceController,
    VpvlaPolicyController,
    MimicPolicyController,
    SelectorController,
    NullController,
    ObjectLocalizer,
)


def test_long_lived_objects_and_what_they_get_cannot_change() -> None:
    for cls in (*CONTROLLERS, Episode, Frame, Executed, Move, Ref, StepAction):
        assert cls.__dataclass_params__.frozen, cls
    planner = make_planner(*MOVES)
    with pytest.raises(FrozenInstanceError):
        planner.moves = MOVES
    names = {
        node.name
        for path in [*(SOURCE / "controllers").glob("*.py"), SOURCE / "scenes/noise.py", SOURCE / "sim/energy.py"]
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef)
    }
    assert {name for name in names if re.search("reset|new_episode|finish_episode", name)} == set()


def test_one_place_tests_the_hand_and_one_says_what_was_executed() -> None:
    text = {path.relative_to(SOURCE).as_posix(): path.read_text() for path in SOURCE.rglob("*.py")}
    assert [name for name, source in text.items() if "MIN_GRIP_M" in source] == ["controllers/base.py"]
    for made in ("Executed", "Frame", "Episode"):
        assert [name for name, source in text.items() if re.search(rf"\b{made}\(", source)] == ["sim/adapter.py"], made


@pytest.mark.parametrize(
    ("last", "fingers", "holding"),
    [
        (None, 0.025, False),
        (OPEN, 0.025, False),
        (CLOSE, float(np.nextafter(MIN_GRIP_M, 0.0)), False),
        (CLOSE, MIN_GRIP_M, True),
    ],
)
def test_holding_needs_an_executed_close_and_fingers_apart(last, fingers, holding) -> None:
    assert MIN_GRIP_M == 0.0165
    assert make_frame(1, last=last, fingers=fingers).holding is holding


# ---- One controller, several episodes ---------------------------------------


class _Echo:
    """A model for every controller that answers from the request alone, so a mixed-up request changes an action."""

    @staticmethod
    def _number(*request: Any) -> float:
        text = "".join(str(np.asarray(part).sum()) if isinstance(part, np.ndarray) else str(part) for part in request)
        return (sum(text.encode()) % 97) / 97

    def predict(self, example: dict[str, Any]) -> np.ndarray:
        value = self._number(example["lang"], *example["image"])
        motions = value / 100 * np.arange(1, 8)[:, None] * np.ones(6)
        return np.c_[motions, np.full(7, value > 0.4)].astype(np.float32)

    def infer(self, images: np.ndarray, *hand: Any) -> tuple[np.ndarray, np.ndarray]:
        value = self._number(len(images), images, *hand)
        targets = np.tile(np.eye(4), (6, 1, 1))
        targets[:, :3, 3] = value * np.arange(1, 7)[:, None]
        return targets, np.full(6, value)

    def segment(self, image: np.ndarray, phrase: str, **_kw: Any) -> dict[str, Any]:
        start = 6 + int(8 * self._number(phrase, image))
        mask = np.zeros((1, *image.shape[:2]), dtype=np.uint8)
        mask[0, start : start + 10, start : start + 10] = 1
        return {
            "masks": mask,
            "boxes": np.array([[start, start, start + 10.0, start + 10.0]]),
            "scores": np.array([0.9]),
        }

    def segment_many(self, image: np.ndarray, phrases: list[str], **_kw: Any) -> list[dict[str, Any]]:
        return [self.segment(image, phrase) for phrase in phrases]

    def decompose_task(self, task: str) -> list[str]:
        return [f"pick {self._number(task)}", "place it"]

    def detect_subtask(self, **request: Any) -> dict[str, Any]:
        value = self._number(*(request[key] for key in sorted(request)))
        return {"decision": "proceed", "target_object": f"thing {value}", "target_location": "tray"}


def _policy(echo: _Echo, **settings: Any) -> VpvlaPolicyController:
    return replace(PolicyServers().policy(**settings), client=echo, sam=echo, vlm=echo)


def _planner(echo: _Echo, *fail: int) -> PickAndPlaceController:
    return make_planner(*MOVES, mplib=StraightMplib(*fail), localizer=echo)


MAKERS: dict[str, Callable[[_Echo], Any]] = {
    "planner": _planner,
    "policy": lambda echo: _policy(echo, action_aggregation="legacy"),
    "policy_aligned": lambda echo: _policy(echo, action_aggregation="aligned", action_stride=3, sam_refresh_every=2),
    "mimic": lambda echo: MimicPolicyController(echo, PolicyConfig(kind="mimic")),
    "selector_episode": lambda echo: make_selector(_planner(echo), _policy(echo), "vla", per_move=False),
    "selector_moves": lambda echo: make_selector(_planner(echo), _policy(echo), "planner", "vla"),
    "selector_moves_back": lambda echo: make_selector(_planner(echo), _policy(echo), "vla", "planner"),
}
STEPS = 130  # enough for a missed grasp and both moves of the planner
# (grips, gray value of the picture, instruction, key)
EPISODES = [((0.002, 0.025), 90, TEXT, KEY), ((0.025,), 160, "put c on d and a on b", "TwoStepSpoonAndCarrot-v0/e11/1")]


def _comparable(record: Any) -> Any:
    """A record without its times and the running total of model calls."""
    if isinstance(record, dict):
        return {k: _comparable(v) for k, v in record.items() if k not in ("first_look", "seconds")}
    return [_comparable(item) for item in record] if isinstance(record, list) else record


def _commands(actions: list[StepAction]) -> np.ndarray:
    return np.array([action.to_env_vector() for action in actions])


@pytest.mark.parametrize("order", ["in turn", "interleaved"])
@pytest.mark.parametrize("name", MAKERS)
def test_one_controller_drives_two_episodes_as_two_controllers_do(name: str, order: str) -> None:
    def episodes(controllers: list[Any]) -> list[Any]:
        return [
            play(controller, Robot(*grips, gray=gray), text, key, steps=STEPS)
            for controller, (grips, gray, text, key) in zip(controllers, EPISODES, strict=True)
        ]

    alone = episodes([MAKERS[name](_Echo()) for _ in EPISODES])
    shared = MAKERS[name](_Echo())
    if order == "in turn":
        found = episodes([shared, shared])
    else:
        robots = [Robot(*grips, gray=gray) for grips, gray, _, _ in EPISODES]
        sessions = [
            shared.start(Episode(key, text, robot.frame))
            for robot, (_, _, text, key) in zip(robots, EPISODES, strict=True)
        ]
        actions: list[list[StepAction]] = [[], []]
        for _ in range(STEPS):
            for robot, session, done in zip(robots, sessions, actions, strict=True):
                if not (done and done[-1].terminate):
                    done.append(session.step(robot.frame))
                    robot.execute(done[-1])
        found = [(done, session.result()) for done, session in zip(actions, sessions, strict=True)]
    for (did, record), (want, recorded) in zip(found, alone, strict=True):
        np.testing.assert_array_equal(_commands(did), _commands(want))
        assert _comparable(record) == _comparable(recorded)
    assert not np.array_equal(_commands(alone[0][0]), _commands(alone[1][0]))


# ---- One policy from an episode's start, or from the middle of one ----------


def _drive(session: Any, frames: list[Frame]) -> list[StepAction]:
    """Step a session through these frames, each after the command that the session gave before it."""
    actions: list[StepAction] = []
    for i, frame in enumerate(frames):
        actions.append(session.step(replace(frame, last=Executed(actions[-1])) if i else frame))
    return actions


def test_the_policy_is_told_its_own_move_and_no_later_one() -> None:
    servers = PolicyServers(0.0, 1.0)
    robot = Robot(0.025)
    selector = make_selector(make_planner(*MOVES), servers.policy(), "vla", "vla")
    play(selector, robot, TEXT, steps=3)
    asked = [(a["current_subtask"], a["next_subtask"], a["gripper_state"]) for a in servers.asked]
    assert asked == [
        ("pick up the a", "place the a on the b", "CLOSED"),
        ("pick up the a", "place the a on the b", "OPEN"),
    ]
    assert not servers.decomposed and all(a["task_description"] == "put the a on the b" for a in servers.asked)


def test_a_finished_subtask_changes_the_marks_and_the_reference_picture() -> None:
    servers = PolicyServers(0.0, 0.0, 1.0, decision="proceed", target_object="c", target_location="d")
    policy = servers.policy(sam_refresh_every=100)
    frames = [make_frame(step, gray=10 * step) for step in range(5)]
    _drive(policy.start_move(frames[0], MOVES[0], "put the a on the b", holding=False), frames)
    assert [a["current_subtask"] for a in servers.asked] == ["pick up the a", "place the a on the b"]
    assert [int(a["reference_image"].max()) for a in servers.asked] == [0, 10]  # from where each subtask began
    assert [int(a["current_image"].max()) for a in servers.asked] == [10, 30]
    # SAM looks at the start and whenever the VLM was asked, although the next regular look is far away.
    assert servers.prompts == [["a", "b"], ["c", "d"], ["c", "d"]]


def test_a_hand_that_an_earlier_session_left_closed_is_not_this_ones() -> None:
    servers = PolicyServers(1.0)
    full = make_frame(9, last=CLOSE, fingers=0.025)
    session = servers.policy().start_move(full, MOVES[1], "put the c on the d", holding=False)
    _drive(session, [full, make_frame(10, fingers=0.03)])
    assert servers.asked == []  # the policy told the hand to open from its first command on, so nothing changed


def test_a_policy_that_takes_over_a_held_object_starts_with_placing_it() -> None:
    servers = PolicyServers(0.0, 1.0)
    full = make_frame(9, last=CLOSE, fingers=0.025)
    session = servers.policy().start_move(full, MOVES[0], "put the a on the b", holding=True)
    _drive(session, [full, make_frame(10, fingers=0.025), make_frame(11, fingers=0.03)])
    (asked,) = servers.asked  # about the first change, which is the opening
    assert (asked["current_subtask"], asked["next_subtask"]) == ("place the a on the b", None)
    assert (asked["previous_gripper_state"], asked["gripper_state"]) == ("CLOSED", "OPEN")


# ---- One choice for the episode ---------------------------------------------


def _vlm_planner(**step: Any) -> PickAndPlaceController:
    """A planner whose VLM answers with one move, and which finds no way to its object."""
    text = json.dumps({"feasible": True, "steps": [{"object": "a", "target": "b", **step}]})
    vlm = SimpleNamespace(generate=lambda images, prompt: {"text": text})
    return replace(make_planner(mplib=StraightMplib(0)), task_planner=VlmTaskPlanner(vlm))


def test_action_stride_and_sam_cadence() -> None:
    servers = PolicyServers(1.0, subtasks=["pick a", "place a on b"], target_object="a", target_location="b")
    policy = servers.policy(action_stride=3, sam_refresh_every=2)
    actions, record = play(policy, Robot(), "put a on b", steps=6)
    assert len(actions) == 6 and len(servers.examples) == 2  # at steps 0 and 3
    assert servers.prompts == [["a", "b"]]  # the second query uses the marks of the first
    assert servers.decomposed == ["put a on b"] and len(servers.asked) == 1
    assert record == {
        "driver": "vpvla",
        "move": None,
        "first_step": 0,
        "steps": 6,
        "instruction": "put a on b",
        "subtasks": ["pick a", "place a on b"],
        "subtasks_from_vlm": True,
        "policy_queries": 2,
        "sam_queries": 1,
    }


def test_the_policy_is_asked_nothing_while_the_planner_drives() -> None:
    servers = PolicyServers(1.0)
    _, record = play(make_selector(make_planner(*MOVES), servers.policy(), "planner", per_move=False), Robot(), TEXT)
    assert [s["driver"] for s in record["sessions"]] == ["planner", "planner"] and record["failure"] is None
    assert not (servers.examples or servers.prompts or servers.decomposed or servers.asked)


@pytest.mark.parametrize(
    ("planner", "share", "shared"),
    [
        (_vlm_planner(), True, True),
        (_vlm_planner(), False, False),
        (_vlm_planner(target="null"), True, False),  # no plan
        (make_planner(mplib=StraightMplib(0)), True, False),  # a rule instead of a plan
        (make_planner(*MOVES, mplib=StraightMplib(0)), True, False),  # not only the first of two moves
    ],
)
def test_the_policy_starts_from_the_only_move_of_the_first_look(planner, share, shared) -> None:
    servers = PolicyServers(1.0, target_object="own", target_location="own place")
    selector = make_selector(planner, servers.policy(handoff_first_look=share), "vla", per_move=False)
    _, record = play(selector, Robot(), "put a on b", steps=3)
    session = record["sessions"][-1]
    assert session["driver"] == "vpvla" and session["steps"] == 3 and session["instruction"] == "put a on b"
    if shared:
        assert not servers.decomposed and not servers.asked and servers.prompts[0] == ["a", "b"]
        assert session["subtasks"] == ["pick up the a", "place the a on the b"] and session["move"] == 0
    else:
        assert servers.decomposed == ["put a on b"] and len(servers.asked) == 1
        assert servers.prompts[0] == ["own", "own place"] and session["move"] is None


def test_mimic_video_always_starts_from_the_beginning() -> None:
    targets = np.tile(np.eye(4), (5, 1, 1))
    client = SimpleNamespace(infer=lambda *_: (targets, np.ones(5)))
    policy = MimicPolicyController(client, PolicyConfig(kind="mimic"))  # type: ignore[arg-type]
    _, record = play(make_selector(_vlm_planner(), policy, "vla", per_move=False), Robot(), "put a on b", steps=6)
    mimic = {"driver": "mimic", "move": None, "first_step": 0, "steps": 6, "chunks": 2}
    assert record["sessions"][1] == mimic


@pytest.mark.parametrize("missing", ["target_object", "target_location"])
@pytest.mark.parametrize("absent", ["null", "None", " NULL ", None])
def test_absent_names_never_reach_sam(absent: str | None, missing: str) -> None:
    answer = {"target_object": "carrot", "target_location": "plate", missing: absent}
    servers = PolicyServers(1.0, decision="continue", **answer)
    play(servers.policy(), Robot(), "put the carrot on the plate", steps=1)
    assert servers.prompts == [["carrot"] if missing == "target_location" else ["carrot", "plate"]]


# ---- Per-move routing -------------------------------------------------------


@pytest.mark.parametrize("mode", ["atomic", "episode"])
def test_the_policy_gets_the_prompt_of_its_move_or_of_the_episode(mode: str) -> None:
    servers = PolicyServers(1.0)
    selector = make_selector(make_planner(*MOVES), servers.policy(), "vla", subtask_prompt=mode)
    _, record = play(selector, Robot(), TEXT, steps=3)
    expected = "put the a on the b" if mode == "atomic" else TEXT
    assert len(servers.examples) == 3 and all(e["lang"].endswith(f" {expected}") for e in servers.examples)
    look, policy = record["sessions"]
    assert (look["steps"], policy["steps"], policy["instruction"], policy["move"]) == (0, 3, expected, 0)


def test_a_missed_grasp_keeps_the_policy_on_its_move() -> None:
    servers = PolicyServers(1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0)
    selector = make_selector(make_planner(*MOVES), servers.policy(), "vla", "vla")
    session, last = selector.start(Episode(KEY, TEXT, make_frame())), None
    # The fingers close on nothing, which only the frame after the last close shows. They reopen, then close on the
    # object and release it.
    fingers = (0.037, 0.037, 0.029, 0.021, 0.002, 0.037, 0.037, 0.037, 0.037, 0.025, 0.025, 0.037, 0.037, 0.037)
    for step, opening in enumerate(fingers):
        assert [r["move"] for r in session.result()["routes"]] == [0]
        last = session.step(make_frame(step, last=last, fingers=opening))
    record = session.result()
    assert record["routes"][0]["end"] == "release" and [r["move"] for r in record["routes"]] == [0, 1]
    assert [s["policy_queries"] for s in record["sessions"] if s["driver"] == "vpvla"] == [13, 1]


@pytest.mark.parametrize("choices", [("planner", "planner"), ("planner", "vla"), ("vla", "planner"), ("vla", "vla")])
def test_each_move_goes_to_the_controller_that_the_selector_names(choices: tuple[str, str]) -> None:
    servers = PolicyServers(0.0, 0.0, 1.0)  # close, hold, and let go for good
    selector = make_selector(make_planner(*MOVES), servers.policy(), *choices)
    actions, record = play(selector, Robot(), TEXT, steps=140)
    assert [(r["move"], r["choice"]) for r in record["routes"]] == list(enumerate(choices))
    drove = [(s["driver"], s["move"]) for s in record["sessions"] if s["steps"]]
    assert drove == [({"planner": "planner", "vla": "vpvla"}[c], i) for i, c in enumerate(choices)]
    assert [s["move"] for s in record["sessions"] if s["driver"] == "planner"] == [0, 1]  # which also looks for both
    policies = [s for s in record["sessions"] if s["driver"] == "vpvla"]
    assert sum(s["policy_queries"] for s in policies) == len(servers.examples)
    assert sum(s["sam_queries"] for s in policies) == len(servers.prompts)
    assert record["routes"][0].get("end") == ("release" if choices[0] == "vla" else None)
    # The planner's own hold between its last command and the next look belongs to neither session.
    assert sum(s["steps"] for s in record["sessions"]) == len(actions) - (choices[0] == "planner")
    starts = [s["first_step"] for s in record["sessions"]]
    assert starts == sorted(starts) and (len(actions) == 140) == (choices[1] == "vla")


@pytest.mark.parametrize(
    ("p_vla", "planned", "first", "optimistic"),
    [
        (0.5 + OPTIMISTIC_MARGIN, True, "planner", True),
        (0.51 + OPTIMISTIC_MARGIN, True, "vpvla", False),
        (0.5 + OPTIMISTIC_MARGIN, False, "vpvla", False),
    ],
)
def test_a_planned_way_is_tried_first_within_the_margin(p_vla, planned, first, optimistic) -> None:
    assert OPTIMISTIC_MARGIN == 0.25
    planner = make_planner(*MOVES, mplib=StraightMplib(*(() if planned else (0,))))
    asm = SimpleNamespace(calibration=None, decide=lambda *_: {"choice": "vla", "p_planner": 0.5, "p_vla": p_vla})
    for per_move in (True, False):  # a choice for the whole episode is final
        selector = replace(make_selector(planner, PolicyServers(1.0).policy(), "", per_move=per_move), asm=asm)
        _, record = play(selector, Robot(), TEXT, steps=2)
        drove = next(s["driver"] for s in record["sessions"] if s["steps"])
        assert drove == (first if per_move else "vpvla")
        assert record["routes"][0].get("optimistic_try", False) == (optimistic and per_move)
        planner = make_planner(*MOVES, mplib=StraightMplib(*(() if planned else (0,))))


def test_a_choice_with_a_reason_is_not_reconsidered() -> None:
    choice = {"choice": "vla", "reason": "geometry"}
    selector = make_selector(make_planner(*MOVES), PolicyServers(1.0).policy(), "")
    asm = SimpleNamespace(calibration=None, decide=lambda *_: dict(choice))
    _, record = play(replace(selector, asm=asm), Robot(), TEXT, steps=2)
    assert record["routes"] == [{**choice, "move": 0}]


@pytest.mark.parametrize("per_move", [True, False])
def test_the_policy_takes_over_on_the_frame_on_which_the_planner_fails(per_move: bool) -> None:
    alone, failed = play(make_planner(*MOVES, mplib=StraightMplib(1)), Robot(0.002), TEXT)
    assert failed["failure"] == "pregrasp plan failed: NoPath"  # of the second try, one step before the planner ends
    servers = PolicyServers(1.0)
    selector = make_selector(
        make_planner(*MOVES, mplib=StraightMplib(1)), servers.policy(), "planner", per_move=per_move
    )
    actions, record = play(selector, Robot(0.002), TEXT, steps=len(alone) + 5)
    same = len(alone) - 2 if per_move else len(alone)
    np.testing.assert_array_equal(_commands(actions[:same]), _commands(alone[:same]))
    if not per_move:
        assert len(actions) == len(alone) and actions[-1].terminate and not servers.examples
        assert "handover" not in record["routes"][0]
        return
    assert record["routes"][0]["handover"] == {"step": same, "failure": record["failure"], "holding": False}
    look, policy = record["sessions"]
    assert (look["steps"], policy["first_step"], policy["steps"]) == (same, same, len(actions) - same)
    assert not actions[same].terminate and len(servers.examples) == policy["steps"]


def test_a_handover_with_a_full_gripper_ends_with_the_release() -> None:
    servers = PolicyServers(0.0, 0.0, 1.0)
    # The planner finds no way to the target of the first move.
    selector = make_selector(make_planner(*MOVES, mplib=StraightMplib(1)), servers.policy(), "planner", "planner")
    _, record = play(selector, Robot(), TEXT)
    route, _ = record["routes"]
    assert route["handover"]["holding"] and route["handover"]["failure"] == "place plan failed: NoPath"
    assert route["end"] == "release"
    _, policy, second = record["sessions"]
    assert (policy["driver"], policy["steps"], second["driver"]) == ("vpvla", 5, "planner")
    assert servers.asked[0]["current_subtask"] == "place the a on the b"  # it does not grasp again
    assert second["placed"] and record["failure"] is None


def test_an_object_of_the_move_before_is_not_handed_over() -> None:
    """The policy's steps run out with a full hand, and the planner is chosen next although it finds no way."""
    servers = PolicyServers(0.0)
    selector = make_selector(make_planner(*MOVES, mplib=StraightMplib(1)), servers.policy(), "vla", "planner")
    _, record = play(selector, Robot(), TEXT, steps=SUBTASK_POLICY_STEPS + 3)
    assert record["routes"][0]["end"] == "step_limit"
    handover = {"step": SUBTASK_POLICY_STEPS, "failure": "pregrasp plan failed: NoPath", "holding": False}
    assert record["routes"][1]["handover"] == handover
    assert [(s["driver"], s["steps"]) for s in record["sessions"]] == [
        ("planner", 0),
        ("vpvla", SUBTASK_POLICY_STEPS),
        ("planner", 0),
        ("vpvla", 3),
    ]
    assert servers.asked[-1]["current_subtask"] == "pick up the c"


def test_the_second_look_waits_for_the_last_command() -> None:
    looks: list[int] = []

    class Localizer:
        def locate(self, frame: Frame, *_args: Any, **_kw: Any) -> None:
            looks.append(frame.step)

    planner = replace(make_planner(*MOVES), localizer=Localizer())
    selector = make_selector(planner, PolicyServers(0.0, 0.0, 1.0).policy(), "vla", "vla")
    _, record = play(selector, Robot(), TEXT, steps=12)
    end = record["sessions"][1]["steps"]
    assert looks == [0, 0, end, end] and record["sessions"][2]["first_step"] == end
    # A look that finds nothing is recorded, and the policy still gets the move.
    assert [s["failure"] for s in record["sessions"] if s["driver"] == "planner"] == ["grasp object not found"] * 2
