"""Synthetic frames, stand-ins for the robot and the models, run folders and an in-process RPC server for the tests."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from vpvla import resolve
from vpvla.codec import dump
from vpvla.controllers.base import (
    Controller,
    DepthImage,
    Episode,
    Executed,
    Frame,
    Move,
    Ref,
    RobotState,
    SimTruth,
    StepAction,
)
from vpvla.controllers.geometry import CameraView
from vpvla.controllers.motion import PlanResult
from vpvla.controllers.perception import LocatedObject, ObjectLocalizer
from vpvla.controllers.planner import PickAndPlaceController
from vpvla.controllers.selector import SelectorController
from vpvla.controllers.task_planners import RuleTaskPlanner, TaskPlan
from vpvla.controllers.vpvla_policy import VpvlaPolicyController
from vpvla.machine import Machine
from vpvla.policy_io import CONFIG, CONFIG_FILE, STATISTICS_FILE, ActionRange, run_file
from vpvla.schema import EpisodeRecord, make_episode_key
from vpvla.services.mimic_video import ACTION_ITERATION, CONTROL_MODE, EXPERIMENT, VIDEO_MODEL
from vpvla.services.rpc import RpcServer
from vpvla.sim.adapter import EpisodeCameras
from vpvla.spec import EpisodeSelector, EvalSpec, IidLayouts, Input, Manifest, MoveSelector, Planner, Source, VpVla

KEY = "TwoStepSpoonAndCarrot-v0/e11/0"
SPOON_TASK = "PutSpoonOnTableClothInScene-v0"
NO_TRUTH = SimTruth(None, None, lambda carrying: False)


def make_frame(
    step: int = 0,
    *,
    last: StepAction | None = None,
    size: int = 32,
    focal: float = 50.0,
    camera_x: float = 0.2,
    gray: int = 100,
    ee_xyz: Sequence[float] = (0.1, 0.0, 0.2),
    ee_quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
    fingers: float = 0.037,
    truth: SimTruth = NO_TRUTH,
    cameras: EpisodeCameras | None = None,
    target: np.ndarray | None = None,
) -> Frame:
    """A flat gray scene at 0.5 m, seen by a square camera with its principal point in the center.

    `last` is the command that led to this frame. `cameras` adds their errors, and `target` marks the pixels of the
    place target for them. The first joints are the position of the hand.
    """
    base_from_cam = np.eye(4)
    base_from_cam[0, 3] = camera_x
    intrinsic = np.array([[focal, 0.0, size / 2], [0.0, focal, size / 2], [0.0, 0.0, 1.0]])
    picture = DepthImage(np.full((size, size), 0.5), intrinsic, base_from_cam)
    pose = np.array([*ee_xyz, *ee_quat], dtype=np.float64)
    robot = RobotState(np.r_[pose[:3], np.zeros(3), fingers, fingers], pose, pose.copy(), fingers, CONTROL_MODE)

    def look(shared_dropout: bool | None = None) -> DepthImage:
        fresh = replace(picture, depth=picture.depth.copy())
        if cameras is None:
            return fresh
        if shared_dropout is None:
            return cameras.look(fresh, target)
        return cameras.look_aside(fresh, target, shared_dropout=shared_dropout)

    rgb = np.full((size, size, 3), gray, dtype=np.uint8)
    return Frame(step, rgb, robot, last and Executed(last), look, look, truth)


class Robot:
    """A stand-in arm. The hand arrives where it is told, and closing fingers stop at the next of `grips`."""

    def __init__(self, *grips: float, **scene: Any) -> None:
        self.grips, self.scene = list(grips or [0.025]), scene
        self.frame = make_frame(**scene)

    def execute(self, action: StepAction) -> Frame:
        xyz, last = self.frame.robot.ee_pose[:3] + action.world_vector, self.frame.last
        if last is not None and last.action.closed and not action.closed and len(self.grips) > 1:
            self.grips.pop(0)
        scene = {**self.scene, "ee_xyz": xyz, "fingers": self.grips[0] if action.closed else 0.037}
        self.frame = make_frame(self.frame.step + 1, last=action, **scene)
        return self.frame


def play(controller: Controller, robot: Robot, instruction: str = "", key: str = KEY, steps: int = 400) -> Any:
    """Drive one episode to its end or for `steps`, and return its commands and its record."""
    session, actions = controller.start(Episode(key, instruction, robot.frame)), []
    while len(actions) < steps and not (actions and actions[-1].terminate):
        actions.append(session.step(robot.frame))
        robot.execute(actions[-1])
    return actions, session.result()


class StraightMplib:
    """MPlib on an empty table. The plans whose numbers are in `fail` find no path."""

    def __init__(self, *fail: int) -> None:
        self.fail = fail
        self.goals: list[np.ndarray] = []
        self.seeds: list[int] = []

    def seed(self, seed: int) -> None:
        self.seeds.append(seed)

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        return np.array([*q_arm[:3], 1.0, 0.0, 0.0, 0.0])

    def plan(self, qpos: np.ndarray, goal: np.ndarray, view: CameraView) -> PlanResult:
        self.goals.append(goal)
        if len(self.goals) - 1 in self.fail:
            return PlanResult(False, None, 0.01, "NoPath")
        return PlanResult(True, np.stack([qpos[:6], np.r_[goal[:3], np.zeros(3)]]), 0.01, "Success")


class FixedSam:
    """Finds one block of pixels for every phrase, at `blocks[phrase]` or in the middle of the picture."""

    def __init__(self, **blocks: tuple[int, int]) -> None:
        self.blocks = blocks

    def segment(self, image: np.ndarray, phrase: str, **_kw: Any) -> dict[str, Any]:
        start, stop = self.blocks.get(phrase, (10, 22))
        mask = np.zeros((1, *image.shape[:2]), dtype=np.uint8)
        mask[0, start:stop, start:stop] = 1
        box = np.array([[start, start, stop, stop]], dtype=np.float32)
        return {"masks": mask, "boxes": box, "scores": np.array([0.9], dtype=np.float32)}


class FixedObjects:
    """A localizer that knows where everything is. Each object is given as (x, y, bottom, top)."""

    def __init__(self, **objects: tuple[float, float, float, float]) -> None:
        self.objects = {
            name: LocatedObject(center=np.array([x, y]), top=top, bottom=bottom)
            for name, (x, y, bottom, top) in objects.items()
        }

    def locate(self, frame: Frame, view: CameraView, ref: Ref | None, which: str, **_kw: Any) -> LocatedObject | None:
        return self.objects.get(ref.phrase) if ref else None


def make_spec(controller: Any = None, **settings: Any) -> EvalSpec:
    """An evaluation of `controller`, or of the planner, on a few random layouts of one task."""
    controller = controller or Planner(plan="rule")
    trials = {"tasks": (SPOON_TASK,), "layouts": IidLayouts(seed=16, episodes=2)}
    return EvalSpec(**{"name": "x", "controller": controller, **trials, **settings})


def make_cameras(key: str, bank: Path | None = None, rgb_noise: str = "none", **errors: str) -> EpisodeCameras:
    """The cameras of an episode with these errors of the planner's depth camera."""
    return EpisodeCameras(make_spec(Planner(plan="rule", **errors), rgb_noise=rgb_noise), bank, key)


def make_planner(*moves: Move, mplib: Any = None, localizer: Any = None, **options: Any) -> PickAndPlaceController:
    """The planner with `moves` as the VLM's plan, or with the rule planner. SAM finds a block for every phrase."""
    settings = Planner(plan="vlm" if moves else "rule", **options)
    if localizer is None or hasattr(localizer, "segment"):
        localizer = ObjectLocalizer(localizer or FixedSam(), None, settings)
    vlm = SimpleNamespace(source="vlm", plan=lambda episode: TaskPlan("vlm", moves))
    return PickAndPlaceController(
        mplib or StraightMplib(),
        lambda qpos: np.zeros((0, 4)),
        localizer,
        vlm if moves else RuleTaskPlanner(),
        settings,
    )


class PolicyServers:
    """Policy, SAM and VLM in one. The hand stays, and `opens` has one gripper command for each query, or the last."""

    def __init__(self, *opens: float, subtasks: Sequence[str] = (), **answer: Any) -> None:
        self.opens, self.answer, self.found = opens, answer, list(subtasks)
        self.examples: list[dict[str, Any]] = []
        self.prompts: list[list[str]] = []
        self.decomposed: list[str] = []
        self.asked: list[dict[str, Any]] = []

    def predict(self, example: dict[str, Any]) -> np.ndarray:
        self.examples.append(example)
        value = self.opens[min(len(self.examples), len(self.opens)) - 1]
        return np.tile(np.array([0, 0, 0, 0, 0, 0, value], dtype=np.float32), (7, 1))

    def segment_many(self, image: np.ndarray, prompts: list[str], **_kw: Any) -> list[dict[str, Any]]:
        self.prompts.append(list(prompts))
        return [{} for _ in prompts]

    def segment(self, image: np.ndarray, prompt: str, **_kw: Any) -> dict[str, Any]:
        return self.segment_many(image, [prompt])[0]

    def decompose_task(self, task: str) -> list[str]:
        self.decomposed.append(task)
        return self.found

    def detect_subtask(self, **request: Any) -> dict[str, Any]:
        self.asked.append(request)
        return self.answer

    def policy(self, **settings: Any) -> VpvlaPolicyController:
        """The policy controller that asks these servers, without averaging unless `settings` say so."""
        chosen = VpVla(**{"ckpt": Path("/a.pt"), "aggregation": "direct", **settings})
        actions = ActionRange.of({"q01": -np.ones(7), "q99": np.ones(7)})
        return VpvlaPolicyController(self, self, self, actions, chosen)  # type: ignore[arg-type]


def make_selector(
    planner: PickAndPlaceController, policy: Any, *choices: str, per_move: bool = True, **settings: Any
) -> SelectorController:
    """A selector whose model chooses `choices`, one for each move or for the whole episode.

    A choice for the whole episode shares the first look wherever that is allowed.
    """
    if not per_move:
        planned = planner.task_planner.source == "vlm" and isinstance(policy.settings, VpVla)
        settings = {"share_first_look": planned, **settings}
    kind = MoveSelector if per_move else EpisodeSelector
    chosen = kind(planner=planner.settings, policy=policy.settings, model=Path("/asm.json"), **settings)

    def decide(evidence: dict[str, Any], task: str, instruction: str) -> dict[str, Any]:
        return {"choice": choices[evidence.get("move", 0)], "p_planner": 0.0, "p_vla": 1.0}

    return SelectorController(planner, policy, SimpleNamespace(calibration=None, decide=decide), chosen)  # type: ignore[arg-type]


def policy_config(changes: dict[str, Any] | None = None) -> dict[str, Any]:
    """A config.yaml that agrees with `vpvla.policy_io`, except for `changes` by dotted name. Its chunk has 16 steps."""
    config: dict[str, Any] = {}
    for path, value in {**CONFIG, "framework.action_model.future_action_window_size": 15, **(changes or {})}.items():
        *sections, key = path.split(".")
        section = config
        for name in sections:
            section = section.setdefault(name, {})
        section[key] = value
    return config


def write_checkpoint(run: Path, weights: bytes = b"weights") -> Path:
    """The files of a training run that an evaluation reads before it starts, and the path of its checkpoint."""
    checkpoint = run / "checkpoints/steps_1_pytorch_model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(weights)
    (base := run / "Qwen3-VL-base").mkdir()
    (base / "config.json").write_text("{}")
    config = policy_config({"framework.qwenvl.base_vlm": str(base)})
    run_file(checkpoint, CONFIG_FILE).write_text(json.dumps(config))  # JSON is YAML
    run_file(checkpoint, STATISTICS_FILE).write_text("{}")
    return checkpoint


def make_host(root: Path, monkeypatch: Any) -> Machine:
    """A machine that has the simulator, an interpreter for each role and every model file, all of them tiny."""
    hub = root / "hf" / "hub"
    for folder, name, text in (
        (root / "vlm", "config.json", "vlm"),
        (root / "simulator", "code.py", ""),
        (root / "mimic" / "video_backbone", f"{VIDEO_MODEL}.pt", "video"),
        (root / "mimic" / "action_decoder", f"{EXPERIMENT}_{ACTION_ITERATION}.pt", "decoder"),
        (root / "mimic" / "dataset_statistics", "bridge.json", "{}"),
        (hub / "models--facebook--sam3.1" / "snapshots" / resolve.SAM_REVISION, resolve.SAM_FILE, "sam"),
        (hub / "models--depth-anything--Depth-Anything-V2-Small-hf" / "snapshots" / "1111", "config.json", "old"),
        (hub / "models--depth-anything--Depth-Anything-V2-Small-hf" / "snapshots" / "2222", "config.json", "new"),
        (hub / "models--depth-anything--Depth-Anything-V2-Small-hf" / "refs", "main", "2222\n"),
        (root, "bank.npz", "bank"),
    ):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(text)
    monkeypatch.setattr(resolve, "VLM_MODEL", str(root / "vlm"))
    monkeypatch.setattr(resolve, "SAM_SHA256", hashlib.sha256(b"sam").hexdigest())
    return Machine(
        **{f"{role}_python": Path(sys.executable) for role in ("simpler", "starvla", "sam31", "vlm", "mimic")},
        simplerenv_path=root / "simulator",
        mimic_checkpoints=root / "mimic",
        depth_bank=root / "bank.npz",
        hf_home=root / "hf",
        store=root / "store",
        runs_dir=root / "runs",
    )


def make_trial(task: str, index: int, seed: int, **values: Any) -> EpisodeRecord:
    """A finished trial on a measured per-episode layout, with a different command for every task."""
    defaults = {
        "instruction": f"move {task}",
        "success": True,
        "steps": 2,
        "wall_seconds": 0.3,
        "layout_truth": {"source_xy": [index, seed]},
    }
    return EpisodeRecord(make_episode_key(task, seed, True, index), task, index, seed, True, **{**defaults, **values})


def make_manifest(spec: EvalSpec, inputs: dict[str, str] | None = None, **changes: Any) -> Manifest:
    """The run.json of clean checkouts. `inputs` has a digest for each input."""
    code, simulator = (Source(commit=letter * 40, dirty=False, sha256=letter) for letter in "cd")
    found = {role: Input(path=Path("/models", role), sha256={role: digest}) for role, digest in (inputs or {}).items()}
    values = {"created": "now", "gpu": 0, "simulator": Path("/sim"), "store": Path("/store"), "environment": {}}
    return Manifest(**{**values, "spec": spec, "inputs": found, "code": code, "simulator_code": simulator, **changes})


def write_run(folder: Path, run: Manifest | None, records: Iterable[EpisodeRecord]) -> Path:
    """A run folder, without a run.json if `run` is None."""
    folder.mkdir(parents=True, exist_ok=True)
    if run:
        (folder / "run.json").write_text(dump(Manifest, run))
    (folder / "episodes.jsonl").write_text("".join(json.dumps(r.to_dict()) + "\n" for r in records))
    return folder


@contextlib.contextmanager
def serve_in_thread(server: RpcServer) -> Iterator[None]:
    """Run `server` in a thread, from when it accepts connections until the block is left."""
    loop = asyncio.new_event_loop()
    task = loop.create_task(server.run())

    def serve() -> None:
        asyncio.set_event_loop(loop)
        with contextlib.suppress(asyncio.CancelledError):
            loop.run_until_complete(task)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10.0
        while not server._unix_socket.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        yield
    finally:
        loop.call_soon_threadsafe(task.cancel)
        thread.join(timeout=5.0)
        loop.close()


@contextlib.contextmanager
def socket_path() -> Iterator[Path]:
    """A Unix socket path. These are limited to about 100 bytes, which pytest's tmp_path can exceed."""
    with tempfile.TemporaryDirectory(prefix="vpvla_t_", dir="/tmp") as folder:
        yield Path(folder) / "rpc.sock"


@contextlib.contextmanager
def rpc_server(handler: Callable[..., Any]) -> Iterator[Path]:
    """Serve `handler` from a thread, and yield its Unix socket once it accepts connections."""
    with (
        socket_path() as sock_path,
        serve_in_thread(RpcServer(handler, sock_path)),
    ):
        yield sock_path
