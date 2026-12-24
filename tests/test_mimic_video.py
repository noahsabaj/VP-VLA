"""mimic-video: a client that keeps the state of its episode, and a server that keeps nothing between requests."""

from __future__ import annotations

import collections
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import make_frame, rpc_server

from vpvla.config import PolicyConfig
from vpvla.controllers.base import Episode, Frame
from vpvla.controllers.mimic_policy import MimicPolicyController
from vpvla.services.mimic_video import (
    MimicClient,
    cache_prompts,
    checkpoint_files,
    configure_action_steps,
    make_mimic_handler,
)
from vpvla.sim.timing import METER

CHUNK = 16
WORKERS, EPISODES, STEPS = 3, 2, 23
CHANGE = 9  # step at which the second worker got another instruction
TASKS = ("put the spoon on the towel", "put carrot on plate")
# What commit a0d0cf5 executed in `episode` with this `Vendor`, when its server held a session for each worker. The
# keys are execute/worker/episode, and a row holds the motion, the turn, the gripper and whether the episode ended.
# There the instruction changed in the middle of 1/0. It no longer can, so that recording stands for two episodes, one
# before the change and one after it.
RECORDED = Path(__file__).parent / "golden" / "mimic_client.npz"


class Vendor:
    """mimic-video's `VAMInference` with a small formula as its model. The rest of `step` is the vendor's arithmetic."""

    _image_horizon = 5

    def __init__(self, execute: int) -> None:
        self.num_execute_actions = execute
        self._viz_records: list[Any] = []
        self._obs_hist: list[Any] = []

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.action_buffer, self.action_buffer_idx = None, 0
        self._last_target_p = self._plan_abs_Ts = None
        self._image_history = collections.deque(maxlen=self._image_horizon)
        self._lowdim_history = collections.deque(maxlen=1)
        self._global_step = 0

    def _process_image(self, image: np.ndarray) -> np.ndarray:
        return 2.0 * (image.transpose(2, 0, 1)[:, None].astype(np.float32) / 255.0 - 0.5)

    def _add_image_to_history(self, image: np.ndarray) -> None:
        self._image_history.append(image)

    def _add_lowdim_to_history(self, lowdim: np.ndarray) -> None:
        self._lowdim_history.append(lowdim)

    def _pose_from_lowdim(self, lowdim: np.ndarray) -> np.ndarray:
        first = lowdim[3:6] / np.linalg.norm(lowdim[3:6])
        second = lowdim[6:9] - first * (first @ lowdim[6:9])
        second = second / np.linalg.norm(second)
        pose = np.eye(4)
        pose[:3, 3], pose[:3, :3] = lowdim[:3], np.stack([first, second, np.cross(first, second)])
        return pose

    def _predict(self, video: np.ndarray, lowdim: np.ndarray) -> np.ndarray:
        """A chunk that depends on each picture and its place, on the hand, the fingers and the prompt."""
        pictures = video.astype(np.float64).mean(axis=(0, 2, 3))
        phase = (
            pictures @ [1.0, 2.0, 3.0, 4.0, 5.0] + lowdim @ np.arange(1, 11) + 0.01 * sum(self.task_description.encode())
        )
        waves = np.sin(phase + np.outer(np.arange(1, CHUNK + 1), np.linspace(0.3, 1.7, 10)))
        chunk = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0.5]) + waves * ([0.02] * 3 + [0.6] * 6 + [0.5])
        return chunk.astype(np.float32)

    def step(self, image: np.ndarray, task_description: str, pose: Any, gripper: float) -> dict[str, np.ndarray]:
        from scipy.spatial.transform import Rotation

        self._viz_records.append(image)
        self._obs_hist.append(pose)
        self._add_image_to_history(self._process_image(image))
        if task_description != self.task_description:
            self.reset(task_description)
            self._add_image_to_history(self._process_image(image))
        rotation = Rotation.from_quat(pose.q, scalar_first=True).as_matrix()
        self._add_lowdim_to_history(
            np.concatenate((np.asarray(pose.p, dtype=np.float64), rotation[:2].reshape(6), [gripper]))
        )
        if self.action_buffer is None:
            history = list(self._image_history)
            pictures = history if len(history) == self._image_horizon else history[-1:] * self._image_horizon
            self.action_buffer = self._predict(np.concatenate(pictures, axis=1), self._lowdim_history[-1])
            self.action_buffer_idx = 0
            observed = self._pose_from_lowdim(self._lowdim_history[-1])
            self._plan_abs_Ts = np.stack(
                [observed @ self._pose_from_lowdim(a.astype(np.float64)) for a in self.action_buffer]
            )
        if self._last_target_p is None:
            self._last_target_p = pose.p
        target = self._plan_abs_Ts[self.action_buffer_idx]
        closed = self.action_buffer[self.action_buffer_idx][9]
        self.action_buffer_idx += 1
        if self.action_buffer_idx >= self.num_execute_actions:
            self.action_buffer = None
        self._global_step += 1

        turn = Rotation.from_matrix(target[:3, :3] @ rotation.astype(np.float32).T).as_rotvec().astype(np.float32)
        turn = turn / np.float32(np.pi / 2)
        if (norm := np.linalg.norm(turn)) > 1.0:
            turn /= norm
        applied = Rotation.from_rotvec(np.float32(np.pi / 2) * turn).as_matrix()
        here, previous = np.asarray(pose.p, dtype=np.float32), self._last_target_p
        move = target[:3, 3] - applied @ previous + (applied - np.eye(3, dtype=np.float32)) @ here
        self._last_target_p = applied @ previous + here + move - applied @ here
        return {
            "world_vector": move,
            "rot_axangle": turn,
            "gripper": 2.0 * closed[None] - 1.0,
            "terminate_episode": np.array([0.0], dtype=np.float32),
        }


def recorded_frames(worker: int, number: int) -> Iterator[Frame]:
    """Random pictures and hand poses."""
    rng = np.random.default_rng([worker, number])
    for step in range(STEPS):
        quaternion = rng.normal(size=4)
        frame = make_frame(
            step,
            gray=int(rng.integers(256)),
            ee_xyz=tuple(rng.normal(0, 0.2, 3)),
            ee_quat=tuple(quaternion / np.linalg.norm(quaternion)),
            fingers=float(rng.uniform(0.01, 0.04)),
        )
        frame.rgb[:8] = rng.integers(0, 256, (8, 32, 3))
        yield frame


def play(policy: MimicPolicyController, worker: int, meet: Callable[[], Any]) -> dict[str, np.ndarray]:
    """Every episode of one worker, one after the other with the same controller."""
    found = {}
    for number in range(EPISODES):
        rows = []
        for i, frame in enumerate(recorded_frames(worker, number)):
            if i in (0, CHANGE if (worker, number) == (1, 0) else 0):
                text = TASKS[number if i == 0 else 1]
                session = policy.start(Episode(f"episode/{number}", text, frame))
            meet()
            action = session.step(frame)
            rows.append([*action.world_vector, *action.rot_axangle, action.gripper, action.terminate])
        found[f"{worker}/{number}"] = np.array(rows, dtype=np.float64)
    return found


def controller(client: Any, execute: int) -> MimicPolicyController:
    return MimicPolicyController(client, PolicyConfig(kind="mimic", mimic_execute=execute))


@pytest.mark.parametrize("execute", [1, 5, CHUNK])
def test_several_workers_execute_what_they_did_with_sessions(execute) -> None:
    vendor, requests = Vendor(execute), []
    answer = make_mimic_handler(vendor)
    before = dict(vars(vendor))
    meet = Barrier(WORKERS).wait  # so that the requests of all workers arrive together

    def handler(req: dict[str, Any]) -> dict[str, Any]:
        requests.append(req)
        return answer(req)

    with rpc_server(handler) as socket, ThreadPoolExecutor(WORKERS) as pool:
        policies = [controller(MimicClient(socket), execute) for _ in range(WORKERS)]
        found = [pool.submit(play, policy, worker, meet) for worker, policy in enumerate(policies)]
        actions = {f"{execute}/{key}": rows for each in found for key, rows in each.result().items()}
    with np.load(RECORDED) as archive:
        recorded = {key: archive[key] for key in archive.files if key.startswith(f"{execute}/")}
    assert actions.keys() == recorded.keys() and len(actions) == WORKERS * EPISODES
    for key, rows in recorded.items():
        np.testing.assert_allclose(actions[key], rows, rtol=0, atol=1e-6, err_msg=key)
    # One request for each chunk, and a new episode starts a new one.
    whole = -(-STEPS // execute)
    assert len(requests) == (WORKERS * EPISODES - 1) * whole - (-CHANGE // execute) - (-(STEPS - CHANGE) // execute)
    assert vars(vendor) == before and not vendor._viz_records and not vendor._obs_hist


def test_a_chunk_shorter_than_execute_is_an_error() -> None:
    with rpc_server(make_mimic_handler(Vendor(CHUNK + 1))) as socket:
        session = controller(MimicClient(socket), CHUNK + 1).start(Episode("k", TASKS[0], make_frame()))
        with pytest.raises(ValueError, match="execute is 17, but a chunk has 16 actions"):
            session.step(make_frame())


def test_another_control_mode_is_refused() -> None:
    frame = make_frame()
    other = replace(frame, robot=replace(frame.robot, control_mode="pd_joint_pos"))
    policy = controller(SimpleNamespace(infer=lambda *_: pytest.fail("asked the server")), 5)
    with pytest.raises(ValueError, match="requires control mode"):
        policy.start(Episode("k", TASKS[0], other))


def test_an_episode_counts_its_chunks() -> None:
    METER.reset()
    with rpc_server(make_mimic_handler(Vendor(5))) as socket:
        session = controller(MimicClient(socket), 5).start(Episode("k", TASKS[0], next(recorded_frames(0, 0))))
        for frame in recorded_frames(0, 0):
            session.step(frame)
    assert METER.snapshot()["vla"]["calls"] == 5
    assert session.result() == {"driver": "mimic", "move": None, "first_step": 0, "steps": STEPS, "chunks": 5}


def test_each_prompt_is_encoded_once() -> None:
    asked = []
    pipeline = SimpleNamespace(encode_prompt=lambda prompts, **options: asked.append((prompts, options)) or len(asked))
    cache_prompts(pipeline, max_entries=2)
    assert [pipeline.encode_prompt(text) for text in ("a", "b", "a")] == [1, 2, 1]
    assert pipeline.encode_prompt(["a"], max_length=8, return_mask=True) == 3
    assert asked[-1] == (["a"], {"max_length": 8, "return_mask": True})
    assert pipeline.encode_prompt("b") == 4  # it was used least recently


def test_action_steps_change_the_number_and_the_size_of_the_steps() -> None:
    scheduler = SimpleNamespace(num_denoising_steps=35, dt=-1 / 35)
    configure_action_steps(
        SimpleNamespace(model=SimpleNamespace(world2action_pipeline=SimpleNamespace(scheduler=scheduler))), 5
    )
    assert (scheduler.num_denoising_steps, scheduler.dt) == (5, -0.2)


def test_missing_model_files_are_named(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match=r"missing checkpoint files: .*video_backbone.*action_decoder.*bridge"):
        checkpoint_files(tmp_path)
