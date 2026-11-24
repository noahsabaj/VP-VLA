"""mimic-video Controller built on the typed Observation interface and shared MimicRpcClient."""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from vpvla.services.mimic_video import CONTROL_MODE, MimicRpcClient, scale_gripper_opening

from .base import Observation, StepAction


class MimicPolicyController:
    """Learned world-action-model controller communicating with `vpvla.services.mimic_video`."""

    def __init__(
        self,
        rpc_client: MimicRpcClient | None = None,
        host: str = "127.0.0.1",
        port: int = 10093,
        *,
        unix_socket: str | None = None,
        use_shm: bool | None = None,
    ) -> None:
        self.client = rpc_client or MimicRpcClient(host, port, unix_socket=unix_socket, use_shm=use_shm)
        self.session: str | None = None
        self.task_description = ""
        self.chunks = 0

    def _end_session(self) -> None:
        if self.session is not None:
            self.client.end_session(self.session)
            self.session = None

    def reset(self, episode_key: str, instruction: str) -> None:
        self._end_session()
        self.session = uuid.uuid4().hex
        self.task_description = instruction
        self.chunks = 0
        self.client.reset_session(self.session, instruction)

    def step(self, obs: Observation) -> StepAction:
        if obs.robot.control_mode and obs.robot.control_mode != CONTROL_MODE:
            raise ValueError(f"mimic-video requires control mode {CONTROL_MODE!r}, got {obs.robot.control_mode!r}")
        if self.session is None or obs.instruction != self.task_description:
            self.reset("", obs.instruction)
        assert self.session is not None

        ee_p = obs.robot.ee_pose[:3]
        ee_q = obs.robot.ee_pose[3:]
        gripper_open = scale_gripper_opening(obs.robot.finger_mean)
        answer = self.client.step_session(self.session, obs.rgb, self.task_description, ee_p, ee_q, gripper_open)
        self.chunks += int(bool(answer.get("new_chunk", False)))

        world_vec = np.asarray(answer["world_vector"], dtype=np.float64).reshape(3)
        rot_ax = np.asarray(answer["rot_axangle"], dtype=np.float64).reshape(3)
        grip = float(np.asarray(answer["gripper"]).reshape(-1)[0])
        terminate = bool(np.asarray(answer["terminate_episode"]).reshape(-1)[0] > 0)
        return StepAction(
            world_vector=world_vec,
            rot_axangle=rot_ax,
            gripper=grip,
            terminate=terminate,
            raw={"world_vector": world_vec, "rotation_delta": rot_ax, "open_gripper": np.array([(grip + 1.0) / 2.0])},
        )

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        chunks = self.chunks
        self._end_session()
        return {"mode": "vla", "policy": "mimic_video", "chunks": chunks}
