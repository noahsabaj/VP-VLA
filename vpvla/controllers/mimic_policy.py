"""mimic-video Controller built on the typed Observation interface and shared MimicRpcClient.

Supports both raw RGB (`mimic-0` / `mimic-P`) and optional VP-VLA visual-prompt overlays
(`mimic-VP`, burning red/green grasp crosshair + red target bounding box via SAM 3.1 + VLM onto
the 480x640 RGB frame before passing it to mimic-video).
"""

from __future__ import annotations

import uuid
from typing import Any

import numpy as np

from vpvla.services.mimic_video import CONTROL_MODE, MimicRpcClient, scale_gripper_opening
from vpvla.services.visual_prompts import (
    VisualPromptOverlay,
    apply_visual_prompt_overlay,
    detect_visual_prompt,
    extract_place_target,
    extract_target_from_task,
)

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
        sam_client: Any | None = None,
        vlm_client: Any | None = None,
        sam_refresh_every: int = 1,
        sam_threshold: float = 0.5,
        sam_mask_threshold: float = 0.5,
        sam_batch_prompts: bool = True,
    ) -> None:
        self.client = rpc_client or MimicRpcClient(host, port, unix_socket=unix_socket, use_shm=use_shm)
        self.sam = sam_client
        self.vlm = vlm_client
        self.sam_refresh_every = max(1, int(sam_refresh_every))
        self.sam_threshold = float(sam_threshold)
        self.sam_mask_threshold = float(sam_mask_threshold)
        self.sam_batch_prompts = bool(sam_batch_prompts)

        self.session: str | None = None
        self.task_description = ""
        self.chunks = 0
        self._step_count = 0
        self._sam_queries = 0
        self._grasp_object = ""
        self._place_target: str | None = None
        self._cached_overlay: VisualPromptOverlay | None = None
        self._vlm_queried = False

    def _end_session(self) -> None:
        if self.session is not None:
            self.client.end_session(self.session)
            self.session = None

    def reset(self, episode_key: str, instruction: str) -> None:
        self._end_session()
        self.session = uuid.uuid4().hex
        self.task_description = instruction
        self.chunks = 0
        self._step_count = 0
        self._sam_queries = 0
        self._grasp_object = ""
        self._place_target = None
        self._cached_overlay = None
        self._vlm_queried = False
        self.client.reset_session(self.session, instruction)

    def _resolve_vp_targets(self, image: np.ndarray) -> None:
        if self._vlm_queried:
            return
        self._vlm_queried = True
        if not self.task_description.strip():
            self._grasp_object = ""
            self._place_target = None
            return
        if self.vlm is not None:
            res = self.vlm.detect_subtask(
                reference_image=None,
                current_image=image,
                task_description=self.task_description,
                current_subtask=self.task_description,
                next_subtask=None,
                gripper_state="OPEN",
            )
            self._grasp_object = str(res.get("target_object") or "").strip()
            tgt = res.get("target_location")
            self._place_target = str(tgt).strip() if tgt else None
        if not self._grasp_object:
            self._grasp_object = extract_target_from_task(self.task_description)
        if self._place_target is None:
            self._place_target = extract_place_target(self.task_description)

    def _maybe_overlay_vp(self, image: np.ndarray) -> np.ndarray:
        if self.sam is None:
            return image
        self._resolve_vp_targets(image)
        if not self._grasp_object:
            return image
        if self._cached_overlay is None or (self._step_count % self.sam_refresh_every == 0):
            self._cached_overlay = detect_visual_prompt(
                self.sam,
                image,
                self._grasp_object,
                self._place_target,
                threshold=self.sam_threshold,
                mask_threshold=self.sam_mask_threshold,
                batch_prompts=self.sam_batch_prompts,
                top_score_only=True,
            )
            self._sam_queries += 1
        return apply_visual_prompt_overlay(image, self._cached_overlay)

    def step(self, obs: Observation) -> StepAction:
        if obs.robot.control_mode and obs.robot.control_mode != CONTROL_MODE:
            raise ValueError(f"mimic-video requires control mode {CONTROL_MODE!r}, got {obs.robot.control_mode!r}")
        if self.session is None or obs.instruction != self.task_description:
            self.reset("", obs.instruction)
        assert self.session is not None

        rgb = self._maybe_overlay_vp(obs.rgb)
        self._step_count += 1

        ee_p = obs.robot.ee_pose[:3]
        ee_q = obs.robot.ee_pose[3:]
        gripper_open = scale_gripper_opening(obs.robot.finger_mean)
        answer = self.client.step_session(self.session, rgb, self.task_description, ee_p, ee_q, gripper_open)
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
        sam_q = self._sam_queries
        self._end_session()
        return {
            "mode": "vla",
            "policy": "mimic_vp" if self.sam is not None else "mimic_video",
            "chunks": chunks,
            "visual_prompts": self.sam is not None,
            "sam_queries": sam_q,
        }
