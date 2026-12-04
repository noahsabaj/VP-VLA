"""DAgger TakeoverController: runs a learned policy for N random steps, then hands off to PickAndPlaceController."""

from __future__ import annotations

import zlib
from typing import Any

from .base import GRIPPER_OPEN, Controller, Observation, StepAction
from .planner import PickAndPlaceController


class TakeoverController:
    """Thin meta-controller wrapping any policy + PickAndPlaceController for DAgger correction collection."""

    def __init__(
        self,
        policy: Controller,
        planner: PickAndPlaceController,
        takeover_steps: tuple[int, int],
        *,
        seed: int | None = 0,
    ) -> None:
        lo, hi = takeover_steps
        if not 1 <= lo <= hi:
            raise ValueError(f"takeover_steps must satisfy 1 <= lo <= hi, got {takeover_steps}")
        self.policy = policy
        self.planner = planner
        self.takeover_steps = (int(lo), int(hi))
        self.seed = seed

        self.episode_key = ""
        self.step_count = 0
        self.takeover_step = lo
        self.phase = "policy"  # "policy" | "planner" | "skipped"
        self.takeover_kind: str | None = None
        self.last_policy_gripper = GRIPPER_OPEN

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self.step_count = 0
        lo, hi = self.takeover_steps
        draw = zlib.crc32(f"takeover/{self.seed}/{episode_key}".encode())
        self.takeover_step = lo + draw % (hi - lo + 1)
        self.phase = "policy"
        self.takeover_kind = None
        self.last_policy_gripper = GRIPPER_OPEN
        self.policy.reset(episode_key, instruction)
        self.planner.reset(episode_key, instruction)

    def step(self, obs: Observation) -> StepAction:
        if self.step_count == 0:
            self.planner.motion.ensure_home(obs)
        self.step_count += 1

        if self.phase == "policy":
            if self.step_count <= self.takeover_step:
                action = self.policy.step(obs)
                self.last_policy_gripper = action.gripper
                return action
            if obs.step_info is not None and obs.step_info.get("success"):
                self.phase = "skipped"
                self.takeover_kind = "skipped"
                return self.policy.step(obs)
            self.phase = "planner"
            info = self.planner.begin_takeover(obs, self.last_policy_gripper)
            self.takeover_kind = str(info["takeover"])

        if self.phase == "skipped":
            return self.policy.step(obs)
        return self.planner.step(obs)

    def demo_metadata(self) -> dict[str, Any]:
        took_over = self.takeover_kind in ("holding", "grasp")
        return {
            "controller": "takeover",
            "takeover": self.takeover_kind,
            "first_step": self.takeover_step if took_over else None,
        }

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        planner_data = self.planner.finish_episode(success, info)
        policy_data = self.policy.finish_episode(success, info)
        return {
            **planner_data,
            "mode": "takeover",
            "takeover_step": self.takeover_step,
            "takeover": self.takeover_kind,
            "policy_data": policy_data,
        }
