"""Autonomous Intervention Monitor, LivePolicyClient, and LiveImitationController.

Replaces the human foot pedal in Live Imitation (Muppidi et al., 2026) with a hardware-real
intervention monitor + `PickAndPlaceController` takeover over `vpvla.services.live_learner`.
"""

from __future__ import annotations

import collections
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from vpvla.services.rpc import RpcClient, ServiceClient
from vpvla.services.sam31 import SAMClient
from vpvla.services.visual_prompts import (
    VisualPromptOverlay,
    apply_visual_prompt_overlay,
    detect_visual_prompt,
    extract_place_target,
    extract_target_from_task,
)

from .base import GRIPPER_OPEN, Observation, StepAction
from .motion import WORKSPACE
from .planner import PickAndPlaceController
from .selector import TwoModelASM

TriggerMode = Literal["progress_watchdog", "curriculum_random", "always_policy"]
HandbackMode = Literal["finish", "after_lift"]


def resize_rgb_chw(image: np.ndarray, image_size: int) -> np.ndarray:
    """Resize an `(H, W, 3)` uint8 RGB image to `(3, image_size, image_size)` uint8."""
    arr = np.asarray(image, dtype=np.uint8)
    if arr.shape[0] != image_size or arr.shape[1] != image_size:
        try:
            import cv2

            arr = cv2.resize(arr, (image_size, image_size), interpolation=cv2.INTER_AREA)
        except ImportError:
            from PIL import Image

            arr = np.asarray(Image.fromarray(arr).resize((image_size, image_size), Image.Resampling.BILINEAR))
    return np.ascontiguousarray(np.transpose(arr, (2, 0, 1)), dtype=np.uint8)


@dataclass
class InterventionConfig:
    """Configuration for the autonomous intervention monitor ('virtual foot pedal')."""

    mode: TriggerMode = "progress_watchdog"
    handback_mode: HandbackMode = "finish"
    seed_episodes: int = 2
    min_policy_version: int = 1
    min_version_for_uncertainty: int = 3
    uncertainty_threshold: float = 0.012  # meters mean translational std across K=8 candidates
    stall_window: int = 10
    stall_dist_m: float = 0.015
    divergence_steps: int = 6
    divergence_eps_m: float = 0.002
    max_missed_grasps: int = 2
    rescue_step: int = 55
    curriculum_steps: tuple[int, int] = (10, 40)
    asm_min_p_plan: float = 0.5
    min_grip: float = 0.0165
    seed: int = 0


class InterventionMonitor:
    """Hardware-real intervention policy deciding when the planner should take over (h_t: 0 -> 1)."""

    def __init__(
        self, cfg: InterventionConfig | None = None, *, asm: TwoModelASM | None = None, episodes_seen: int = 0
    ) -> None:
        self.cfg = cfg or InterventionConfig()
        self.asm = asm
        self._episode_index = episodes_seen
        self._reset_episode_state("", 0)

    def _reset_episode_state(self, episode_key: str, episode_index: int) -> None:
        self.episode_key = episode_key
        self._cur_episode_index = episode_index
        self._ee_history: collections.deque[np.ndarray] = collections.deque(maxlen=max(2, self.cfg.stall_window))
        self._prev_target_dist: float | None = None
        self._diverge_streak = 0
        self._empty_close_streak = 0
        self._missed_grasps = 0
        self._in_missed_close = False
        self._can_intervene = True
        self._takeover_count = 0
        lo, hi = self.cfg.curriculum_steps
        draw = zlib.crc32(f"live_curr/{self.cfg.seed}/{episode_key}".encode())
        self._curriculum_step = lo + (draw % max(1, hi - lo + 1))

    def start_episode(
        self,
        episode_key: str,
        *,
        task_name: str = "",
        first_look_stats: dict[str, Any] | None = None,
        instruction: str | None = None,
    ) -> bool:
        """Initialize per-episode tracking and evaluate optional ASM feasibility gate."""
        idx = self._episode_index
        self._episode_index += 1
        self._reset_episode_state(episode_key, idx)
        if self.cfg.mode == "always_policy":
            self._can_intervene = False
            return False
        if self.asm is not None and first_look_stats is not None:
            dec = self.asm.decide(first_look_stats, task_name, instruction=instruction)
            p_plan = float(dec.get("p_planner", 0.0))
            if "reason" in dec or p_plan < self.cfg.asm_min_p_plan:
                self._can_intervene = False
        return self._can_intervene

    def reset_for_handback(self) -> None:
        """Clear motion watchdogs when control returns from planner back to policy."""
        self._ee_history.clear()
        self._prev_target_dist = None
        self._diverge_streak = 0
        self._empty_close_streak = 0
        self._in_missed_close = False

    def record_takeover(self) -> None:
        self._takeover_count += 1

    @property
    def takeover_count(self) -> int:
        return self._takeover_count

    @staticmethod
    def _outside_workspace(ee_xyz: np.ndarray, margin: float = 0.06) -> bool:
        lo = np.asarray(WORKSPACE[0], dtype=np.float64) - margin
        hi = np.asarray(WORKSPACE[1], dtype=np.float64) + margin
        return bool(np.any(ee_xyz < lo) or np.any(ee_xyz > hi))

    def check_pre_step(self, step_idx: int, *, policy_version: int) -> str | None:
        """Check episode-start triggers before querying the policy."""
        if not self._can_intervene or self.cfg.mode == "always_policy":
            return None
        if self.cfg.mode == "curriculum_random":
            return "curriculum_takeover" if step_idx >= self._curriculum_step else None
        if step_idx == 0 and self._cur_episode_index < self.cfg.seed_episodes:
            return "seed_episode"
        if step_idx == 0 and policy_version < self.cfg.min_policy_version:
            return "untrained_policy"
        if step_idx >= self.cfg.rescue_step:
            return "deadline_rescue"
        return None

    def check_policy_step(
        self,
        obs: Observation,
        action: StepAction,
        *,
        step_idx: int,
        chunk_std: float,
        policy_version: int,
        grasp_xyz: np.ndarray | None = None,
        place_xyz: np.ndarray | None = None,
    ) -> str | None:
        """Inspect a live policy step and return a trigger reason if the planner should take over."""
        if not self._can_intervene or self.cfg.mode == "always_policy":
            return None
        if self.cfg.mode == "curriculum_random":
            return "curriculum_takeover" if step_idx >= self._curriculum_step else None

        if (
            self.cfg.uncertainty_threshold > 0.0
            and policy_version >= self.cfg.min_version_for_uncertainty
            and chunk_std > self.cfg.uncertainty_threshold
        ):
            return "high_uncertainty"

        ee = np.asarray(obs.robot.ee_pose[:3], dtype=np.float64)
        if self._outside_workspace(ee):
            return "out_of_workspace"

        holding = action.gripper < 0.0 and float(obs.robot.finger_mean) >= self.cfg.min_grip
        if action.gripper < 0.0 and float(obs.robot.finger_mean) < self.cfg.min_grip:
            self._empty_close_streak += 1
            if self._empty_close_streak >= 2 and not self._in_missed_close:
                self._missed_grasps += 1
                self._in_missed_close = True
                if self._missed_grasps >= self.cfg.max_missed_grasps:
                    return "missed_grasp"
        else:
            self._empty_close_streak = 0
            if action.gripper > 0.0:
                self._in_missed_close = False

        self._ee_history.append(ee.copy())
        if len(self._ee_history) >= self.cfg.stall_window:
            disp = float(np.linalg.norm(self._ee_history[-1] - self._ee_history[0]))
            if disp < self.cfg.stall_dist_m:
                return "stagnation"

        target = place_xyz if holding else grasp_xyz
        if target is not None:
            dist = float(np.linalg.norm(ee - target))
            if self._prev_target_dist is not None and dist > self._prev_target_dist + self.cfg.divergence_eps_m:
                self._diverge_streak += 1
                if self._diverge_streak >= self.cfg.divergence_steps:
                    return "diverging"
            else:
                self._diverge_streak = 0
            self._prev_target_dist = dist

        if step_idx + 1 >= self.cfg.rescue_step:
            return "deadline_rescue"
        return None


class LivePolicyClient(ServiceClient):
    """Thin RPC client for `vpvla.services.live_learner`."""

    _DEFAULT_PORT = 10099
    _METER_KIND = "vla"

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int | None = None,
        *,
        unix_socket: str | None = None,
        use_shm: bool | None = None,
        rpc: RpcClient | None = None,
    ) -> None:
        super().__init__(host, port, unix_socket=unix_socket, use_shm=use_shm, rpc=rpc)

    def reset_episode(self, session_id: str = "default") -> dict[str, Any]:
        return self._rpc.call({"type": "reset_episode", "session_id": str(session_id)})

    def observe_step(
        self,
        obs_rgb_chw: np.ndarray,
        obs_state: np.ndarray,
        *,
        session_id: str = "default",
        prev_action: np.ndarray | None = None,
        task_id: int = 0,
        routing_override: Any = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "observe_step",
            "session_id": str(session_id),
            "obs_rgb": np.ascontiguousarray(obs_rgb_chw, dtype=np.uint8),
            "obs_state": np.ascontiguousarray(obs_state, dtype=np.float32),
            "task_id": int(task_id),
        }
        if prev_action is not None:
            payload["prev_action"] = np.ascontiguousarray(prev_action, dtype=np.float32)
        if routing_override is not None:
            payload["routing_override"] = routing_override
        return self._rpc.call(payload)

    def infer(
        self,
        obs_rgb_chw: np.ndarray,
        obs_state: np.ndarray,
        *,
        task_id: int = 0,
        num_candidates: int | None = None,
        eta: float | None = None,
        sample_seed: int | None = None,
        session_id: str = "default",
        prev_action: np.ndarray | None = None,
        routing_override: Any = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "infer",
            "session_id": str(session_id),
            "obs_rgb": np.ascontiguousarray(obs_rgb_chw, dtype=np.uint8),
            "obs_state": np.ascontiguousarray(obs_state, dtype=np.float32),
            "task_id": int(task_id),
        }
        if num_candidates is not None:
            payload["num_candidates"] = int(num_candidates)
        if sample_seed is not None:
            payload["sample_seed"] = int(sample_seed)
        if eta is not None:
            payload["eta"] = float(eta)
        if prev_action is not None:
            payload["prev_action"] = np.ascontiguousarray(prev_action, dtype=np.float32)
        if routing_override is not None:
            payload["routing_override"] = routing_override
        return self._rpc.call(payload)

    def commit_episode(
        self,
        *,
        frames: np.ndarray,
        states: np.ndarray,
        actions: np.ndarray,
        intervened: np.ndarray,
        success: bool,
        task_id: int = 0,
        is_offline: bool = False,
    ) -> dict[str, Any]:
        return self._rpc.call(
            {
                "type": "commit_episode",
                "frames": np.ascontiguousarray(frames, dtype=np.uint8),
                "states": np.ascontiguousarray(states, dtype=np.float32),
                "actions": np.ascontiguousarray(actions, dtype=np.float32),
                "intervened": np.ascontiguousarray(intervened, dtype=np.bool_),
                "success": bool(success),
                "task_id": int(task_id),
                "is_offline": bool(is_offline),
            }
        )

    def train_steps(self, steps: int) -> dict[str, Any]:
        return self._rpc.call({"type": "train_steps", "steps": int(steps)})

    def status(self) -> dict[str, Any]:
        return self._rpc.call({"type": "status"})

    def pause(self) -> dict[str, Any]:
        return self._rpc.call({"type": "pause"})

    def resume(self) -> dict[str, Any]:
        return self._rpc.call({"type": "resume"})

    def save_checkpoint(self, path: str, *, include_buffer: bool = True) -> dict[str, Any]:
        return self._rpc.call({"type": "checkpoint", "path": str(path), "include_buffer": bool(include_buffer)})

    def load_checkpoint(self, path: str, *, load_buffer: bool = True) -> dict[str, Any]:
        return self._rpc.call({"type": "load_checkpoint", "path": str(path), "load_buffer": bool(load_buffer)})


class LiveImitationController:
    """Meta-controller pairing `LivePolicyClient` + `PickAndPlaceController` + `InterventionMonitor`."""

    def __init__(
        self,
        policy_client: LivePolicyClient,
        planner: PickAndPlaceController | None = None,
        monitor: InterventionMonitor | None = None,
        *,
        image_size: int = 128,
        execute_steps: int = 3,
        task_id: int = 0,
        commit_to_learner: bool = True,
        run_first_look: bool = True,
        use_visual_prompts: bool = False,
        sam_client: SAMClient | None = None,
        sam_refresh_every: int = 4,
        chunk_blend_alpha: float = 0.0,
        eval_ddim_eta: float | None = None,
        eval_seed: int | None = None,
        use_episode_memory: bool = False,
        session_id: str = "default",
        obs_frame_transform: Callable[[Observation, np.ndarray, int], np.ndarray] | None = None,
        routing_override_fn: Callable[[int], Any] | None = None,
    ) -> None:
        if execute_steps <= 0:
            raise ValueError(f"execute_steps must be positive, got {execute_steps}")
        self.policy = policy_client
        self.planner = planner
        self.monitor = monitor or InterventionMonitor(InterventionConfig(mode="always_policy"))
        self.image_size = int(image_size)
        self.execute_steps = int(execute_steps)
        self.task_id = int(task_id)
        self.commit_to_learner = bool(commit_to_learner)
        self.run_first_look = bool(run_first_look and planner is not None and self.monitor.cfg.mode != "always_policy")
        self.use_visual_prompts = bool(use_visual_prompts)
        self.sam = sam_client
        self.sam_refresh_every = max(1, int(sam_refresh_every))
        self.chunk_blend_alpha = float(chunk_blend_alpha)
        self.eval_ddim_eta = eval_ddim_eta
        self.eval_seed = eval_seed
        self.use_episode_memory = bool(use_episode_memory)
        self.session_id = str(session_id)
        self.obs_frame_transform = obs_frame_transform
        self.routing_override_fn = routing_override_fn

        if self.planner is not None:
            self.planner.pause_after_lift = self.monitor.cfg.handback_mode == "after_lift"
        self._reset_state("", "")

    def _reset_state(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self.instruction = instruction
        self.phase: Literal["policy", "planner"] = "policy"
        self._step_count = 0
        self._last_open = 1.0
        self._last_policy_gripper = GRIPPER_OPEN
        self._last_action_vec: np.ndarray | None = None
        self._chunk_queue: collections.deque[np.ndarray] = collections.deque()
        self._first_look_done = False
        self._cached_overlay: VisualPromptOverlay | None = None
        self._policy_queries = 0
        self._policy_version = 0
        self._policy_version_start: int | None = None
        self._trigger_reasons: list[str] = []
        self._weight_ages_ms: list[float] = []
        self._chunk_stds: list[float] = []
        self._frames: list[np.ndarray] = []
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._intervened: list[bool] = []
        self._router_timeline: list[dict[str, Any]] = []
        self._takeover_steps: list[int] = []
        self._handback_steps: list[int] = []
        self._grasp_contact_steps: list[int] = []
        self._was_holding = False

    def reset(self, episode_key: str, instruction: str) -> None:
        self._reset_state(episode_key, instruction)
        if self.obs_frame_transform is not None and hasattr(self.obs_frame_transform, "reset"):
            self.obs_frame_transform.reset(episode_key, instruction)
        if self.planner is not None:
            self.planner.pause_after_lift = self.monitor.cfg.handback_mode == "after_lift"
            self.planner.reset(episode_key, instruction)
        if self.use_episode_memory:
            self.policy.reset_episode(self.session_id)
        try:
            st = self.policy.status()
            self._policy_version = int(st.get("policy_version", 0))
            self._policy_version_start = self._policy_version
        except Exception:
            self._policy_version = 0

    def _task_name(self) -> str:
        return self.episode_key.split("/")[0] if "/" in self.episode_key else self.episode_key

    def _encode_obs_frame(self, obs: Observation) -> np.ndarray:
        base = resize_rgb_chw(obs.rgb, self.image_size)
        if not self.use_visual_prompts:
            return base
        if self.sam is not None and (self._cached_overlay is None or (self._step_count % self.sam_refresh_every == 0)):
            obj = extract_target_from_task(obs.instruction)
            tgt = extract_place_target(obs.instruction)
            self._cached_overlay = detect_visual_prompt(self.sam, obs.rgb, obj, tgt, top_score_only=True)
        overlaid = (
            apply_visual_prompt_overlay(obs.rgb, self._cached_overlay) if self._cached_overlay is not None else obs.rgb
        )
        vp = resize_rgb_chw(overlaid, self.image_size)
        return np.concatenate([base, vp], axis=0)

    def _start_takeover(self, obs: Observation, reason: str) -> None:
        assert self.planner is not None
        self.phase = "planner"
        self._chunk_queue.clear()
        self._trigger_reasons.append(reason)
        self.monitor.record_takeover()
        # Only allow one handback per episode; a second takeover finishes the episode cleanly
        if self.monitor.takeover_count > 1:
            self.planner.pause_after_lift = False
        if self._step_count == 0 and self._first_look_done:
            # Frame-0 first look already planned pregrasp; start executing directly
            return
        self.planner.begin_takeover(obs, self._last_policy_gripper)

    def _record_router_step(self, step_idx: int, reply: dict[str, Any], phase: str) -> None:
        if "kv_retained_frac" in reply:
            self._router_timeline.append(
                {
                    "step": int(step_idx),
                    "phase": phase,
                    "kv_retained_frac": float(reply["kv_retained_frac"]),
                    "per_layer_kv_frac": list(reply.get("per_layer_kv_frac", [])),
                }
            )

    def _query_live_policy(
        self,
        frame_chw: np.ndarray,
        state_8d: np.ndarray,
        prev_action: np.ndarray,
        step_idx: int,
    ) -> tuple[np.ndarray, float]:
        override = self.routing_override_fn(step_idx) if self.routing_override_fn is not None else None
        # Pair the DDIM initial noise across rerouting arms. Do not leak the near/far task
        # label into the noise stream for two cue-flash trials with the same layout.
        sample_seed = None
        if self.eval_seed is not None:
            layout = self.episode_key.split("/", 1)[-1]
            sample_seed = zlib.crc32(f"eval/{self.eval_seed}/{layout}/{step_idx}".encode())
        reply = self.policy.infer(
            frame_chw,
            state_8d,
            task_id=self.task_id,
            eta=self.eval_ddim_eta,
            sample_seed=sample_seed,
            session_id=self.session_id,
            prev_action=prev_action if self.use_episode_memory else None,
            routing_override=override,
        )
        self._record_router_step(step_idx, reply, "policy_infer")
        chunk = np.asarray(reply["action_chunk"], dtype=np.float64)
        chunk_std = float(reply.get("chunk_std", 0.0))
        self._policy_version = int(reply.get("policy_version", self._policy_version))
        if self._policy_version_start is None:
            self._policy_version_start = self._policy_version
        self._weight_ages_ms.append(float(reply.get("weight_age_ms", 0.0)))
        self._chunk_stds.append(chunk_std)
        self._policy_queries += 1

        if self.chunk_blend_alpha > 0.0 and self._last_action_vec is not None and len(chunk) > 0:
            a = self.chunk_blend_alpha
            chunk[0, :6] = (1.0 - a) * chunk[0, :6] + a * self._last_action_vec[:6]

        take = min(self.execute_steps, len(chunk))
        for i in range(1, take):
            self._chunk_queue.append(chunk[i])
        return chunk[0], chunk_std

    def step(self, obs: Observation) -> StepAction:
        # The demo module also imports the controller types. Keep either package importable first.
        from vpvla.training.demos import action_from_label, label_from_action, state_from_ee_pose

        step_idx = self._step_count
        if step_idx == 0:
            first_look_stats: dict[str, Any] | None = None
            if self.planner is not None:
                if hasattr(self.planner.task_planner, "observe"):
                    self.planner.task_planner.observe(obs)
                self.planner.motion.ensure_home(obs)
                if self.run_first_look:
                    first_look_stats = self.planner.first_look(obs)
                    self._first_look_done = True
            self.monitor.start_episode(
                self.episode_key,
                task_name=self._task_name(),
                first_look_stats=first_look_stats,
                instruction=self.instruction,
            )

        frame_chw = self._encode_obs_frame(obs)
        if self.obs_frame_transform is not None:
            frame_chw = np.ascontiguousarray(self.obs_frame_transform(obs, frame_chw, step_idx), dtype=np.uint8)
        state_8d = state_from_ee_pose(obs.robot.ee_pose, self._last_open).astype(np.float32)
        prev_action = (
            self._last_action_vec.astype(np.float32)
            if self._last_action_vec is not None
            else np.zeros(7, dtype=np.float32)
        )

        # Check handback from planner back to policy if planner paused after lift
        if self.phase == "planner" and self.planner is not None and self.planner.phase == "await_handback":
            self.phase = "policy"
            self._chunk_queue.clear()
            self.monitor.reset_for_handback()
            self._handback_steps.append(step_idx)

        if self.phase == "policy" and self.planner is not None:
            pre_reason = self.monitor.check_pre_step(step_idx, policy_version=self._policy_version)
            if pre_reason is not None:
                self._takeover_steps.append(step_idx)
                self._start_takeover(obs, pre_reason)

        intervened = self.phase == "planner"
        memory_observed = False
        if not intervened:
            if self._chunk_queue:
                act_vec = self._chunk_queue.popleft()
                chunk_std = self._chunk_stds[-1] if self._chunk_stds else 0.0
            else:
                act_vec, chunk_std = self._query_live_policy(frame_chw, state_8d, prev_action, step_idx)
                memory_observed = True
            action = action_from_label(act_vec)
            self._last_policy_gripper = action.gripper

            if self.planner is not None:
                grasp_xyz, place_xyz = self.planner.current_targets()
                reason = self.monitor.check_policy_step(
                    obs,
                    action,
                    step_idx=step_idx,
                    chunk_std=chunk_std,
                    policy_version=self._policy_version,
                    grasp_xyz=grasp_xyz,
                    place_xyz=place_xyz,
                )
                if reason is not None:
                    self._takeover_steps.append(step_idx)
                    self._start_takeover(obs, reason)
                    intervened = True
                    action = self.planner.step(obs)
        else:
            assert self.planner is not None
            action = self.planner.step(obs)

        # Synchronize Ark episodic memory on queued chunk steps and (when handback is enabled) planner steps
        need_memory_sync = (not intervened) or (self.monitor.cfg.handback_mode != "finish")
        if self.use_episode_memory and not memory_observed and need_memory_sync:
            override = self.routing_override_fn(step_idx) if self.routing_override_fn is not None else None
            obs_reply = self.policy.observe_step(
                frame_chw,
                state_8d,
                session_id=self.session_id,
                prev_action=prev_action,
                task_id=self.task_id,
                routing_override=override,
            )
            self._record_router_step(step_idx, obs_reply, "planner" if intervened else "policy_chunk")

        holding_now = action.gripper < 0.0 and float(obs.robot.finger_mean) >= self.monitor.cfg.min_grip
        if holding_now and not self._was_holding:
            self._grasp_contact_steps.append(step_idx)
        self._was_holding = holding_now

        label = label_from_action(action).astype(np.float32)
        self._last_open = float(label[6])
        self._last_action_vec = label.astype(np.float64)
        self._step_count += 1

        if self.commit_to_learner:
            self._frames.append(frame_chw)
            self._states.append(state_8d)
            self._actions.append(label)
            self._intervened.append(intervened)

        return action

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        planner_data = self.planner.finish_episode(success, info) if self.planner is not None else {}
        commit_res: dict[str, Any] = {}
        if self.commit_to_learner and self._actions:
            commit_res = self.policy.commit_episode(
                frames=np.stack(self._frames, axis=0),
                states=np.stack(self._states, axis=0),
                actions=np.stack(self._actions, axis=0),
                intervened=np.asarray(self._intervened, dtype=np.bool_),
                success=bool(success),
                task_id=self.task_id,
            )

        total_steps = len(self._intervened) if self.commit_to_learner else self._step_count
        intervened_steps = int(sum(self._intervened)) if self._intervened else 0
        policy_steps = max(0, total_steps - intervened_steps)
        return {
            **planner_data,
            **(self.obs_frame_transform.metadata() if hasattr(self.obs_frame_transform, "metadata") else {}),
            "mode": "live_imitation",
            "trigger_mode": self.monitor.cfg.mode,
            "handback_mode": self.monitor.cfg.handback_mode,
            "trigger_reasons": list(self._trigger_reasons),
            "intervened_steps": intervened_steps,
            "policy_steps": policy_steps,
            "autonomy_frac": float(policy_steps / total_steps) if total_steps > 0 else 1.0,
            "policy_queries": self._policy_queries,
            "policy_version_start": self._policy_version_start,
            "policy_version_end": self._policy_version,
            "median_weight_age_ms": float(np.median(self._weight_ages_ms)) if self._weight_ages_ms else 0.0,
            "median_chunk_std": float(np.median(self._chunk_stds)) if self._chunk_stds else 0.0,
            "takeover_steps": list(self._takeover_steps),
            "handback_steps": list(self._handback_steps),
            "grasp_contact_steps": list(self._grasp_contact_steps),
            "router_timeline": list(self._router_timeline),
            "mean_kv_retained_frac": (
                float(np.mean([e["kv_retained_frac"] for e in self._router_timeline])) if self._router_timeline else None
            ),
            "commit": commit_res,
        }
