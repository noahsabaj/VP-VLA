"""Clean pick-and-place motion-planning controller composed from MotionExecutor + ObjectLocalizer + TaskPlanner.

Replaces the 857-line monolithic PlannerClient:
- Motion planning, waypoint resampling, settling, and gripper holds live in `MotionExecutor`.
- SAM 3.1 localization and first-frame ASM features live in `ObjectLocalizer`.
- High-level task decomposition (rule / vlm / vp / saved answers) lives in `TaskPlanner`.
- Routing (`SelectorController`) and DAgger handoff (`TakeoverController`) wrap this controller externally.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from vpvla.scenes.noise import DepthNoise, MissingDepth
from vpvla.sim.timing import METER

from .base import GRIPPER_CLOSED, GRIPPER_OPEN, Observation, StepAction
from .geometry import CameraView, corridor_points, grasp_orientation, path_length, rotation_angle
from .motion import WORKSPACE, MotionExecutor
from .perception import LocatedObject, ObjectLocalizer
from .task_planners import MoveStep, RuleTaskPlanner, TaskPlanner


class PickAndPlaceController:
    """Single- and multi-step pick-and-place controller backed by MPlib + SAM 3.1."""

    def __init__(
        self,
        motion: MotionExecutor,
        localizer: ObjectLocalizer,
        task_planner: TaskPlanner | None = None,
        *,
        depth_noise: DepthNoise | None = None,
        missing_depth: MissingDepth | None = None,
        pregrasp_height: float = 0.06,
        place_height: float = 0.05,
        min_grip: float = 0.0165,
        grasp_retries: int = 1,
        retry_perturb_m: float = 0.015,
        retry_lower_z_m: float = 0.005,
        pause_between_steps: bool = False,
    ) -> None:
        self.motion = motion
        self.localizer = localizer
        self.task_planner: TaskPlanner = task_planner if task_planner is not None else RuleTaskPlanner()
        self.depth_noise = depth_noise if depth_noise is not None else DepthNoise("none")
        self.missing_depth = missing_depth if missing_depth is not None else MissingDepth("none")
        self.pregrasp_height = pregrasp_height
        self.place_height = place_height
        self.min_grip = min_grip
        self.grasp_retries = grasp_retries
        self.retry_perturb_m = float(retry_perturb_m)
        self.retry_lower_z_m = float(retry_lower_z_m)
        self.pause_between_steps = bool(pause_between_steps)

        self.episode_key = ""
        self.instruction = ""
        self._clear()

    def _clear(self) -> None:
        self.phase = "start"
        self.motion.reset_state()
        self.steps: list[MoveStep] = []
        self.step_index = 0
        self.grasp: LocatedObject | None = None
        self.hold_offset = 0.0
        self.place_top = 0.0
        self.retries_left = self.grasp_retries
        self.retry_attempt = 0
        self.first_look_done = False
        self.target_depth_missing = False
        self.step_count = 0
        self.ee_trace: list[np.ndarray] = []
        self.transit_contact = False
        self.stats: dict[str, Any] = {
            "mode": "planner",
            "planner": getattr(self.motion.planner, "name", "mplib"),
            "task_source": self.task_planner.source,
            "depth_noise": self.depth_noise.level,
            "missing_depth": self.missing_depth.mode,
            "target_depth_missing": False,
            "sam_model": self.localizer.sam_model,
            "plans": [],
            "features": {},
            "failure": None,
        }

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self.instruction = instruction
        self._clear()
        self.depth_noise.new_episode(episode_key)
        self.target_depth_missing = self.missing_depth.new_episode(episode_key)
        self.stats["target_depth_missing"] = self.target_depth_missing

    def _no_depth_ids(self, obs: Observation) -> tuple[int, ...]:
        if not self.target_depth_missing or obs.sim_truth is None:
            return ()
        return obs.sim_truth.target_actor_ids

    @property
    def runtime_failure(self) -> str | None:
        """Return failure reason when the planner terminated early due to grasp/plan failure."""
        if self.phase != "done":
            return None
        fail = self.stats.get("failure")
        return str(fail) if fail else None

    def is_holding(self, obs: Observation) -> bool:
        """Proprioceptive hardware-real check: gripper commanded closed and fingers resting on an object."""
        return float(obs.robot.finger_mean) >= self.min_grip and self.motion.gripper < 0.0

    def inspect_step(self, obs: Observation, step_index: int) -> dict[str, Any]:
        """Inspect and pre-plan MoveStep `step_index` on live frame `obs`, returning step-local ASM stats."""
        self.step_index = int(step_index)
        self.retries_left = self.grasp_retries
        self.retry_attempt = 0
        self.stats["failure"] = None
        step_features: dict[str, Any] = {}
        plans_before = len(self.stats["plans"])
        self._approach(obs, is_first_look=False, features_override=step_features, locate_place=True)
        step_plans = self.stats["plans"][plans_before:]
        return {
            "task_source": self.task_planner.source,
            "vlm_plan_feasible": bool(self.stats.get("vlm_plan_feasible", True)),
            "plans": step_plans,
            "features": step_features,
            "failure": self.stats.get("failure"),
        }

    def first_look(self, obs: Observation) -> dict[str, Any]:
        """Run frame-0 task planning, object localization, feature extraction, and pregrasp planning.

        Called automatically on step 1 in standalone mode, or invoked explicitly by `SelectorController`
        so the ASM can inspect `self.stats` before deciding whether the planner or policy runs.
        """
        if self.first_look_done:
            return self.stats
        t0, c0 = time.perf_counter(), time.process_time()
        self.motion.start_episode(self.episode_key, obs)
        self._approach(obs, is_first_look=True)
        self.stats["first_look_seconds"] = time.perf_counter() - t0
        self.stats["first_look_cpu_seconds"] = time.process_time() - c0
        self.stats["first_look_model"] = METER.snapshot()
        return self.stats

    def begin_takeover(self, obs: Observation, last_policy_gripper: float) -> dict[str, Any]:
        """DAgger takeover entry point called by `TakeoverController` after a policy drove N steps."""
        self.motion.ensure_home(obs)
        self.motion.seed_episode(self.episode_key)
        grip = float(obs.robot.finger_mean)
        holding = last_policy_gripper < 0.0 and grip >= self.min_grip
        info = {"takeover": "holding" if holding else "grasp", "takeover_grip": grip}
        self.stats.update(info)
        if not holding:
            self.motion.gripper = GRIPPER_OPEN
            self._approach(obs, is_first_look=False)
            return info

        # Holding the object: locate it, compute hold_offset, and lift straight up
        self.first_look_done = True
        self.motion.gripper = GRIPPER_CLOSED
        plan = self.task_planner.plan(self.episode_key, obs.instruction, obs.rgb)
        self.steps = plan.steps
        self.step_index = 0
        view = self.motion.obstacle_view(obs, self.depth_noise, no_depth_ids=self._no_depth_ids(obs))
        held = self.localizer.locate(
            obs,
            view,
            self.steps[0].object_name if self.steps else None,
            "grasp",
            point=self.steps[0].object_point if self.steps else None,
            step_index=0,
        )
        if held is None:
            self.stats["failure"] = "held object not found"
            self.phase = "done"
            return info
        self.grasp = held
        self.hold_offset = float(obs.robot.ee_pose[2] - held.bottom)
        target = obs.robot.target_pose
        self.motion.start_straight(target, np.r_[target[:2], target[2] + 0.08, target[3:]])
        self.phase = "lift"
        return info

    def step(self, obs: Observation) -> StepAction:
        self.step_count += 1
        if self.phase == "start":
            self.first_look(obs)
        if self.phase == "done":
            return self.motion.command(obs, None, terminate=True)

        if self.phase.startswith("transit"):
            self.ee_trace.append(obs.robot.ee_pose[:3].copy())
            if self.step_index == 0 and obs.sim_truth is not None and obs.sim_truth.check_transit_contact is not None:
                if obs.sim_truth.check_transit_contact(self.phase == "transit_place"):
                    self.transit_contact = True

        # Active gripper hold?
        if self.motion.hold_remaining > 0:
            action = self.motion.pop_gripper_hold(obs)
            if self.motion.hold_remaining == 0:
                self._advance_phase(obs)
            assert action is not None
            return action

        # Active waypoint queue or settling on transit?
        allow_settle = self.phase.startswith("transit")
        if self.motion.queue:
            action = self.motion.pop_waypoint_or_settle(obs, allow_settle=False)
            assert action is not None
            return action
        if allow_settle and (settle_action := self.motion.pop_waypoint_or_settle(obs, allow_settle=True)) is not None:
            return settle_action

        # Phase finished -> transition
        self._advance_phase(obs)
        if self.phase == "done":
            return self.motion.command(obs, None, terminate=True)
        if self.motion.hold_remaining > 0 or not self.motion.queue:
            return self.motion.command(obs, None)
        action = self.motion.pop_waypoint_or_settle(obs, allow_settle=False)
        assert action is not None
        return action

    def finish_episode(self, success: bool, info: dict[str, Any]) -> dict[str, Any]:
        return {
            **self.stats,
            "ee_path_length_planner": path_length(np.array(self.ee_trace)) if self.ee_trace else 0.0,
            "transit_contact": self.transit_contact,
        }

    # ---- State transitions --------------------------------------------------

    def _approach(
        self,
        obs: Observation,
        *,
        is_first_look: bool,
        features_override: dict[str, Any] | None = None,
        locate_place: bool = False,
    ) -> None:
        if is_first_look:
            self.first_look_done = True
            plan = self.task_planner.plan(self.episode_key, obs.instruction, obs.rgb)
            self.stats.update(plan.metadata)
            self.stats["vlm_plan_feasible"] = plan.feasible
            if plan.source != "rule":
                self.stats["steps_done"] = 0
                self.stats["vlm_plan_sam"] = []
            if not plan.feasible or not plan.steps:
                prefix = "VLM plan: not pick-and-place" if plan.source == "vlm" else "VLM marks: no target"
                self.stats["failure"] = prefix + (f" ({plan.error})" if plan.error and plan.source == "vlm" else "")
                self.phase = "done"
                return
            self.steps = plan.steps
            self.step_index = 0

        move = self.steps[self.step_index]
        view = self.motion.obstacle_view(obs, self.depth_noise, no_depth_ids=self._no_depth_ids(obs))
        feat_out = (
            features_override if features_override is not None else (self.stats["features"] if is_first_look else None)
        )
        sam_log = self.stats.get("vlm_plan_sam")

        grasp = self.localizer.locate(
            obs,
            view,
            move.object_name,
            "grasp",
            point=move.object_point if is_first_look else None,
            step_index=self.step_index,
            features_out=feat_out,
            vlm_sam_log=sam_log,
        )
        if grasp is not None:
            self._record_loc_stats("grasp", grasp)

        if is_first_look or locate_place:
            place = self.localizer.locate(
                obs,
                view,
                move.target_name,
                "place",
                point=move.target_point if is_first_look else None,
                step_index=self.step_index,
                features_out=feat_out,
                vlm_sam_log=sam_log,
            )
            if place is not None:
                self._record_loc_stats("place", place)
            if is_first_look and sam_log and any(entry["rejected"] for entry in sam_log):
                self.stats["failure"] = "VLM plan: SAM score below the minimum"
                self.phase = "done"
                return

        if grasp is None:
            self.stats["failure"] = "grasp object not found"
            self.phase = "done"
            return

        self.grasp = grasp
        grasp_xy = grasp.center.copy()
        if self.retry_attempt > 0 and self.retry_perturb_m > 0.0:
            offset_xy = self._retry_offset_xy(grasp, self.retry_attempt)
            grasp_xy = grasp_xy + offset_xy
            self.stats.setdefault("retry_offsets_xy", []).append(offset_xy.tolist())
        home = self.motion.ensure_home(obs)
        orient = grasp_orientation(home, grasp.points_xy)
        goal = np.concatenate([[grasp_xy[0], grasp_xy[1], grasp.top + self.pregrasp_height], orient])

        if feat_out is not None:
            feat_out["grasp_turn_rad"] = rotation_angle(np.r_[np.zeros(3), home], np.r_[np.zeros(3), orient])
            feat_out["grasp_reach_m"] = float(np.linalg.norm(grasp.center - obs.robot.target_pose[:2]))
            cloud = view.obstacle_cloud(voxel=0.01, workspace=WORKSPACE)
            feat_out["pregrasp_corridor_points"] = corridor_points(cloud, obs.robot.ee_pose[:3], goal[:3])

        if not self._plan_move(obs, goal, view, label="pregrasp"):
            self.phase = "done"
            return
        self.phase = "transit_pregrasp"

    def _retry_offset_xy(self, grasp: LocatedObject, attempt: int) -> np.ndarray:
        """Perturb retry grasp along the object's major axis so retries don't repeat identical misses."""
        sign = 1.0 if attempt % 2 == 1 else -1.0
        pts = grasp.points_xy
        if pts is None or len(pts) < 10:
            return np.array([sign * self.retry_perturb_m, 0.0], dtype=np.float64)
        centered = pts - pts.mean(axis=0)
        _, evecs = np.linalg.eigh(centered.T @ centered)
        major = evecs[:, -1]
        proj = centered @ major
        half_span = 0.5 * float(np.percentile(proj, 90) - np.percentile(proj, 10))
        step = min(self.retry_perturb_m, max(0.004, 0.45 * half_span))
        return (sign * step) * np.asarray(major, dtype=np.float64)

    def _advance_phase(self, obs: Observation) -> None:
        phase = self.phase
        target = obs.robot.target_pose

        if phase == "transit_pregrasp":
            assert self.grasp is not None and self.motion.active_goal is not None
            self.stats["pregrasp_error"] = self.motion.distance_to(obs, self.motion.active_goal)
            grasp_z = max(0.5 * (self.grasp.top + self.grasp.bottom), self.grasp.bottom + 0.01)
            if self.retry_attempt > 0 and self.retry_lower_z_m > 0.0:
                grasp_z = max(grasp_z - self.retry_lower_z_m, self.grasp.bottom + 0.004)
            self.hold_offset = grasp_z - self.grasp.bottom
            self.motion.start_straight(target, np.r_[target[:2], grasp_z, target[3:]])
            self.phase = "descend"

        elif phase == "descend":
            self.motion.start_gripper(GRIPPER_CLOSED)
            self.phase = "close"

        elif phase == "close":
            self.motion.start_straight(target, np.r_[target[:2], target[2] + 0.08, target[3:]])
            self.phase = "lift"

        elif phase == "lift":
            grip = float(obs.robot.finger_mean)
            self.stats.setdefault("grip_after_lift", []).append(grip)
            if grip < self.min_grip:
                if self.retries_left > 0:
                    self.retries_left -= 1
                    self.retry_attempt += 1
                    self.stats["grasp_retries"] = self.stats.get("grasp_retries", 0) + 1
                    self.motion.start_gripper(GRIPPER_OPEN)
                    self.phase = "reopen"
                    return
                self.stats["failure"] = "grasp missed"
                self.phase = "done"
                return

            move = self.steps[self.step_index]
            view = self.motion.obstacle_view(
                obs, self.depth_noise, ignore_held=True, no_depth_ids=self._no_depth_ids(obs)
            )
            place = self.localizer.locate(
                obs,
                view,
                move.target_name,
                "place",
                point=move.target_point,
                step_index=self.step_index,
                vlm_sam_log=self.stats.get("vlm_plan_sam"),
            )
            if place is None:
                self.stats["failure"] = "place target not found"
                self.phase = "done"
                return
            self._record_loc_stats("place", place)
            self.place_top = place.top
            home = self.motion.ensure_home(obs)
            goal = np.concatenate(
                [[place.center[0], place.center[1], max(place.top + self.place_height, target[2])], home]
            )
            if not self._plan_move(obs, goal, view, label="place"):
                self.phase = "done"
                return
            self.phase = "transit_place"

        elif phase == "reopen":
            self._approach(obs, is_first_look=False)

        elif phase == "transit_place":
            release_z = self.place_top + self.hold_offset + 0.01
            if release_z < float(target[2]) - 0.005:
                self.motion.start_straight(target, np.r_[target[:2], release_z, target[3:]])
                self.phase = "lower"
            else:
                self.motion.start_gripper(GRIPPER_OPEN)
                self.phase = "open"

        elif phase == "lower":
            self.motion.start_gripper(GRIPPER_OPEN)
            self.phase = "open"

        elif phase == "open":
            if self.task_planner.source != "rule":
                self.stats["steps_done"] = self.stats.get("steps_done", 0) + 1
            if self.step_index + 1 >= len(self.steps):
                self.phase = "done"
                return
            self.step_index += 1
            self.retries_left = self.grasp_retries
            self.retry_attempt = 0
            self.motion.start_straight(target, np.r_[target[:2], target[2] + 0.06, target[3:]])
            self.phase = "retreat"

        elif phase == "retreat":
            if self.pause_between_steps:
                self.phase = "await_next_step"
                return
            self._approach(obs, is_first_look=False)

    def _plan_move(self, obs: Observation, goal: np.ndarray, view: CameraView, *, label: str) -> bool:
        planned = self.motion.plan_to(obs, goal, view, label=label)
        self.stats["plans"].append(planned.record)
        if not planned.success:
            self.stats["failure"] = f"{label} plan failed: {planned.record.get('status')}"
            return False
        self.motion.start_waypoints(planned.waypoints, planned.goal)
        return True

    def _record_loc_stats(self, which: str, loc: LocatedObject) -> None:
        if loc.sam_score is not None:
            self.stats[f"{which}_sam3_score"] = loc.sam_score
        if loc.error_xy is not None:
            self.stats[f"{which}_error_xy"] = loc.error_xy
        if loc.error_3d is not None:
            self.stats[f"{which}_error_3d"] = loc.error_3d
