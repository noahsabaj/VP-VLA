"""Pick-and-place motion-planning controller composed from MotionExecutor + ObjectLocalizer + TaskPlanner."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from vpvla.scenes.noise import DepthNoise, MissingDepth
from vpvla.sim.timing import METER

from .base import GRIPPER_CLOSED, GRIPPER_OPEN, MIN_GRIP_M, Observation, StepAction, gripper_holds
from .geometry import CameraView, corridor_points, grasp_orientation, path_length, rotation_angle
from .motion import WORKSPACE, MotionExecutor
from .perception import LocatedObject, ObjectLocalizer
from .task_planners import MoveStep, RuleTaskPlanner, TaskPlanner

# A later move's object counts as held only within this distance of the gripper, as in `obstacle_view`.
HELD_RADIUS_M = 0.08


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
        second_view: str = "none",
        pregrasp_height: float = 0.06,
        place_height: float = 0.05,
        min_grip: float = MIN_GRIP_M,
        grasp_retries: int = 1,
        retry_perturb_m: float = 0.015,
        retry_lower_z_m: float = 0.005,
        pause_between_steps: bool = False,
        pause_after_lift: bool = False,
    ) -> None:
        self.motion, self.localizer = motion, localizer
        self.task_planner: TaskPlanner = task_planner if task_planner is not None else RuleTaskPlanner()
        self.depth_noise = depth_noise if depth_noise is not None else DepthNoise("none")
        self.missing_depth = missing_depth if missing_depth is not None else MissingDepth("none")
        self.second_view = second_view
        self.pregrasp_height, self.place_height, self.min_grip = pregrasp_height, place_height, min_grip
        self.grasp_retries = grasp_retries
        self.retry_perturb_m, self.retry_lower_z_m = float(retry_perturb_m), float(retry_lower_z_m)
        self.pause_between_steps = bool(pause_between_steps)
        self.pause_after_lift = bool(pause_after_lift)
        self.episode_key = ""
        self._clear()

    def _clear(self) -> None:
        self.phase = "start"
        self.motion.reset_state()
        self.steps: list[MoveStep] = []
        self.step_index = self.retry_attempt = 0
        self._log_steps = False
        self.grasp: LocatedObject | None = None
        self.place: LocatedObject | None = None
        self.hold_offset = self.place_top = 0.0
        self.retries_left = self.grasp_retries
        self.first_look_done = self.target_depth_missing = self.transit_contact = False
        self.ee_trace: list[np.ndarray] = []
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

    def _fail(self, reason: str) -> None:
        self.stats["failure"] = reason
        self.phase = "done"

    def reset(self, episode_key: str, instruction: str) -> None:
        self.episode_key = episode_key
        self._clear()
        self.depth_noise.new_episode(episode_key)
        self.target_depth_missing = self.missing_depth.new_episode(episode_key)
        self.stats["target_depth_missing"] = self.target_depth_missing

    def _view(self, obs: Observation, *, ignore_held: bool = False) -> CameraView:
        ids = obs.sim_truth.target_actor_ids if (self.target_depth_missing and obs.sim_truth is not None) else ()
        measured = self.missing_depth.measured
        partial = self.target_depth_missing and (self.missing_depth.mode in MissingDepth.PARTIAL or measured is not None)
        if ids and not partial and obs.camera.actor_seg is None:
            raise ValueError("Target dropout requires target segmentation for fault injection")
        view = self.motion.obstacle_view(
            obs, self.depth_noise, no_depth_ids=() if partial else ids, ignore_held=ignore_held
        )
        if partial:
            if not ids or obs.camera.actor_seg is None:
                raise ValueError("Partial dropout requires target segmentation for fault injection")
            target = np.isin(obs.camera.actor_seg, ids)
            if measured is not None:
                audit = measured.apply(view.depth, target, signed=self.missing_depth.mode == "paired_signed")
                self.stats.setdefault("first_target_dropout", audit)
                return view
            removed, side = self.missing_depth.partial_mask(target)
            # No consumer has projected the freshly constructed view yet.
            view.depth[removed] = 0.0
            self.stats.setdefault(
                "first_target_dropout", {"visible": int(target.sum()), "removed": int(removed.sum()), "pattern": side}
            )
        return view

    def _destination_view(self, obs: Observation, view: CameraView) -> CameraView:
        if self.second_view == "none" or self.step_index != 0 or "side_view" in self.stats:
            return view
        if obs.acquire_side_view is None:
            raise RuntimeError("No second depth camera")
        start = time.perf_counter()
        camera = obs.acquire_side_view()
        extra = CameraView(camera)
        audit = {}
        if self.second_view == "second_shared" and self.target_depth_missing:
            if not obs.sim_truth or camera.actor_seg is None or not obs.sim_truth.target_actor_ids:
                raise ValueError("Missing auxiliary segmentation for shared dropout")
            target = np.isin(camera.actor_seg, obs.sim_truth.target_actor_ids)
            removed, pattern = self.missing_depth.partial_mask(target)
            extra.depth[removed] = 0.0
            audit.update(visible=int(target.sum()), removed=int(removed.sum()), pattern=pattern)
        fused = view.supplement(extra)
        audit.update(seconds=time.perf_counter() - start, filled=int(np.count_nonzero(fused.depth != view.depth)))
        self.stats["side_view"] = audit
        return fused

    @property
    def runtime_failure(self) -> str | None:
        """Return failure reason when the planner terminated early due to grasp/plan failure."""
        return str(fail) if (self.phase == "done" and (fail := self.stats.get("failure"))) else None

    def is_holding(self, obs: Observation) -> bool:
        """Proprioceptive hardware-real check: gripper commanded closed and fingers resting on an object."""
        return gripper_holds(float(obs.robot.finger_mean), self.motion.gripper, self.min_grip)

    def current_targets(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return localized 3D `(grasp_xyz, place_xyz)` in robot base frame, or None if unavailable."""
        grasp_xyz = self.grasp.center3 if self.grasp is not None else None
        place_xyz = (
            np.array([self.place.center[0], self.place.center[1], self.place.top], float)
            if self.place is not None
            else None
        )
        return grasp_xyz, place_xyz

    def inspect_step(self, obs: Observation, step_index: int) -> dict[str, Any]:
        """Inspect and pre-plan MoveStep `step_index` on live frame `obs`, returning step-local ASM stats."""
        self.motion.ensure_home(obs)
        self.motion.discard_motion()
        self.grasp = self.place = None
        self.step_index, self.retries_left, self.retry_attempt = int(step_index), self.grasp_retries, 0
        self.stats["failure"] = None
        step_features: dict[str, Any] = {}
        plans_before = len(self.stats["plans"])
        self._approach(obs, is_first_look=False, features_override=step_features, locate_place=True)
        return {
            "task_source": self.task_planner.source,
            "vlm_plan_feasible": bool(self.stats.get("vlm_plan_feasible", True)),
            "plans": self.stats["plans"][plans_before:],
            "features": step_features,
            "failure": self.stats.get("failure"),
        }

    def first_look(self, obs: Observation) -> dict[str, Any]:
        """Run frame-0 task planning, object localization, feature extraction, and pregrasp planning."""
        if self.first_look_done:
            return self.stats
        t0, c0 = time.perf_counter(), time.process_time()
        self.motion.start_episode(self.episode_key, obs)
        self._approach(obs, is_first_look=True)
        self.stats.update(
            first_look_seconds=time.perf_counter() - t0,
            first_look_cpu_seconds=time.process_time() - c0,
            first_look_model=METER.snapshot(),
        )
        return self.stats

    def _advance_completed_steps(self, obs: Observation, *, xy_tol_m: float = 0.065) -> int:
        """Hardware-real multi-step takeover check: skip subtasks whose object is already on its target."""
        if len(self.steps) <= 1 or self.step_index >= len(self.steps) - 1:
            return self.step_index
        view = self._view(obs)
        while self.step_index < len(self.steps) - 1:
            move = self.steps[self.step_index]
            obj = self._locate_grasp(obs, view, self.step_index, point_is_hint=True)
            tgt = self.localizer.locate(
                obs, view, move.target_name, "place", point=move.target_point, step_index=self.step_index
            )
            if obj is None or tgt is None:
                break
            dist_xy = float(np.linalg.norm(obj.center[:2] - tgt.center[:2]))
            if dist_xy <= xy_tol_m:
                self.step_index += 1
            else:
                break
        return self.step_index

    def _load_plan(self, obs: Observation) -> bool:
        """Plan the task on this frame and store its steps. Records the failure and returns False without a plan."""
        plan = self.task_planner.plan(self.episode_key, obs.instruction, obs.rgb)
        self.stats.update(plan.metadata)
        self.stats["vlm_plan_feasible"] = plan.feasible
        self._log_steps = plan.source != "rule"
        if self._log_steps:
            self.stats["steps_done"], self.stats["vlm_plan_sam"] = 0, []
        if not plan.feasible or not plan.steps:
            self._fail(plan.failure or f"{plan.source}: {plan.error or 'no feasible plan'}")
            return False
        self.steps, self.step_index = plan.steps, 0
        return True

    def _locate_grasp(
        self, obs: Observation, view: CameraView, step_index: int, *, point_is_hint: bool, **log: Any
    ) -> LocatedObject | None:
        move = self.steps[step_index]
        return self.localizer.locate(
            obs,
            view,
            move.object_name,
            "grasp",
            point=move.object_point,
            point_is_hint=point_is_hint,
            step_index=step_index,
            **log,
        )

    def _find_held(self, obs: Observation, *, point_is_hint: bool) -> LocatedObject | None:
        """Locate the held object. It belongs to the current move unless a later move's object is nearer and in reach.

        `step_index` moves to that object's move. An earlier move that is still incomplete is not revisited.
        If the current object is not found and no later one is within `HELD_RADIUS_M`, the result is None.
        """
        view = self._view(obs)
        found = {
            i: obj
            for i in range(self.step_index, len(self.steps))
            if (obj := self._locate_grasp(obs, view, i, point_is_hint=point_is_hint)) is not None
        }
        distance = {i: float(np.linalg.norm(obj.center3 - obs.robot.ee_pose[:3])) for i, obj in found.items()}
        nearest = min(distance, key=distance.__getitem__, default=self.step_index)
        if nearest != self.step_index and distance[nearest] <= HELD_RADIUS_M:
            self.step_index, self.place = nearest, None
        return found.get(self.step_index)

    def begin_takeover(self, obs: Observation, last_policy_gripper: float) -> dict[str, Any]:
        """DAgger / live-imitation takeover entry point after a policy drove N steps."""
        self.motion.ensure_home(obs)
        self.motion.seed_episode(self.episode_key)
        self.motion.discard_motion()
        self.stats["failure"] = None
        self.retries_left, self.retry_attempt = self.grasp_retries, 0
        grip = float(obs.robot.finger_mean)
        holding = gripper_holds(grip, last_policy_gripper, self.min_grip)
        info = {"takeover": "holding" if holding else "grasp", "takeover_grip": grip}
        self.stats.update(info)
        if not holding:
            self.motion.gripper = GRIPPER_OPEN
            if not self.steps:
                self._approach(obs, is_first_look=True)
                if len(self.steps) > 1 and self.phase != "done":
                    before = self.step_index
                    after = self._advance_completed_steps(obs)
                    if after != before:
                        self._approach(obs, is_first_look=False, locate_place=True)
            else:
                self._advance_completed_steps(obs)
                self._approach(obs, is_first_look=False, locate_place=True)
            return info

        self.first_look_done, self.motion.gripper = True, GRIPPER_CLOSED
        planned_earlier = bool(self.steps)
        if not planned_earlier and not self._load_plan(obs):
            self._fail("takeover: no feasible plan")
            return info
        held = self._find_held(obs, point_is_hint=planned_earlier)
        if held is None:
            self._fail("held object not found")
            return info
        self.grasp = held
        self.hold_offset = float(obs.robot.ee_pose[2] - held.bottom)
        target = obs.robot.target_pose
        self.motion.start_straight(target, np.r_[target[:2], target[2] + 0.08, target[3:]])
        self.phase = "lift"
        return info

    def step(self, obs: Observation) -> StepAction:
        if self.phase == "start":
            self.first_look(obs)
        if self.phase == "done":
            return self.motion.command(obs, None, terminate=True)
        if self.phase == "await_handback":
            return self.motion.command(obs, None)

        if self.phase.startswith("transit"):
            self.ee_trace.append(obs.robot.ee_pose[:3].copy())
            if self.step_index == 0 and obs.sim_truth is not None and obs.sim_truth.check_transit_contact is not None:
                if obs.sim_truth.check_transit_contact(self.phase == "transit_place"):
                    self.transit_contact = True

        if self.motion.hold_remaining > 0:
            action = self.motion.pop_gripper_hold(obs)
            if self.motion.hold_remaining == 0:
                self._advance_phase(obs)
            assert action is not None
            return action

        if self.motion.queue:
            action = self.motion.pop_waypoint_or_settle(obs, allow_settle=False)
            assert action is not None
            return action
        if self.phase.startswith("transit") and (
            settle_action := self.motion.pop_waypoint_or_settle(obs, allow_settle=True)
        ):
            return settle_action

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
            if not self._load_plan(obs):
                return

        move = self.steps[self.step_index]
        view = self._view(obs)
        feat_out = (
            features_override if features_override is not None else (self.stats["features"] if is_first_look else None)
        )
        sam_log = self.stats.get("vlm_plan_sam")

        # The points mark pixels of the planned frame, so later looks use them only to tell lookalikes apart.
        grasp = self._locate_grasp(
            obs, view, self.step_index, point_is_hint=not is_first_look, features_out=feat_out, vlm_sam_log=sam_log
        )
        if grasp is not None:
            self._record_loc_stats("grasp", grasp)

        if is_first_look or locate_place:
            place = self.localizer.locate(
                obs,
                view,
                move.target_name,
                "place",
                point=move.target_point,
                point_is_hint=not is_first_look,
                step_index=self.step_index,
                features_out=feat_out,
                vlm_sam_log=sam_log,
            )
            if place is not None:
                self.place = place
                self._record_loc_stats("place", place)
                if is_first_look and place.error_xy is not None:
                    self.stats["initial_place_error_xy"] = place.error_xy
            if is_first_look and sam_log and any(entry["rejected"] for entry in sam_log):
                self._fail("VLM plan: SAM score below the minimum")
                return

        if grasp is None:
            self._fail("grasp object not found")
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

        self.phase = "transit_pregrasp" if self._plan_move(obs, goal, view, label="pregrasp") else "done"

    def _retry_offset_xy(self, grasp: LocatedObject, attempt: int) -> np.ndarray:
        """Perturb retry grasp along the object's major axis so retries don't repeat identical misses."""
        sign = 1.0 if attempt % 2 == 1 else -1.0
        pts = grasp.points_xy
        if pts is None or len(pts) < 10:
            return np.array([sign * self.retry_perturb_m, 0.0], dtype=np.float64)
        centered = pts - pts.mean(axis=0)
        major = np.linalg.eigh(centered.T @ centered)[1][:, -1]
        proj = centered @ major
        half_span = 0.5 * float(np.percentile(proj, 90) - np.percentile(proj, 10))
        return (sign * min(self.retry_perturb_m, max(0.004, 0.45 * half_span))) * np.asarray(major, dtype=np.float64)

    def _advance_phase(self, obs: Observation) -> None:
        phase, target = self.phase, obs.robot.target_pose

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
                self._fail("grasp missed")
                return
            if self.pause_after_lift:
                self.phase = "await_handback"
                return

            move = self.steps[self.step_index]
            view = self._view(obs, ignore_held=True)
            place = self.localizer.locate(
                obs,
                self._destination_view(obs, view),
                move.target_name,
                "place",
                point=move.target_point,
                step_index=self.step_index,
                vlm_sam_log=self.stats.get("vlm_plan_sam"),
            )
            if place is None:
                self._fail("place target not found")
                return
            self.place = place
            self._record_loc_stats("place", place)
            self.place_top = place.top
            home = self.motion.ensure_home(obs)
            goal = np.concatenate(
                [[place.center[0], place.center[1], max(place.top + self.place_height, target[2])], home]
            )
            self.phase = "transit_place" if self._plan_move(obs, goal, view, label="place") else "done"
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
            if self._log_steps:
                self.stats["steps_done"] += 1
            if self.step_index + 1 >= len(self.steps):
                self.phase = "done"
                return
            self.step_index += 1
            self.retries_left, self.retry_attempt = self.grasp_retries, 0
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
        for suffix, val in (("sam3_score", loc.sam_score), ("error_xy", loc.error_xy), ("error_3d", loc.error_3d)):
            if val is not None:
                self.stats[f"{which}_{suffix}"] = val
