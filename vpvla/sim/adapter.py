"""SimplerAdapter: the single boundary translating ManiSkill2/SimplerEnv into typed `Observation`s.

No controller anywhere in `vpvla.controllers` imports SimplerEnv or reaches into raw ManiSkill2
observation dicts — all simulator extraction, layout configuration, RGB noise injection, and
ground-truth metric computation happen here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.controllers.base import CameraObservation, Observation, RobotState, SimTruth, StepAction
from vpvla.controllers.geometry import mat_to_pose, pose_to_mat
from vpvla.scenes import RGBNoise, draw_bridge_layouts, get_task, random_layout

CAMERA_NAME = "3rd_view_camera"


def _quat_yaw(q: np.ndarray) -> float:
    """Extract yaw angle (rad) about +z from quaternion [w, x, y, z]."""
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def extract_observation(
    env: Any,
    raw_obs: dict[str, Any],
    instruction: str,
    *,
    camera_name: str = CAMERA_NAME,
    rgb_noise: RGBNoise | None = None,
    step_info: dict[str, Any] | None = None,
    include_sim_truth: bool = True,
) -> Observation:
    """Convert raw ManiSkill2 `(env, obs)` into a typed `Observation` (pure function, easily unit-tested)."""
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    image = get_image_from_maniskill2_obs_dict(
        env, raw_obs, camera_name=None if camera_name == CAMERA_NAME else camera_name
    )
    if rgb_noise is not None and rgb_noise.active:
        image = rgb_noise.apply_to_obs(raw_obs, image)

    cam_img = raw_obs["image"][camera_name]
    cam_param = raw_obs["camera_param"][camera_name]
    base_from_world = np.linalg.inv(pose_to_mat(raw_obs["agent"]["base_pose"]))
    world_from_cam = np.linalg.inv(np.asarray(cam_param["extrinsic_cv"], dtype=np.float64))
    base_from_cam = base_from_world @ world_from_cam

    camera = CameraObservation(
        rgb=image,
        depth=cam_img["depth"][..., 0].astype(np.float64),
        intrinsic=np.asarray(cam_param["intrinsic_cv"], dtype=np.float64),
        base_from_cam=base_from_cam,
        actor_seg=cam_img["Segmentation"][..., 1] if "Segmentation" in cam_img else None,
    )

    qpos = np.asarray(raw_obs["agent"]["qpos"], dtype=np.float64)
    target_pose = np.asarray(raw_obs["agent"]["controller"]["arm"]["target_pose"], dtype=np.float64)
    ee_pose = mat_to_pose(base_from_world @ pose_to_mat(raw_obs["extra"]["tcp_pose"]))

    unwrapped = env.unwrapped
    agent = unwrapped.agent
    control_mode = str(getattr(agent, "control_mode", ""))
    if control_mode and hasattr(agent, "controllers") and control_mode in agent.controllers:
        ctrls = agent.controllers[control_mode].controllers
        if "arm" in ctrls and hasattr(ctrls["arm"], "ee_pose_at_base"):
            p = ctrls["arm"].ee_pose_at_base
            ee_pose = np.concatenate([np.asarray(p.p, dtype=np.float64), np.asarray(p.q, dtype=np.float64)])
        finger_mean = float(ctrls["gripper"].qpos.mean()) if "gripper" in ctrls else float(np.mean(qpos[6:8]))
    else:
        finger_mean = float(np.mean(qpos[6:8]))

    robot_link_ids = tuple(int(link.id) for link in agent.robot.get_links())
    robot = RobotState(
        qpos=qpos,
        target_pose=target_pose,
        ee_pose=ee_pose,
        finger_mean=finger_mean,
        control_mode=control_mode,
        robot_link_ids=robot_link_ids,
    )

    sim_truth = _build_sim_truth(unwrapped, base_from_world, robot_link_ids) if include_sim_truth else None
    return Observation(
        rgb=image,
        camera=camera,
        robot=robot,
        instruction=instruction,
        step_info=step_info,
        sim_truth=sim_truth,
        acquire_side_view=lambda: side_view(unwrapped._scene, camera, world_from_cam, base_from_world),
    )


def side_pose(world_from_cv: np.ndarray, offset_m: float = 0.07):
    """Parallel optical axes. SAPIEN uses forward/left/up and the RGB-D camera uses right/down/forward."""
    cv = np.array(world_from_cv, dtype=float, copy=True)
    cv[:3, 3] += cv[:3, 0] * offset_m
    cv_from_sapien = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)
    return cv, mat_to_pose(cv @ cv_from_sapien)


def side_view(scene, reference: CameraObservation, world_from_cam, base_from_world) -> CameraObservation:
    """Render one calibrated depth observation without advancing physics or moving the arm."""
    import sapien.core as sapien

    h, w = reference.depth.shape
    expected, pose = side_pose(world_from_cam)
    k = reference.intrinsic
    camera = scene.add_camera("vpvla_second_depth", w, h, 1.5, 0.01, 10)
    try:
        camera.set_focal_lengths(float(k[0, 0]), float(k[1, 1]))
        camera.set_principal_point(float(k[0, 2]), float(k[1, 2]))
        camera.set_local_pose(sapien.Pose(pose[:3], pose[3:]))
        scene.update_render()
        camera.take_picture()
        extrinsic = np.linalg.inv(camera.get_extrinsic_matrix().astype(float))
        intrinsic = camera.get_intrinsic_matrix().astype(float)
        if not np.allclose(extrinsic, expected, rtol=0, atol=2e-5) or not np.allclose(intrinsic, k, rtol=0, atol=1e-3):
            raise ValueError("Unexpected second camera calibration")
        points = camera.get_float_texture("Position")
        depth = np.where(points[:, :, 3] < 1, -points[:, :, 2], 0.0).astype(float)
        seg = camera.get_uint32_texture("Segmentation")[:, :, 1].copy()
        return CameraObservation(np.empty((0, 0, 3), dtype=np.uint8), depth, intrinsic, base_from_world @ extrinsic, seg)
    finally:
        scene.remove_camera(camera)


def _sim_actor_box(unwrapped: Any, base_from_world: np.ndarray, which: str) -> dict[str, Any] | None:
    actor = getattr(unwrapped, "episode_source_obj" if which == "grasp" else "episode_target_obj", None)
    if actor is None:
        return None
    world = pose_to_mat(np.concatenate([actor.pose.p, actor.pose.q]))
    center = (base_from_world @ world)[:3, 3]
    bbox_attr = "episode_source_obj_bbox_world" if which == "grasp" else "episode_target_obj_bbox_world"
    half = 0.5 * float(np.asarray(getattr(unwrapped, bbox_attr))[2])
    return {"center": center[:2], "center3": center, "top": center[2] + half, "bottom": center[2] - half}


def _build_sim_truth(unwrapped: Any, base_from_world: np.ndarray, robot_link_ids: tuple[int, ...]) -> SimTruth:
    robot_set = set(robot_link_ids)

    def check_contact(holding_source: bool) -> bool:
        held = (
            {unwrapped.episode_source_obj.id} if holding_source and hasattr(unwrapped, "episode_source_obj") else set()
        )
        for contact in unwrapped._scene.get_contacts():
            ids = {contact.actor0.id, contact.actor1.id}
            if ids & held:
                continue
            if len(ids & robot_set) == 1 and any(np.linalg.norm(p.impulse) > 1e-6 for p in contact.points):
                return True
        return False

    target_actor = getattr(unwrapped, "episode_target_obj", None)
    target_ids = (int(target_actor.id),) if target_actor is not None else ()
    return SimTruth(
        grasp_object=_sim_actor_box(unwrapped, base_from_world, "grasp"),
        place_target=_sim_actor_box(unwrapped, base_from_world, "place"),
        check_transit_contact=check_contact,
        target_actor_ids=target_ids,
    )


def episode_layout_truth(env: Any, episode_id: int) -> dict[str, Any] | None:
    u = env.unwrapped
    if not hasattr(u, "_xy_configs"):
        return None
    k, q = len(u._xy_configs), len(u._quat_configs)
    xy = np.asarray(u._xy_configs[(episode_id % (k * q)) // q])
    quat = np.asarray(u._quat_configs[episode_id % q])
    out: dict[str, Any] = {
        "source_xy": xy[0].tolist(),
        "target_xy": xy[1].tolist(),
        "source_yaw": _quat_yaw(quat[0]),
    }
    if len(xy) > 2:
        out["objects_xy"] = xy.tolist()
    return out


class SimplerAdapter:
    """Lifecycle wrapper around one ManiSkill2_real2sim episode environment."""

    def __init__(
        self,
        task_name: str,
        simplerenv_path: str | Path,
        *,
        max_episode_steps: int | None = None,
        control_freq: int = 5,
        sim_freq: int = 500,
    ) -> None:
        from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode

        import vpvla.scenes.envs  # noqa: F401 — registers all custom scenes

        self.spec = get_task(task_name)
        self.max_episode_steps = max_episode_steps or self.spec.default_steps
        overlay_path = Path(simplerenv_path) / "ManiSkill2_real2sim" / "data" / "real_inpainting" / self.spec.overlay
        self.control_mode = get_robot_control_mode(self.spec.robot, "rt1")
        self.env = build_maniskill2_env(
            task_name,
            obs_mode="rgbd",
            robot=self.spec.robot,
            sim_freq=sim_freq,
            control_mode=self.control_mode,
            control_freq=control_freq,
            max_episode_steps=self.max_episode_steps,
            scene_name=self.spec.sim_scene,
            camera_cfgs={"add_segmentation": True},
            rgb_overlay_path=str(overlay_path),
        )
        u = self.env.unwrapped
        self._orig_xy_configs = [np.array(c, copy=True) for c in getattr(u, "_xy_configs", [])]
        self._orig_quat_configs = [np.array(c, copy=True) for c in getattr(u, "_quat_configs", [])]
        self.raw_obs: dict[str, Any] = {}

    def apply_layout(self, layout_seed: int | None, layout_per_episode: bool, episode_id: int) -> None:
        u = self.env.unwrapped
        if layout_seed is None:
            if self._orig_xy_configs:
                u._xy_configs = [np.array(c, copy=True) for c in self._orig_xy_configs]
                u._quat_configs = [np.array(c, copy=True) for c in self._orig_quat_configs]
            return
        if self.spec.custom:
            if not layout_per_episode:
                raise ValueError(f"{self.spec.name}: custom scenes require per-episode random layouts (iidN)")
            xy, quats = random_layout(self.spec.name, layout_seed, episode_id)
            u._xy_configs, u._quat_configs = [xy], [quats]
        else:
            orig_xy = self._orig_xy_configs or getattr(u, "_xy_configs", [])
            orig_quat = self._orig_quat_configs or getattr(u, "_quat_configs", [])
            if len(orig_xy[0]) != 2:
                raise ValueError(f"{self.spec.name}: random layouts require 2-object bridge tasks")
            if layout_per_episode:
                rng = np.random.default_rng([layout_seed, episode_id])
                u._xy_configs, u._quat_configs = draw_bridge_layouts(orig_xy, orig_quat, rng, 1, 1)
            else:
                rng = np.random.default_rng(layout_seed)
                u._xy_configs, u._quat_configs = draw_bridge_layouts(orig_xy, orig_quat, rng, 12, 4)

    def reset(
        self,
        episode_id: int,
        *,
        layout_seed: int | None = None,
        layout_per_episode: bool = False,
        instruction_override: str | None = None,
        rgb_noise: RGBNoise | None = None,
        episode_key: str = "",
    ) -> Observation:
        self.apply_layout(layout_seed, layout_per_episode, episode_id)
        rx, ry = self.spec.robot_init_xy
        options = {
            "robot_init_options": {
                "init_xy": np.array([rx, ry]),
                "init_rot_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            },
            "obj_init_options": {"episode_id": episode_id},
        }
        self.raw_obs, _ = self.env.reset(options=options)
        if rgb_noise is not None:
            rgb_noise.new_episode(episode_key)
        instruction = self.env.get_language_instruction() if instruction_override is None else instruction_override
        return extract_observation(self.env, self.raw_obs, instruction, rgb_noise=rgb_noise, step_info=None)

    def step(
        self,
        action: StepAction,
        *,
        instruction_override: str | None = None,
        current_instruction: str = "",
        rgb_noise: RGBNoise | None = None,
    ) -> tuple[Observation, bool, bool, dict[str, Any]]:
        self.raw_obs, _reward, done, truncated, info = self.env.step(action.to_env_vector())
        next_inst = self.env.get_language_instruction() if instruction_override is None else current_instruction
        obs = extract_observation(self.env, self.raw_obs, next_inst, rgb_noise=rgb_noise, step_info=info)
        return obs, bool(done), bool(truncated), info

    def layout_truth(self, episode_id: int) -> dict[str, Any] | None:
        return episode_layout_truth(self.env, episode_id)

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()


def ensure_headless_env() -> None:
    os.environ["DISPLAY"] = ""
    os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
