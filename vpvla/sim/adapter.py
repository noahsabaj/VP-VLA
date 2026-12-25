"""SimplerAdapter: the single boundary translating ManiSkill2/SimplerEnv into typed `Frame`s.

No controller anywhere in `vpvla.controllers` imports SimplerEnv or reaches into raw ManiSkill2
observation dicts — all simulator extraction, layout configuration, RGB noise injection, and
ground-truth metric computation happen here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vpvla.controllers.base import DepthImage, Episode, Executed, Frame, RobotState, SimTruth, StepAction
from vpvla.controllers.geometry import mat_to_pose, pose_to_mat
from vpvla.policy_io import FPS
from vpvla.scenes import DepthNoise, MissingDepth, RGBNoise, draw_bridge_layouts, get_task, random_layout
from vpvla.spec import EvalSpec

CAMERA_NAME = "3rd_view_camera"


def _quat_yaw(q: np.ndarray) -> float:
    """Extract yaw angle (rad) about +z from quaternion [w, x, y, z]."""
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class EpisodeCameras:
    """The simulated errors of one episode's color and depth cameras."""

    def __init__(self, spec: EvalSpec, bank: Path | None, key: str) -> None:
        planner = spec.planner  # nothing else reads depth
        self.rgb = RGBNoise(spec.rgb_noise, key)
        self.depth = DepthNoise(planner.depth_noise if planner else "none", key)
        self.missing = MissingDepth(planner.missing_depth if planner else "none", key, bank)
        self.record: dict[str, Any] = {"target_depth_missing": self.missing.missing}

    def look(self, image: DepthImage, on_target: np.ndarray) -> DepthImage:
        depth = self.depth.apply(image.depth.copy())
        if self.missing.missing and (lost := self.missing.remove(depth, on_target)):
            self.record.setdefault("first_target_dropout", lost)
        return DepthImage(depth, image.intrinsic, image.base_from_cam @ self.depth.pose_error)

    def look_aside(self, image: DepthImage, on_target: np.ndarray, *, shared_dropout: bool) -> DepthImage:
        """The second camera has no noise of its own, but the target can be as hard to measure from there."""
        if shared_dropout and self.missing.missing:
            self.record["side_view_dropout"] = self.missing.remove(image.depth, on_target)
        return image


def extract_frame(env: Any, raw_obs: dict[str, Any], step: int, last: Executed | None, cameras: EpisodeCameras) -> Frame:
    """Convert raw ManiSkill2 `(env, obs)` into a typed `Frame`."""
    from simpler_env.utils.env.observation_utils import get_image_from_maniskill2_obs_dict

    cam_img = raw_obs["image"][CAMERA_NAME]
    cam_param = raw_obs["camera_param"][CAMERA_NAME]
    base_from_world = np.linalg.inv(pose_to_mat(raw_obs["agent"]["base_pose"]))
    world_from_cam = np.linalg.inv(np.asarray(cam_param["extrinsic_cv"], dtype=np.float64))
    image = DepthImage(
        depth=cam_img["depth"][..., 0].astype(np.float64),
        intrinsic=np.asarray(cam_param["intrinsic_cv"], dtype=np.float64),
        base_from_cam=base_from_world @ world_from_cam,
    )
    unwrapped = env.unwrapped
    target = unwrapped.episode_target_obj

    def look_aside(shared_dropout: bool) -> DepthImage:
        aside, seg = side_view(unwrapped._scene, image, world_from_cam, base_from_world)
        return cameras.look_aside(aside, seg == target.id, shared_dropout=shared_dropout)

    qpos = np.array(raw_obs["agent"]["qpos"], dtype=np.float64)
    ee_pose = mat_to_pose(base_from_world @ pose_to_mat(raw_obs["extra"]["tcp_pose"]))
    finger_mean = float(np.mean(qpos[6:8]))
    agent = unwrapped.agent
    if agent.control_mode in agent.controllers:
        parts = agent.controllers[agent.control_mode].controllers
        if hasattr(parts["arm"], "ee_pose_at_base"):
            p = parts["arm"].ee_pose_at_base
            ee_pose = np.concatenate([np.asarray(p.p, dtype=np.float64), np.asarray(p.q, dtype=np.float64)])
        finger_mean = float(parts["gripper"].qpos.mean())
    return Frame(
        step=step,
        rgb=cameras.rgb.apply(get_image_from_maniskill2_obs_dict(env, raw_obs, camera_name=None)),
        robot=RobotState(
            qpos=qpos,
            target_pose=np.array(raw_obs["agent"]["controller"]["arm"]["target_pose"], dtype=np.float64),
            ee_pose=ee_pose,
            finger_mean=finger_mean,
            control_mode=str(agent.control_mode),
        ),
        last=last,
        look=lambda: cameras.look(image, cam_img["Segmentation"][..., 1] == target.id),
        look_aside=look_aside,
        truth=_sim_truth(unwrapped, base_from_world),
    )


def side_pose(world_from_cv: np.ndarray):
    """The pose of a camera 7 cm beside this one, with parallel optical axes.

    SAPIEN uses forward/left/up and the RGB-D camera uses right/down/forward.
    """
    cv = np.array(world_from_cv, dtype=float, copy=True)
    cv[:3, 3] += cv[:3, 0] * 0.07
    cv_from_sapien = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 1]], dtype=float)
    return cv, mat_to_pose(cv @ cv_from_sapien)


def side_view(scene, reference: DepthImage, world_from_cam, base_from_world) -> tuple[DepthImage, np.ndarray]:
    """Render one calibrated depth picture and its actor ids without advancing physics or moving the arm."""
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
        return DepthImage(depth, intrinsic, base_from_world @ extrinsic), seg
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


def _sim_truth(unwrapped: Any, base_from_world: np.ndarray) -> SimTruth:
    links = {int(link.id) for link in unwrapped.agent.robot.get_links()}

    def touches(carrying: bool) -> bool:
        held = {unwrapped.episode_source_obj.id} if carrying else set()
        for contact in unwrapped._scene.get_contacts():
            ids = {contact.actor0.id, contact.actor1.id}
            if ids & held:
                continue
            if len(ids & links) == 1 and any(np.linalg.norm(p.impulse) > 1e-6 for p in contact.points):
                return True
        return False

    return SimTruth(
        grasp_object=_sim_actor_box(unwrapped, base_from_world, "grasp"),
        place_target=_sim_actor_box(unwrapped, base_from_world, "place"),
        touches=touches,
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
        simulator: Path,
        max_episode_steps: int | None,
    ) -> None:
        from simpler_env.utils.env.env_builder import build_maniskill2_env, get_robot_control_mode

        import vpvla.scenes.envs  # noqa: F401 — registers all custom scenes

        self.spec = get_task(task_name)
        self.max_episode_steps = max_episode_steps or self.spec.default_steps
        overlay_path = simulator / "ManiSkill2_real2sim" / "data" / "real_inpainting" / self.spec.overlay
        self.control_mode = get_robot_control_mode(self.spec.robot, "rt1")
        self.env = build_maniskill2_env(
            task_name,
            obs_mode="rgbd",
            robot=self.spec.robot,
            sim_freq=500,
            control_mode=self.control_mode,
            control_freq=FPS,
            max_episode_steps=self.max_episode_steps,
            scene_name=self.spec.sim_scene,
            camera_cfgs={"add_segmentation": True},
            rgb_overlay_path=str(overlay_path),
        )
        u = self.env.unwrapped
        self._orig_xy_configs = [np.array(c, copy=True) for c in getattr(u, "_xy_configs", [])]
        self._orig_quat_configs = [np.array(c, copy=True) for c in getattr(u, "_quat_configs", [])]

    def apply_layout(self, layout_seed: int | None, episode_id: int) -> None:
        """The fixed layout of SimplerEnv, or with a seed a random one of its own for each episode."""
        u = self.env.unwrapped
        if layout_seed is None:
            if self._orig_xy_configs:
                u._xy_configs = [np.array(c, copy=True) for c in self._orig_xy_configs]
                u._quat_configs = [np.array(c, copy=True) for c in self._orig_quat_configs]
            return
        if self.spec.custom:
            xy, quats = random_layout(self.spec.name, layout_seed, episode_id)
            u._xy_configs, u._quat_configs = [xy], [quats]
        else:
            orig_xy = self._orig_xy_configs or getattr(u, "_xy_configs", [])
            orig_quat = self._orig_quat_configs or getattr(u, "_quat_configs", [])
            if len(orig_xy[0]) != 2:
                raise ValueError(f"{self.spec.name}: random layouts require 2-object bridge tasks")
            rng = np.random.default_rng([layout_seed, episode_id])
            u._xy_configs, u._quat_configs = draw_bridge_layouts(orig_xy, orig_quat, rng, 1, 1)

    def reset(
        self, episode_id: int, key: str, layout_seed: int | None, instruction: str | None, cameras: EpisodeCameras
    ) -> Episode:
        """Set the scene up. Without an `instruction` the task's own one is used, for the whole episode."""
        self.apply_layout(layout_seed, episode_id)
        rx, ry = self.spec.robot_init_xy
        options = {
            "robot_init_options": {
                "init_xy": np.array([rx, ry]),
                "init_rot_quat": np.array([0.0, 0.0, 0.0, 1.0]),
            },
            "obj_init_options": {"episode_id": episode_id},
        }
        self.raw_obs, _ = self.env.reset(options=options)
        self.steps, self.cameras = 0, cameras
        if instruction is None:
            instruction = self.env.get_language_instruction()
        return Episode(key, instruction, extract_frame(self.env, self.raw_obs, 0, None, self.cameras))

    def step(self, action: StepAction) -> tuple[Frame, bool, bool, dict[str, Any]]:
        self.raw_obs, _reward, done, truncated, info = self.env.step(action.to_env_vector())
        self.steps += 1
        frame = extract_frame(self.env, self.raw_obs, self.steps, Executed(action), self.cameras)
        return frame, bool(done), bool(truncated), info

    def layout_truth(self, episode_id: int) -> dict[str, Any] | None:
        return episode_layout_truth(self.env, episode_id)

    def close(self) -> None:
        if hasattr(self.env, "close"):
            self.env.close()
