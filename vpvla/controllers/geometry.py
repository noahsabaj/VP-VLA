"""Pose math, trajectory resampling, depth camera geometry, and point-cloud utilities.

Poses use the SAPIEN convention [x, y, z, qw, qx, qy, qz] in the robot base frame.
Pure NumPy for pose/camera math (no SciPy dependency at import time; SciPy/OpenCV lazy-loaded
only where needed for SLERP, rotation vectors, or morphological erosion).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from vpvla.scenes.noise import DepthNoise

from .base import CameraObservation


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qw, qx, qy, qz] to 3x3 rotation matrix (pure NumPy)."""
    w, x, y, z = (float(v) for v in np.asarray(q, dtype=np.float64))
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def mat_to_quat(r: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [qw, qx, qy, qz] (pure NumPy)."""
    r = np.asarray(r, dtype=np.float64)
    trace = float(r[0, 0] + r[1, 1] + r[2, 2])
    if trace > 0.0:
        s = 2.0 * math.sqrt(trace + 1.0)
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * math.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = 2.0 * math.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


def mat_to_rotvec(r: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to 3D axis-angle rotation vector (pure NumPy)."""
    r = np.asarray(r, dtype=np.float64)
    cos_theta = float(np.clip((np.trace(r) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-8:
        return 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64)
    if abs(math.pi - theta) < 1e-5:
        q = mat_to_quat(r)
        axis = q[1:]
        norm = float(np.linalg.norm(axis))
        return (axis / norm * theta) if norm > 1e-12 else np.zeros(3, dtype=np.float64)
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64)


def pose_to_mat(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3] = pose[:3]
    mat[:3, :3] = quat_to_mat(pose[3:])
    return mat


def mat_to_pose(mat: np.ndarray) -> np.ndarray:
    return np.concatenate([mat[:3, 3], mat_to_quat(mat[:3, :3])])


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def rotate_z_quat(home_quat: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate `home_quat` [w, x, y, z] about world +z by `angle_rad`."""
    z_q = np.array([math.cos(angle_rad / 2.0), 0.0, 0.0, math.sin(angle_rad / 2.0)], dtype=np.float64)
    return quat_mul(z_q, np.asarray(home_quat, dtype=np.float64))


def ee_delta_action(
    target_pose: np.ndarray, desired_pose: np.ndarray, ee_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Invert ManiSkill2 `ee_align2` target-delta rule -> (world_vector, rot_axangle)."""
    r_target = pose_to_mat(target_pose)[:3, :3]
    r_desired = pose_to_mat(desired_pose)[:3, :3]
    r_delta = r_desired @ r_target.T
    world_vector = desired_pose[:3] - ee_pos - r_delta @ (target_pose[:3] - ee_pos)
    return world_vector, mat_to_rotvec(r_delta)


def rotation_angle(pose_a: np.ndarray, pose_b: np.ndarray) -> float:
    r_a = pose_to_mat(pose_a)[:3, :3]
    r_b = pose_to_mat(pose_b)[:3, :3]
    cos_val = float(np.clip((np.trace(r_a.T @ r_b) - 1.0) * 0.5, -1.0, 1.0))
    return math.acos(cos_val)


def slerp_quat(qa: np.ndarray, qb: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between [w, x, y, z] quaternions."""
    qa = np.asarray(qa, dtype=np.float64)
    qb = np.asarray(qb, dtype=np.float64)
    qa = qa / np.linalg.norm(qa)
    qb = qb / np.linalg.norm(qb)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    if dot > 0.9995:
        out = qa + t * (qb - qa)
        return out / np.linalg.norm(out)
    theta0 = math.acos(min(dot, 1.0))
    sin0 = math.sin(theta0)
    theta = theta0 * t
    return (math.sin(theta0 - theta) / sin0) * qa + (math.sin(theta) / sin0) * qb


def interpolate_poses(a: np.ndarray, b: np.ndarray, max_pos: float, max_rot: float) -> list[np.ndarray]:
    """Waypoints from a (exclusive) to b (inclusive) respecting position & rotation step limits."""
    n = max(1, math.ceil(max(float(np.linalg.norm(b[:3] - a[:3])) / max_pos, rotation_angle(a, b) / max_rot)))
    out = []
    for t in np.linspace(0.0, 1.0, n + 1)[1:]:
        out.append(np.concatenate([a[:3] + float(t) * (b[:3] - a[:3]), slerp_quat(a[3:], b[3:], float(t))]))
    return out


def resample_poses(poses: list[np.ndarray], max_pos: float, max_rot: float) -> list[np.ndarray]:
    """Fewest waypoints along `poses` such that each step stays within (max_pos, max_rot)."""
    dense = [poses[0]]
    for pose in poses[1:]:
        dense += interpolate_poses(dense[-1], pose, max_pos, max_rot)
    kept = [dense[0]]
    for i in range(1, len(dense)):
        too_far = (
            float(np.linalg.norm(dense[i][:3] - kept[-1][:3])) > max_pos or rotation_angle(kept[-1], dense[i]) > max_rot
        )
        if too_far and dense[i - 1] is not kept[-1]:
            kept.append(dense[i - 1])
    if kept[-1] is not dense[-1]:
        kept.append(dense[-1])
    return kept[1:]


def grasp_orientation(home_quat: np.ndarray, points_xy: np.ndarray | None) -> np.ndarray:
    """Turn the hand about +z so the fingers close across the object's short side."""
    if points_xy is None or len(points_xy) < 10:
        return home_quat
    closing = quat_to_mat(home_quat)[:2, 1]
    centered = points_xy - points_xy.mean(axis=0)
    evals, evecs = np.linalg.eigh(centered.T @ centered)
    if evals[1] > 1.7 * evals[0]:
        major = evecs[:, -1]
        side = float(np.arctan2(major[1], major[0]))
    else:
        import cv2

        (_, _), (w, h), angle = cv2.minAreaRect((points_xy * 1000.0).astype(np.float32))
        side = float(np.deg2rad(angle if w >= h else angle + 90.0))
    want = side + math.pi / 2.0
    turn = (want - math.atan2(float(closing[1]), float(closing[0])) + math.pi / 2.0) % math.pi - math.pi / 2.0
    return rotate_z_quat(home_quat, turn)


class CameraView:
    """Depth camera frame projected into 3D robot-base coordinates, with sphere-based robot masking."""

    def __init__(
        self,
        cam: CameraObservation,
        noise: DepthNoise | None = None,
        robot_spheres: np.ndarray | None = None,
        ignore_sphere: tuple[np.ndarray, float] | None = None,
        no_depth_ids: Sequence[int] = (),
    ) -> None:
        self.rgb = cam.rgb
        self.depth = np.asarray(cam.depth, dtype=np.float64).copy()
        self.intrinsic = np.asarray(cam.intrinsic, dtype=np.float64)
        self.base_from_cam = np.asarray(cam.base_from_cam, dtype=np.float64)
        if noise is not None and noise.active:
            self.depth = noise.apply(self.depth)
            self.base_from_cam = self.base_from_cam @ noise.pose_error
        if len(no_depth_ids) and cam.actor_seg is not None:
            self.depth[np.isin(cam.actor_seg, np.asarray(list(no_depth_ids)))] = 0.0
        self.robot_spheres = robot_spheres
        self.ignore_sphere = ignore_sphere
        self._pixel_points_cache: np.ndarray | None = None
        self._obstacle_cloud_cache: dict[tuple[float, object], np.ndarray] = {}

    def fill_missing_depth(self, completed_depth: np.ndarray) -> None:
        """Replace missing depth entries with scale-aligned completion and invalidate 3D caches."""
        self.depth = np.asarray(completed_depth, dtype=np.float64).copy()
        self._pixel_points_cache = None
        self._obstacle_cloud_cache.clear()

    def pixel_points(self) -> np.ndarray:
        """(H, W, 3) float32 base-frame 3D point for every pixel (cached per view)."""
        if self._pixel_points_cache is None:
            h, w = self.depth.shape
            z = self.depth.astype(np.float32, copy=False)
            u = np.arange(w, dtype=np.float32)[None, :]
            v = np.arange(h, dtype=np.float32)[:, None]
            inv_fx = np.float32(1.0 / self.intrinsic[0, 0])
            inv_fy = np.float32(1.0 / self.intrinsic[1, 1])
            cx = np.float32(self.intrinsic[0, 2])
            cy = np.float32(self.intrinsic[1, 2])
            x_c = (u - cx) * z * inv_fx
            y_c = (v - cy) * z * inv_fy
            r = self.base_from_cam[:3, :3].astype(np.float32)
            t = self.base_from_cam[:3, 3].astype(np.float32)
            out = np.empty((h, w, 3), dtype=np.float32)
            out[..., 0] = r[0, 0] * x_c + r[0, 1] * y_c + r[0, 2] * z + t[0]
            out[..., 1] = r[1, 0] * x_c + r[1, 1] * y_c + r[1, 2] * z + t[1]
            out[..., 2] = r[2, 0] * x_c + r[2, 1] * y_c + r[2, 2] * z + t[2]
            self._pixel_points_cache = out
        return self._pixel_points_cache

    def points(self, mask: np.ndarray | None = None, max_depth: float = 2.0) -> np.ndarray:
        valid = (self.depth > 1e-3) & (self.depth < max_depth)
        if mask is not None:
            valid &= mask.astype(bool)
        return self.pixel_points()[valid]

    @staticmethod
    def _filter_outside_spheres(pts: np.ndarray, spheres: np.ndarray) -> np.ndarray:
        if len(pts) == 0 or len(spheres) == 0:
            return pts
        sph = np.asarray(spheres, dtype=np.float32)
        centers = sph[:, :3]
        r_max = float(sph[:, 3].max())
        lo = centers.min(axis=0) - r_max
        hi = centers.max(axis=0) + r_max
        near = (
            (pts[:, 0] >= lo[0])
            & (pts[:, 0] <= hi[0])
            & (pts[:, 1] >= lo[1])
            & (pts[:, 1] <= hi[1])
            & (pts[:, 2] >= lo[2])
            & (pts[:, 2] <= hi[2])
        )
        if not near.any():
            return pts
        cand = pts[near]
        d2 = ((cand[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        inside_near = (d2 < (sph[None, :, 3] ** 2)).any(axis=1)
        if not inside_near.any():
            return pts
        keep = np.ones(len(pts), dtype=bool)
        keep[near] = ~inside_near
        return pts[keep]

    def inside_spheres(self, spheres: np.ndarray) -> np.ndarray:
        pts = self.pixel_points()
        inside = np.zeros(pts.shape[:2], dtype=bool)
        if len(spheres) == 0:
            return inside
        sph = np.asarray(spheres, dtype=np.float32)
        centers = sph[:, :3]
        r_max = float(sph[:, 3].max())
        lo = centers.min(axis=0) - r_max
        hi = centers.max(axis=0) + r_max
        near = (
            (self.depth > 1e-3)
            & (pts[..., 0] >= lo[0])
            & (pts[..., 0] <= hi[0])
            & (pts[..., 1] >= lo[1])
            & (pts[..., 1] <= hi[1])
            & (pts[..., 2] >= lo[2])
            & (pts[..., 2] <= hi[2])
        )
        if not near.any():
            return inside
        cand = pts[near]
        d2 = ((cand[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        inside[near] = (d2 < (sph[None, :, 3] ** 2)).any(axis=1)
        return inside

    def obstacle_mask(self) -> np.ndarray:
        """Pixels belonging to obstacles (excludes robot spheres and optional held-object ignore sphere)."""
        if self.robot_spheres is not None:
            mask = ~self.inside_spheres(self.robot_spheres)
        else:
            mask = np.ones(self.depth.shape, dtype=bool)
        if self.ignore_sphere is not None:
            center, radius = self.ignore_sphere
            diff = self.pixel_points() - np.asarray(center, dtype=np.float32)
            mask &= (diff * diff).sum(axis=-1) > np.float32(radius * radius)
        return mask

    def obstacle_cloud(self, voxel: float = 0.01, workspace=None) -> np.ndarray:
        ws_key = (tuple(workspace[0]), tuple(workspace[1])) if workspace is not None else None
        cache_key = (float(voxel), ws_key)
        cached = self._obstacle_cloud_cache.get(cache_key)
        if cached is not None:
            return cached
        pts = self.points(max_depth=2.0)
        if workspace is not None and len(pts) > 0:
            lo = np.asarray(workspace[0], dtype=np.float32)
            hi = np.asarray(workspace[1], dtype=np.float32)
            in_ws = (
                (pts[:, 0] >= lo[0])
                & (pts[:, 0] <= hi[0])
                & (pts[:, 1] >= lo[1])
                & (pts[:, 1] <= hi[1])
                & (pts[:, 2] >= lo[2])
                & (pts[:, 2] <= hi[2])
            )
            pts = pts[in_ws]
        if self.robot_spheres is not None and len(pts) > 0:
            pts = self._filter_outside_spheres(pts, self.robot_spheres)
        if self.ignore_sphere is not None and len(pts) > 0:
            center, radius = self.ignore_sphere
            diff = pts - np.asarray(center, dtype=np.float32)
            pts = pts[(diff * diff).sum(axis=1) > np.float32(radius * radius)]
        cloud = voxel_downsample(pts, voxel)
        self._obstacle_cloud_cache[cache_key] = cloud
        return cloud

    def object_points(self, mask: np.ndarray, erode_px: int = 2) -> np.ndarray:
        mask_u8 = mask.astype(np.uint8)
        if erode_px > 0 and mask_u8.sum() > 50:
            import cv2

            mask_u8 = cv2.erode(mask_u8, np.ones((2 * erode_px + 1,) * 2, np.uint8))
        pts = self.points(mask_u8)
        if len(pts) < 5:
            return pts
        dist = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
        return pts[dist < max(0.05, 3.0 * float(np.median(dist)))]


def depth_roughness(depth: np.ndarray, mask: np.ndarray) -> float:
    valid = depth > 1e-3
    core = np.zeros_like(valid)
    core[1:-1, 1:-1] = (
        (mask.astype(bool) & valid)[1:-1, 1:-1] & valid[:-2, 1:-1] & valid[2:, 1:-1] & valid[1:-1, :-2] & valid[1:-1, 2:]
    )
    if core.sum() < 5:
        return 0.0
    lap = np.zeros_like(depth)
    lap[1:-1, 1:-1] = 4 * depth[1:-1, 1:-1] - depth[:-2, 1:-1] - depth[2:, 1:-1] - depth[1:-1, :-2] - depth[1:-1, 2:]
    return float(np.median(np.abs(lap[core])))


def short_width(points_xy: np.ndarray) -> float:
    xy = points_xy - points_xy.mean(axis=0)
    minor = np.linalg.eigh(xy.T @ xy)[1][:, 0]
    proj = xy @ minor
    return float(np.percentile(proj, 95) - np.percentile(proj, 5))


def corridor_points(
    cloud: np.ndarray, start: np.ndarray, end: np.ndarray, radius: float = 0.03, skip: float = 0.05
) -> int:
    d = np.asarray(end, float) - np.asarray(start, float)
    length = float(np.linalg.norm(d))
    if length < 1e-6 or len(cloud) == 0:
        return 0
    u = d / length
    rel = cloud - np.asarray(start, float)
    t = rel @ u
    perp = np.linalg.norm(rel - np.outer(t, u), axis=1)
    return int(((t > skip) & (t < length) & (perp < radius)).sum())


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if len(points) == 0 or voxel <= 0:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    mins = keys.min(axis=0)
    shifted = keys - mins
    spans = shifted.max(axis=0) + 1
    # Fast 1D 64-bit packed unique when coordinate spans fit without overflow (~5-10x faster than axis=0 unique)
    if int(spans[0]) * int(spans[1]) * int(spans[2]) < (1 << 62):
        packed = shifted[:, 0] + int(spans[0]) * (shifted[:, 1] + int(spans[1]) * shifted[:, 2])
        _, idx = np.unique(packed, return_index=True)
        return points[idx]
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[idx]


def path_length(positions: np.ndarray) -> float:
    if len(positions) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
