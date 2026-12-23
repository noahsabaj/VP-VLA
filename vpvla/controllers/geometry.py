"""Pose math, trajectory resampling, depth camera geometry, and point-cloud utilities (pure NumPy)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from vpvla.scenes.noise import DepthNoise
from vpvla.scenes.specs import quat_mul

from .base import CameraObservation

MIN_DEPTH_M = 1e-3
MAX_DEPTH_M = 2.0


def quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qw, qx, qy, qz] to 3x3 rotation matrix."""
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
    """Convert 3x3 rotation matrix to unit quaternion [qw, qx, qy, qz]."""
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
    """Convert 3x3 rotation matrix to 3D axis-angle rotation vector."""
    r = np.asarray(r, dtype=np.float64)
    theta = math.acos(float(np.clip((np.trace(r) - 1.0) * 0.5, -1.0, 1.0)))
    skew_vec = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64)
    if theta < 1e-8:
        return 0.5 * skew_vec
    if abs(math.pi - theta) < 1e-5:
        axis = mat_to_quat(r)[1:]
        norm = float(np.linalg.norm(axis))
        return (axis / norm * theta) if norm > 1e-12 else np.zeros(3, dtype=np.float64)
    return (theta / (2.0 * math.sin(theta))) * skew_vec


def euler_to_matrix(rpy: np.ndarray | list[float]) -> np.ndarray:
    """Intrinsic/extrinsic sxyz roll, pitch, yaw -> 3x3 rotation matrix (Rz Ry Rx)."""
    r, p, y = (float(a) for a in rpy)
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def matrix_to_euler(m: np.ndarray) -> np.ndarray:
    """Inverse of `euler_to_matrix` with pitch in [-pi/2, pi/2]."""
    return np.array(
        [np.arctan2(m[2, 1], m[2, 2]), np.arctan2(-m[2, 0], np.hypot(m[0, 0], m[1, 0])), np.arctan2(m[1, 0], m[0, 0])],
        dtype=np.float64,
    )


def pose_to_mat(pose: np.ndarray) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3], mat[:3, :3] = pose[:3], quat_to_mat(pose[3:])
    return mat


def mat_to_pose(mat: np.ndarray) -> np.ndarray:
    return np.concatenate([mat[:3, 3], mat_to_quat(mat[:3, :3])])


def rotate_z_quat(home_quat: np.ndarray, angle_rad: float) -> np.ndarray:
    """Rotate `home_quat` [w, x, y, z] about world +z by `angle_rad`."""
    z_q = np.array([math.cos(angle_rad / 2.0), 0.0, 0.0, math.sin(angle_rad / 2.0)], dtype=np.float64)
    return quat_mul(z_q, np.asarray(home_quat, dtype=np.float64))


def ee_delta_action(
    target_pose: np.ndarray, desired_pose: np.ndarray, ee_pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Invert ManiSkill2 `ee_align2` target-delta rule -> (world_vector, rot_axangle)."""
    r_delta = pose_to_mat(desired_pose)[:3, :3] @ pose_to_mat(target_pose)[:3, :3].T
    return desired_pose[:3] - ee_pos - r_delta @ (target_pose[:3] - ee_pos), mat_to_rotvec(r_delta)


def rotation_angle(pose_a: np.ndarray, pose_b: np.ndarray) -> float:
    r_a, r_b = pose_to_mat(pose_a)[:3, :3], pose_to_mat(pose_b)[:3, :3]
    return math.acos(float(np.clip((np.trace(r_a.T @ r_b) - 1.0) * 0.5, -1.0, 1.0)))


def slerp_quat(qa: np.ndarray, qb: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between [w, x, y, z] quaternions."""
    qa = np.asarray(qa, dtype=np.float64)
    qb = np.asarray(qb, dtype=np.float64)
    qa, qb = qa / np.linalg.norm(qa), qb / np.linalg.norm(qb)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb, dot = -qb, -dot
    if dot > 0.9995:
        out = qa + t * (qb - qa)
        return out / np.linalg.norm(out)
    theta0 = math.acos(min(dot, 1.0))
    sin0 = math.sin(theta0)
    return (math.sin(theta0 * (1.0 - t)) / sin0) * qa + (math.sin(theta0 * t) / sin0) * qb


def interpolate_poses(a: np.ndarray, b: np.ndarray, max_pos: float, max_rot: float) -> list[np.ndarray]:
    """Waypoints from a (exclusive) to b (inclusive) respecting position & rotation step limits."""
    n = max(1, math.ceil(max(float(np.linalg.norm(b[:3] - a[:3])) / max_pos, rotation_angle(a, b) / max_rot)))
    return [
        np.concatenate([a[:3] + float(t) * (b[:3] - a[:3]), slerp_quat(a[3:], b[3:], float(t))])
        for t in np.linspace(0.0, 1.0, n + 1)[1:]
    ]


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

        _, (w, h), angle = cv2.minAreaRect((points_xy * 1000.0).astype(np.float32))
        side = float(np.deg2rad(angle if w >= h else angle + 90.0))
    turn = (
        side + math.pi / 2.0 - math.atan2(float(closing[1]), float(closing[0])) + math.pi / 2.0
    ) % math.pi - math.pi / 2.0
    return rotate_z_quat(home_quat, turn)


def _in_box(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return (
        (pts[..., 0] >= lo[0])
        & (pts[..., 0] <= hi[0])
        & (pts[..., 1] >= lo[1])
        & (pts[..., 1] <= hi[1])
        & (pts[..., 2] >= lo[2])
        & (pts[..., 2] <= hi[2])
    )


def valid_depth(z: np.ndarray, max_depth: float = MAX_DEPTH_M) -> np.ndarray:
    return (z > MIN_DEPTH_M) & (z < max_depth)


def _points_in_spheres(pts: np.ndarray, spheres: np.ndarray) -> np.ndarray:
    inside = np.zeros(pts.shape[:-1], dtype=bool)
    if pts.size == 0 or len(spheres) == 0:
        return inside
    sph = np.asarray(spheres, dtype=np.float32)
    centers, r_max = sph[:, :3], float(sph[:, 3].max())
    near = _in_box(pts, centers.min(axis=0) - r_max, centers.max(axis=0) + r_max)
    if near.any():
        # One sphere at a time over contiguous columns. An N x spheres x 3 temporary is over 10x slower.
        x, y, z = pts[near].T.copy()
        hit = np.zeros(len(x), dtype=bool)
        for (cx, cy, cz), r2 in zip(centers, sph[:, 3] ** 2, strict=True):
            hit |= (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 < r2
        inside[near] = hit
    return inside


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
            x_c = (u - np.float32(self.intrinsic[0, 2])) * z * np.float32(1.0 / self.intrinsic[0, 0])
            y_c = (v - np.float32(self.intrinsic[1, 2])) * z * np.float32(1.0 / self.intrinsic[1, 1])
            r = self.base_from_cam[:3, :3].astype(np.float32)
            t = self.base_from_cam[:3, 3].astype(np.float32)
            out = np.empty((h, w, 3), dtype=np.float32)
            for k in range(3):
                out[..., k] = r[k, 0] * x_c + r[k, 1] * y_c + r[k, 2] * z + t[k]
            self._pixel_points_cache = out
        return self._pixel_points_cache

    def valid_fraction(self, mask: np.ndarray) -> float:
        """Share of the mask's pixels that have usable depth."""
        m = np.asarray(mask).astype(bool)
        return float((m & valid_depth(self.depth)).sum() / max(int(m.sum()), 1))

    def points(self, mask: np.ndarray | None = None, max_depth: float = MAX_DEPTH_M) -> np.ndarray:
        valid = valid_depth(self.depth, max_depth)
        if mask is not None:
            valid &= mask.astype(bool)
        return self.pixel_points()[valid]

    def supplement(self, second: CameraView) -> CameraView:
        """Reproject a second depth image into holes. Preserve the primary view and its obstacle cloud."""
        import copy

        inv = np.linalg.inv(self.base_from_cam)
        pts = second.points() @ inv[:3, :3].T + inv[:3, 3]
        pts = pts[valid_depth(pts[:, 2])]
        pixels = pts @ self.intrinsic.T
        x, y = np.rint(pixels[:, :2] / pixels[:, 2:]).astype(np.int64).T
        h, w = self.depth.shape
        visible = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        buffers = np.full(self.depth.shape, np.inf)
        np.minimum.at(buffers, (y[visible], x[visible]), pts[visible, 2])
        result = copy.copy(self)
        result._obstacle_cloud_cache = {}
        holes = (self.depth <= 1e-3) & np.isfinite(buffers)
        result.fill_missing_depth(np.where(holes, buffers, self.depth))
        return result

    def obstacle_cloud(self, voxel: float = 0.01, workspace=None) -> np.ndarray:
        cache_key = (float(voxel), (tuple(workspace[0]), tuple(workspace[1])) if workspace is not None else None)
        if cache_key in self._obstacle_cloud_cache:
            return self._obstacle_cloud_cache[cache_key]
        pts = self.points()
        if workspace is not None and len(pts) > 0:
            pts = pts[_in_box(pts, np.asarray(workspace[0], np.float32), np.asarray(workspace[1], np.float32))]
        if self.robot_spheres is not None and len(pts) > 0:
            pts = pts[~_points_in_spheres(pts, self.robot_spheres)]
        if self.ignore_sphere is not None and len(pts) > 0:
            center, radius = self.ignore_sphere
            diff = pts - np.asarray(center, dtype=np.float32)
            pts = pts[(diff * diff).sum(axis=1) > np.float32(radius * radius)]
        cloud = voxel_downsample(pts, voxel)
        self._obstacle_cloud_cache[cache_key] = cloud
        return cloud

    @staticmethod
    def object_mask(mask: np.ndarray, erode_px: int = 2) -> np.ndarray:
        mask_u8 = mask.astype(np.uint8)
        if erode_px > 0 and mask_u8.sum() > 50:
            import cv2

            mask_u8 = cv2.erode(mask_u8, np.ones((2 * erode_px + 1,) * 2, np.uint8))
        return mask_u8

    def object_points(self, mask: np.ndarray, erode_px: int = 2) -> np.ndarray:
        pts = self.points(self.object_mask(mask, erode_px))
        if len(pts) < 5:
            return pts
        dist = np.linalg.norm(pts - np.median(pts, axis=0), axis=1)
        return pts[dist < max(0.05, 3.0 * float(np.median(dist)))]

    def horizontal_center(self, mask: np.ndarray, points: np.ndarray) -> np.ndarray | None:
        """Intersect detected mask rays with the horizontal plane at the measured median height.

        Only the estimated XY destination changes. No simulated masks, object poses or
        inferred obstacles enter this calculation.
        """
        if len(points) < 5:
            return None
        m = np.asarray(mask, dtype=bool)
        if not 0.10 <= self.valid_fraction(m) < 1.0:
            return None
        v, u = np.nonzero(self.object_mask(m))
        if len(u) < 5:
            return None
        k = self.intrinsic
        cam_rays = np.column_stack(((u - k[0, 2]) / k[0, 0], (v - k[1, 2]) / k[1, 1], np.ones(len(u))))
        rays = cam_rays @ self.base_from_cam[:3, :3].T
        origin = self.base_from_cam[:3, 3]
        if np.any(np.abs(rays[:, 2]) < 1e-6):
            return None
        distance = (np.median(points[:, 2]) - origin[2]) / rays[:, 2]
        if not ((distance > 1e-3) & (distance < 2.0)).all():
            return None
        return origin[:2] + np.median(distance[:, None] * rays[:, :2], axis=0)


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
    proj = xy @ np.linalg.eigh(xy.T @ xy)[1][:, 0]
    return float(np.percentile(proj, 95) - np.percentile(proj, 5))


def corridor_points(
    cloud: np.ndarray, start: np.ndarray, end: np.ndarray, radius: float = 0.03, skip: float = 0.05
) -> int:
    d = np.asarray(end, float) - np.asarray(start, float)
    length = float(np.linalg.norm(d))
    if length < 1e-6 or len(cloud) == 0:
        return 0
    u, rel = d / length, cloud - np.asarray(start, float)
    t = rel @ u
    perp = np.linalg.norm(rel - np.outer(t, u), axis=1)
    return int(((t > skip) & (t < length) & (perp < radius)).sum())


def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if len(points) == 0 or voxel <= 0:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    shifted = keys - keys.min(axis=0)
    spans = shifted.max(axis=0) + 1
    if int(spans[0]) * int(spans[1]) * int(spans[2]) < (1 << 62):
        packed = shifted[:, 0] + int(spans[0]) * (shifted[:, 1] + int(spans[1]) * shifted[:, 2])
        _, idx = np.unique(packed, return_index=True)
        return points[idx]
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[idx]


def path_length(positions: np.ndarray) -> float:
    return 0.0 if len(positions) < 2 else float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum())
