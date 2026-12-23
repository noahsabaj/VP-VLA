"""Poses and the extra camera that a scene can add. Poses are float32, as in SAPIEN."""

import numpy as np
from fakeworld.pose import inverse, multiply, rotate
from fakeworld.view import CAMERA_R, FOCAL, HEIGHT, WIDTH

CV_FROM_SAPIEN = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])  # right, down, forward from forward, left, up
FIRST_MESH_ID = 1000
INTRINSIC = np.array([[FOCAL, 0, WIDTH / 2], [0, FOCAL, HEIGHT / 2], [0, 0, 1]], dtype=np.float32)


class Pose:
    def __init__(self, p=(0, 0, 0), q=(1, 0, 0, 0)):
        self.p, self.q = np.array(p, dtype=np.float32), np.array(q, dtype=np.float32)

    def transform(self, other):
        return Pose(self.p + rotate(self.q, other.p), multiply(self.q, other.q))

    def inverse(self):
        return Pose(-rotate(inverse(self.q), self.p), inverse(self.q))

    def vector(self):
        return np.r_[self.p, self.q]


def camera_from_world(base, p):
    """OpenCV extrinsic matrix of a camera at `p` in the robot's frame that looks the way the main camera does."""
    world_from_cam = np.eye(4)
    world_from_cam[:3, :3] = np.stack([rotate(base.q, axis) for axis in CAMERA_R.T], axis=1)
    world_from_cam[:3, 3] = base.p + rotate(base.q, p)
    return np.linalg.inv(world_from_cam).astype(np.float32)


def segmentation(actor_ids):
    """Four channels. The first holds mesh ids, which must not pass for the actor ids in the second."""
    empty = np.zeros_like(actor_ids)
    return np.stack([actor_ids + FIRST_MESH_ID, actor_ids, empty, empty], axis=-1).astype(np.uint32)


class Camera:
    """A second view from a shifted position. `render` gives depth and actor ids for a camera position."""

    def __init__(self, base, render, width, height):
        assert (width, height) == (WIDTH, HEIGHT)
        self._base, self._render = base, render

    def set_focal_lengths(self, fx, fy):
        assert fx == fy == FOCAL

    def set_principal_point(self, cx, cy):
        assert (cx, cy) == (WIDTH / 2, HEIGHT / 2)

    def set_local_pose(self, pose):
        local = self._base.inverse().transform(pose)
        axes = np.stack([rotate(local.q, axis) for axis in np.eye(3)], axis=1)
        assert np.allclose(axes, CAMERA_R @ CV_FROM_SAPIEN, atol=1e-5), "only parallel cameras are drawn"
        self._p = local.p.astype(float)

    def take_picture(self):
        _, self._depth, self._ids = self._render(self._p)

    def get_extrinsic_matrix(self):
        return camera_from_world(self._base, self._p)

    def get_intrinsic_matrix(self):
        return INTRINSIC

    def get_float_texture(self, name):
        assert name == "Position"
        seen = self._depth > 0
        return np.stack([np.zeros_like(self._depth)] * 2 + [-self._depth, np.where(seen, 0.5, 1.0)], axis=-1)

    def get_uint32_texture(self, name):
        assert name == "Segmentation"
        return segmentation(self._ids)
