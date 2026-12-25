"""Rotations as (w, x, y, z) quaternions, and a six-joint arm whose joints are the hand's position and rotation."""

import math

import numpy as np

TOOL_DOWN = np.array([math.sqrt(0.5), 0.0, math.sqrt(0.5), 0.0])  # the hand's x axis points at the table


def multiply(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def inverse(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def matrix(q):
    """Rotation matrix whose columns are the rotated axes."""
    return np.stack([multiply(multiply(q, np.r_[0.0, axis]), inverse(q))[1:] for axis in np.eye(3)], axis=1)


def rotate(q, v):
    return multiply(multiply(q, np.r_[0.0, v]), inverse(q))[1:]


def from_rotvec(r):
    angle = math.sqrt(float(r[0] ** 2 + r[1] ** 2 + r[2] ** 2))
    if angle < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return np.r_[math.cos(angle / 2), np.asarray(r, dtype=float) / angle * math.sin(angle / 2)]


def to_rotvec(q):
    q = np.asarray(q, dtype=float) * (1.0 if q[0] >= 0 else -1.0)
    size = math.sqrt(float(q[1] ** 2 + q[2] ** 2 + q[3] ** 2))
    return np.zeros(3) if size < 1e-12 else q[1:] / size * 2.0 * math.atan2(size, float(q[0]))


def yaw_of(q):
    x, y, _ = rotate(q, (1.0, 0.0, 0.0))
    return math.atan2(y, x)


def arm_joints(p, q):
    return np.r_[p, to_rotvec(multiply(q, inverse(TOOL_DOWN)))]


def arm_pose(joints):
    return np.array(joints[:3], dtype=float), multiply(from_rotvec(joints[3:6]), TOOL_DOWN)
