"""Conversions between simulator actions, robot poses and the Bridge action and state labels (pure NumPy)."""

from __future__ import annotations

from typing import Any

import numpy as np

from vpvla.scenes.noise import rotvec_to_mat

from .base import StepAction
from .geometry import euler_to_matrix, mat_to_rotvec, matrix_to_euler, pose_to_mat


def label_from_action(action: StepAction | dict[str, Any]) -> np.ndarray:
    """Convert a simulator action into VP-VLA's 7D action label [dx, dy, dz, roll, pitch, yaw, open]."""
    if isinstance(action, StepAction):
        wv, rot, grip = action.world_vector, action.rot_axangle, action.gripper
    else:
        wv = np.asarray(action["world_vector"], dtype=np.float64).reshape(3)
        rot = np.asarray(action["rot_axangle"], dtype=np.float64).reshape(3)
        grip = float(np.asarray(action["gripper"], dtype=np.float64).reshape(-1)[0])
    rpy = matrix_to_euler(rotvec_to_mat(rot))
    return np.concatenate([np.asarray(wv, dtype=np.float64).reshape(3), rpy, [1.0 if grip > 0.0 else 0.0]])


def action_from_label(label: np.ndarray) -> StepAction:
    """Inverse of `label_from_action` (WidowX Bridge, action_scale=1)."""
    arr = np.asarray(label, dtype=np.float64)
    return StepAction(
        world_vector=arr[:3].copy(),
        rot_axangle=mat_to_rotvec(euler_to_matrix(arr[3:6])),
        gripper=1.0 if arr[6] > 0.5 else -1.0,
    )


def state_from_ee_pose(ee_pose: np.ndarray, gripper_open: float) -> np.ndarray:
    """Bridge 8D state: [x, y, z, roll, pitch, yaw, 0.0, gripper_open] in robot base frame."""
    mat = pose_to_mat(ee_pose)
    return np.concatenate([mat[:3, 3], matrix_to_euler(mat[:3, :3]), [0.0, float(gripper_open)]])
