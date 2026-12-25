"""Straight-line planner with the parts of MPlib's interface that `vpvla.controllers.motion` uses."""

from itertools import pairwise
from pathlib import Path

import numpy as np
from fakeworld import trace
from fakeworld.pose import arm_joints, arm_pose, rotate

# Distance of each link behind the tool point, along the hand.
LINKS = {
    "base_link": None,
    "gripper_link": 0.07,
    "left_finger_link": 0.04,
    "right_finger_link": 0.04,
    "ee_gripper_link": 0.0,
}
CLEARANCE, REACH = 0.045, 0.55
_random = np.random.RandomState(0)


def set_global_seed(seed):
    _random.seed(seed)
    trace.record("mplib", call="set_global_seed", seed=seed)


class Pose:
    def __init__(self, p, q):
        self.p, self.q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)


class _Model:
    def compute_forward_kinematics(self, qpos):
        assert len(qpos) == 8, qpos
        self.joints = qpos[:6]

    def get_link_pose(self, index):
        behind = list(LINKS.values())[index]
        if behind is None:
            return Pose((0, 0, 0), (1, 0, 0, 0))
        p, q = arm_pose(self.joints)
        return Pose(p + rotate(q, (-behind, 0.0, 0.0)), q)


class Planner:
    def __init__(self, urdf, move_group, *, srdf):  # without one, MPlib writes it beside the urdf
        assert Path(urdf).is_file() and Path(srdf).is_file() and move_group == "ee_gripper_link", (urdf, srdf)
        self.user_link_names, self.pinocchio_model = list(LINKS), _Model()

    def update_point_cloud(self, cloud, resolution):
        self.cloud, self.resolution = np.asarray(cloud, dtype=float), resolution

    def _free(self, a, b):
        """Whether the segment keeps its distance from the cloud. Points near the start do not count."""
        cloud = self.cloud[np.sqrt(((self.cloud - a) ** 2).sum(axis=1)) > CLEARANCE]
        t = np.clip(((cloud - a) * (b - a)).sum(axis=1) / max(float(((b - a) ** 2).sum()), 1e-9), 0.0, 1.0)
        return not (((cloud - a - t[:, None] * (b - a)) ** 2).sum(axis=1) < CLEARANCE**2).any()

    def _result(self, call, status, stops, **options):
        trace.record("mplib", call=call, status=status, resolution=self.resolution, **options)
        if status != "Success":
            return {"status": status}
        legs = [a + np.linspace(0, 1, 13)[:, None] * (b - a) for a, b in pairwise(stops)]
        return {"status": status, "position": np.concatenate([legs[0], *(leg[1:] for leg in legs[1:])])}

    def plan_screw(self, goal, qpos, time_step):
        start, end = np.asarray(qpos[:6], dtype=float), arm_joints(goal.p, goal.q)
        status = "Success" if self._free(start[:3], end[:3]) else "screw plan failed"
        return self._result("plan_screw", status, [start, end], time_step=time_step)

    def plan_pose(self, goal, qpos, time_step, planning_time):
        """Go over the obstacles. The random detour shows which seed the planner got."""
        start, end = np.asarray(qpos[:6], dtype=float), arm_joints(goal.p, goal.q)
        over = (start + end) / 2
        over[:2] += _random.uniform(-0.02, 0.02, 2)
        over[2] = max(start[2], end[2]) + 0.04
        if float((goal.p**2).sum()) > REACH**2:
            status = "IK Failed! Cannot find valid solution."
        elif self._free(start[:3], over[:3]) and self._free(over[:3], end[:3]):
            status = "Success"
        else:
            status = "RRT Failed. Timeout"
        return self._result("plan_pose", status, [start, over, end], time_step=time_step, planning_time=planning_time)
