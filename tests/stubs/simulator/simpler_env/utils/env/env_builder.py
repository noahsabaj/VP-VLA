from pathlib import Path

import mani_skill2_real2sim.envs.custom_scenes.put_on_in_scene  # noqa: F401 -- registers the built-in tasks
from fakeworld import trace
from mani_skill2_real2sim.utils.registration import REGISTERED

CONTROL_MODE = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"


def get_robot_control_mode(robot, policy):
    assert robot == "widowx", robot
    return CONTROL_MODE


class TimeLimit:
    def __init__(self, env, max_episode_steps):
        self.unwrapped, self.max_episode_steps = env, max_episode_steps

    def __getattr__(self, name):
        return getattr(self.unwrapped, name)

    def reset(self, seed=None, options=None):
        self.elapsed = 0
        return self.unwrapped.reset(seed=seed, options=options)

    def step(self, action):
        self.elapsed += 1
        obs, reward, done, truncated, info = self.unwrapped.step(action)
        return obs, reward, done, truncated or self.elapsed >= self.max_episode_steps, info


def build_maniskill2_env(env_name, *, control_mode, max_episode_steps, rgb_overlay_path, **kwargs):
    assert control_mode == CONTROL_MODE and Path(rgb_overlay_path).is_file(), (control_mode, rgb_overlay_path)
    trace.record("simulator", env=env_name, max_episode_steps=max_episode_steps, **kwargs)
    return TimeLimit(REGISTERED[env_name](control_mode=control_mode, **kwargs), max_episode_steps)
