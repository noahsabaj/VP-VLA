"""A kinematic tabletop with ManiSkill2_real2sim's interface.

The hand follows the align2 target-delta controller with a small lag. Fingers that close on an object carry it, and
an object that is let go lands on whatever is under it.
"""

import os
import time
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
from fakeworld import trace
from fakeworld.pose import TOOL_DOWN, arm_joints, from_rotvec, inverse, matrix, multiply, rotate, yaw_of
from fakeworld.view import (
    CAMERA_P,
    CAMERA_R,
    FOCAL,
    HAND_CENTER,
    HEIGHT,
    MODELS,
    TABLE_COLOR,
    TABLE_Z,
    WIDTH,
    hand_color,
)
from mani_skill2_real2sim.utils.registration import register_env
from sapien.core import INTRINSIC, Camera, Pose, camera_from_world, segmentation

BASE_Z = 0.87
HOME = np.array([0.20, 0.02, 0.17])
FINGER_CLOSED, FINGER_OPEN, FINGER_STEP = 0.015, 0.037, 0.008
FOLLOW = 0.85  # share of the remaining distance that the hand covers in one control step
# In scenes with cubes the hand first hangs a little askew, and with a cube it stays so far behind that it has to settle.
FOLLOW_WITH_CUBE, ASKEW = 0.5, from_rotvec((0.04, 0.0, 0.0))
TABLE_ID, HAND_ID, FINGER_ID, FIRST_OBJECT_ID = 1, 2, 3, 10
_RAYS = (
    CAMERA_R[:, 0] * ((np.arange(WIDTH)[None, :, None] - WIDTH / 2) / FOCAL)
    + CAMERA_R[:, 1] * ((np.arange(HEIGHT)[:, None, None] - HEIGHT / 2) / FOCAL)
    + CAMERA_R[:, 2]
)
_TABLE_DEPTH = np.where(_RAYS[..., 2] < -0.1, (TABLE_Z - CAMERA_P[2]) / np.minimum(_RAYS[..., 2], -0.1), 0.0)


class Actor:
    def __init__(self, actor_id, name):
        self.id, self.name = actor_id, name
        self.size, self.color = np.array(MODELS[name][0]), MODELS[name][1]
        self.pose, self.cmass_local_pose = Pose(), Pose()

    @property
    def top(self):
        return float(self.pose.p[2]) + self.size[2] / 2

    def offset(self, xy):
        """`xy` along and across the object."""
        return rotate(inverse(self.pose.q), np.r_[xy - self.pose.p[:2], 0.0])[:2]


def _contact(a, b):
    point = SimpleNamespace(impulse=np.array([0.0, 0.0, 1.0]))
    return SimpleNamespace(actor0=SimpleNamespace(id=a), actor1=SimpleNamespace(id=b), points=[point])


class PutOnInSceneEnv:
    def __init__(self, robot, camera_cfgs, control_mode, **_simulation):
        self.robot, self.segmentation = robot, camera_cfgs["add_segmentation"]
        links = [SimpleNamespace(id=HAND_ID), SimpleNamespace(id=FINGER_ID)]
        self._arm, self._gripper = SimpleNamespace(ee_pose_at_base=None), SimpleNamespace(qpos=None)
        parts = {"arm": self._arm, "gripper": self._gripper}
        self.agent = SimpleNamespace(
            control_mode=control_mode,
            controllers={control_mode: SimpleNamespace(controllers=parts)},
            robot=SimpleNamespace(get_links=lambda: links),
        )
        self._scene = SimpleNamespace(
            get_contacts=self._contacts,
            add_camera=lambda name, width, height, *_view: Camera(self.base, self._render, width, height),
            update_render=lambda: None,
            remove_camera=lambda camera: None,
        )
        self._actions = None

    @property
    def unwrapped(self):
        return self

    def set_episode_rng(self, seed):
        self._episode_seed = seed
        self._episode_rng = np.random.RandomState(seed)

    def reset(self, seed=None, options=None):
        robot, objects = options["robot_init_options"], options["obj_init_options"]
        self.base = Pose([*robot["init_xy"], BASE_Z], robot["init_rot_quat"])
        self._target = Pose(HOME, TOOL_DOWN)
        self._arm.ee_pose_at_base = Pose(HOME, TOOL_DOWN)
        self._finger, self.held, self._grip = FINGER_OPEN, None, None
        self._model_ids, self._layout = options["model_ids"], objects
        self._load_model()
        if any("cube" in obj.name for obj in self.episode_objs):
            self._arm.ee_pose_at_base = Pose(HOME, multiply(ASKEW, TOOL_DOWN))
        self._initialize_actors()
        self._initialize_episode_stats()
        if self._actions is not None:
            self._actions.close()
        self._episode = f"{type(self).__name__}.{objects['episode_id']}"
        self._actions = (trace.FOLDER / f"{self._episode}.f32").open("wb")
        golden = trace.FOLDER / f"{self._episode}.golden"
        self._golden = np.fromfile(golden, dtype=np.float32).reshape(-1, 7) if golden.exists() else np.empty((0, 7))
        self._step = 0
        return self._observe(), {}

    def _load_model(self):
        self.episode_objs = [Actor(FIRST_OBJECT_ID + i, name) for i, name in enumerate(self._model_ids)]
        self.episode_source_obj = self.episode_objs[self._layout["source_obj_id"]]
        self.episode_target_obj = self.episode_objs[self._layout["target_obj_id"]]

    def _initialize_actors(self):
        for obj, xy, q in zip(self.episode_objs, self._layout["init_xys"], self._layout["init_rot_quats"], strict=True):
            obj.pose = Pose([*xy, BASE_Z + TABLE_Z + obj.size[2] / 2], q)
        self.episode_model_bbox_sizes = [obj.size for obj in self.episode_objs]
        self.episode_obj_xyzs_after_settle = [obj.pose.p for obj in self.episode_objs]
        self.episode_source_obj_bbox_world = matrix(self.episode_source_obj.pose.q) @ self.episode_source_obj.size
        self.episode_target_obj_bbox_world = matrix(self.episode_target_obj.pose.q) @ self.episode_target_obj.size

    def close(self):
        if self._actions is not None:
            self._actions.close()

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        self._actions.write(action.tobytes())
        self._actions.flush()
        action = self._without_rounding_error(action)
        self._step += 1
        pause = trace.FOLDER / "pause"
        if self._step == 5 and pause.is_file() and pause.read_text() == self._episode:
            pause.rename(pause.with_name("paused"))
            time.sleep(600)
        self._move_hand(np.clip(np.asarray(action[:6], dtype=float), -1.0, 1.0))
        self._move_fingers(FINGER_CLOSED + (FINGER_OPEN - FINGER_CLOSED) * (float(action[6]) + 1) / 2)
        info = self.evaluate()
        trace.meet_other_workers()
        return self._observe(), float(info["success"]), bool(info["success"]), False, info

    def _without_rounding_error(self, action):
        """The golden action of this step when the received one is as good as equal.

        Another machine rounds differently. One pixel or gray level more would move the policy's next target by a
        millimeter, and the two runs would drift apart although they do the same.
        """
        golden = self._golden[self._step : self._step + 1]
        close = len(golden) and np.abs(golden[0] - action).max() <= float(os.environ["E2E_ACTION_TOLERANCE"])
        return golden[0] if close else np.round(action, 6)

    def _move_hand(self, delta):
        ee, turn = self._arm.ee_pose_at_base, from_rotvec(delta[3:])
        p = ee.p + rotate(turn, self._target.p - ee.p) + delta[:3]
        self._target = Pose([p[0], p[1], max(p[2], TABLE_Z + 0.004)], multiply(turn, self._target.q))
        follow = FOLLOW_WITH_CUBE if self.held is not None and "cube" in self.held.name else FOLLOW
        self._arm.ee_pose_at_base = Pose(ee.p + follow * (self._target.p - ee.p), self._target.q)
        if self.held is not None:
            self.held.pose = self._hand().transform(self._grip)

    def _hand(self):
        return self.base.transform(self._arm.ee_pose_at_base)

    def _move_fingers(self, goal):
        if self.held is not None:
            if goal <= self._finger:
                return
            self._let_go()
        finger = self._finger + float(np.clip(goal - self._finger, -FINGER_STEP, FINGER_STEP))
        between = self._between_fingers() if finger < self._finger else None
        if between is not None and finger <= (stop := FINGER_CLOSED + between.size[1] / 2):
            self.held, finger = between, stop
            self._grip = self._hand().inverse().transform(between.pose)
        if self.held is None and finger < FINGER_CLOSED + 1e-6 < self._finger:
            self._push_missed_cubes()
        self._finger = finger

    def _push_missed_cubes(self):
        """A cube that closing fingers miss ends up away from where the first frame showed it."""
        hand = self._hand().p
        for obj in self.episode_objs:
            away = obj.pose.p - hand
            distance = float(np.hypot(away[0], away[1]))
            if "cube" in obj.name and 1e-3 < distance < 0.04 and hand[2] < obj.top:
                obj.pose = Pose(obj.pose.p + np.array([away[0], away[1], 0.0]) / distance * 0.03, obj.pose.q)

    def _between_fingers(self):
        hand = self._hand()
        closing = rotate(hand.q, (0.0, 1.0, 0.0))
        for obj in self.episode_objs:
            along, across = np.abs(obj.offset(hand.p[:2]))
            aligned = abs(float((rotate(obj.pose.q, (1.0, 0.0, 0.0)) * closing).sum())) < 0.6
            low = float(obj.pose.p[2]) - obj.size[2] / 2 - 0.002
            if aligned and along < obj.size[0] / 2 and across < 0.02 and low < hand.p[2] < obj.top + 0.004:
                return obj
        return None

    def _under(self, obj):
        """The highest object below the middle of `obj`, or None for the table."""
        below = [
            other
            for other in self.episode_objs
            if other is not obj
            and other is not self.held
            and other.top < float(obj.pose.p[2])
            and np.all(np.abs(other.offset(obj.pose.p[:2])) < other.size[:2] / 2)
        ]
        return max(below, key=lambda other: other.top, default=None)

    def _let_go(self):
        obj, self.held = self.held, None
        under = self._under(obj)
        floor = BASE_Z + TABLE_Z if under is None else under.top
        yaw = yaw_of(obj.pose.q)
        obj.pose = Pose([*obj.pose.p[:2], floor + obj.size[2] / 2], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def _contacts(self):
        contacts, hand = [], self._hand().p
        for obj in self.episode_objs:
            if obj is self.held:
                contacts.append(_contact(FINGER_ID, obj.id))
                continue
            under = self._under(obj)
            contacts.append(_contact(obj.id, TABLE_ID if under is None else under.id))
            if self.held is None and hand[2] < obj.top and np.all(np.abs(obj.offset(hand[:2])) < obj.size[:2] / 2):
                contacts.append(_contact(obj.id, FINGER_ID))
        return contacts

    def _observe(self):
        ee = self._arm.ee_pose_at_base
        self._gripper.qpos = np.full(2, self._finger, dtype=np.float32)
        rgb, depth, actor_ids = self._render(CAMERA_P)
        image = {"rgb": rgb, "depth": depth.astype(np.float32)[..., None]}
        if self.segmentation:
            image["Segmentation"] = segmentation(actor_ids)
        return {
            "image": {"3rd_view_camera": image},
            "camera_param": {
                "3rd_view_camera": {
                    "extrinsic_cv": camera_from_world(self.base, CAMERA_P),
                    "intrinsic_cv": INTRINSIC,
                }
            },
            "agent": {
                "base_pose": self.base.vector(),
                "qpos": np.r_[arm_joints(ee.p, ee.q), self._gripper.qpos].astype(np.float32),
                "controller": {"arm": {"target_pose": self._target.vector()}},
            },
            # Not the tool pose of the arm controller, which is the one to use.
            "extra": {"tcp_pose": self._hand().transform(Pose((0.01, 0.0, 0.0))).vector()},
        }

    def _render(self, camera_p):
        """Color, depth and actor ids seen from `camera_p`, which has the height of the main camera."""
        depth, ids = _TABLE_DEPTH.copy(), np.where(_TABLE_DEPTH > 0, TABLE_ID, 0)
        rgb = np.where((_TABLE_DEPTH > 0)[..., None], np.uint8(TABLE_COLOR), np.uint8((20, 20, 20)))
        ee, from_world = self._arm.ee_pose_at_base, self.base.inverse()
        boxes = [(obj.id, from_world.transform(obj.pose), obj.size, obj.color) for obj in self.episode_objs]
        opening = (self._finger - FINGER_CLOSED) / (FINGER_OPEN - FINGER_CLOSED)
        hand = ee.transform(Pose((-HAND_CENTER, 0, 0)))
        boxes.append((HAND_ID, hand, np.array([0.05, 0.022, 0.022]), hand_color(float(ee.p[2]), opening)))
        for actor_id, pose, size, color in boxes:
            window, distance = _box_distance(pose, size, camera_p)
            nearer = (distance > 0) & ((distance < depth[window]) | (depth[window] == 0))
            depth[window][nearer] = distance[nearer]
            ids[window][nearer] = actor_id
            rgb[window][nearer] = color
        return rgb, depth, ids


def _box_distance(pose, size, camera_p):
    """Camera depth of one box inside the pixel window that holds it (0 where the box is not hit)."""
    axes, half = matrix(pose.q), size / 2
    signs = np.stack(np.meshgrid([-1, 1], [-1, 1], [-1, 1]), axis=-1).reshape(-1, 3)
    corners = sum(axes[:, k] * (signs[:, k : k + 1] * half[k]) for k in range(3)) + pose.p - camera_p
    right, down, forward = (sum(corners[:, j] * CAMERA_R[j, k] for j in range(3)) for k in range(3))
    u, v = right / forward * FOCAL + WIDTH / 2, down / forward * FOCAL + HEIGHT / 2
    window = (
        slice(max(0, int(v.min())), max(0, int(v.max()) + 2)),
        slice(max(0, int(u.min())), max(0, int(u.max()) + 2)),
    )
    rays, start = _RAYS[window], camera_p - pose.p
    enter, leave = np.zeros(rays.shape[:2]), np.full(rays.shape[:2], np.inf)
    for k in range(3):
        along = sum(rays[..., j] * axes[j, k] for j in range(3))
        along = np.where(np.abs(along) < 1e-9, 1e-9, along)
        origin = sum(start[j] * axes[j, k] for j in range(3))
        a, b = (-half[k] - origin) / along, (half[k] - origin) / along
        enter, leave = np.maximum(enter, np.minimum(a, b)), np.minimum(leave, np.maximum(a, b))
    return window, np.where(leave > enter, enter, 0.0)


class PutOnBridgeInSceneEnv(PutOnInSceneEnv):
    """Two-object Bridge task. Tasks with their own reset pass every object themselves."""

    INSTRUCTION = ""

    def __init__(self, source_obj_name=None, target_obj_name=None, xy_configs=None, quat_configs=None, **kwargs):
        self._names = [source_obj_name, target_obj_name]
        self._xy_configs, self._quat_configs = xy_configs, quat_configs
        super().__init__(**kwargs)

    def reset(self, seed=None, options=None):
        self.set_episode_rng(seed)
        episode, q = options["obj_init_options"]["episode_id"], len(self._quat_configs)
        episode_layout = episode % (len(self._xy_configs) * q)
        layout = {
            **options["obj_init_options"],
            "source_obj_id": 0,
            "target_obj_id": 1,
            "init_xys": self._xy_configs[episode_layout // q],
            "init_rot_quats": self._quat_configs[episode_layout % q],
        }
        return super().reset(seed=seed, options={**options, "model_ids": self._names, "obj_init_options": layout})

    def _initialize_episode_stats(self):
        self.episode_stats = OrderedDict(is_src_obj_grasped=False, src_on_target=False)

    def evaluate(self, **kwargs):
        source, target = self.episode_source_obj, self.episode_target_obj
        on_target = source is not self.held and self._under(source) is target
        self.episode_stats.update(is_src_obj_grasped=source is self.held, src_on_target=on_target)
        return {"episode_stats": self.episode_stats, "success": on_target}

    def get_language_instruction(self, **kwargs):
        return self.INSTRUCTION


class PutEggplantInBasketScene(PutOnBridgeInSceneEnv):
    """The sink scenes derive from this class. The stand-in world has no sink."""


@register_env("PutCarrotOnPlateInScene-v0", max_episode_steps=60)
class PutCarrotOnPlateInScene(PutOnBridgeInSceneEnv):
    INSTRUCTION = "put carrot on plate"

    def __init__(self, **kwargs):
        corners = np.array([[-0.235, -0.075], [-0.085, -0.075], [-0.235, 0.075], [-0.085, 0.075]])
        pairs = [corners[[i, j]] for i in range(4) for j in range(4) if i != j]
        turns = [np.array([[1, 0, 0, 0], [1, 0, 0, 0]]), np.array([[np.sqrt(0.5), 0, 0, np.sqrt(0.5)], [1, 0, 0, 0]])]
        super().__init__("bridge_carrot_generated_modified", "bridge_plate_objaverse_larger", pairs, turns, **kwargs)
