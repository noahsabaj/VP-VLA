"""ManiSkill2_real2sim environment registration for all custom tasks (harder, novel, choice).

Import this module only inside the simulator environment (`SIMPLER_PYTHON`). Calling
`register_all()` is idempotent and also runs at import time so gym entry points resolve.
"""

from __future__ import annotations

import json
from collections import OrderedDict

import numpy as np
from mani_skill2_real2sim import ASSET_DIR
from mani_skill2_real2sim.envs.custom_scenes.put_on_in_scene import (
    PutEggplantInBasketScene,
    PutOnBridgeInSceneEnv,
)
from mani_skill2_real2sim.utils.registration import register_env
from transforms3d.quaternions import quat2mat

from .specs import CUSTOM_TASKS, MODEL_SCALES, PICK_MODELS, TaskSpec, fixed_layouts, random_layout

PICK_MODEL_JSON = ASSET_DIR / "custom" / "info_pick_custom_v0.json"
_REGISTERED: set[str] = set()


def _initial_layouts(spec: TaskSpec):
    if spec.has_fixed_layouts:
        return fixed_layouts(spec.name)
    xy, quats = random_layout(spec.name, 0, 0)
    return [xy], [quats]


class CustomBridgeScene(PutOnBridgeInSceneEnv):
    """Multi-object ManiSkill2 Bridge scene configured from a TaskSpec."""

    TASK_NAME: str
    OVERLAY_OBJECTS: tuple[str, ...] = ()

    def __init__(self, **kwargs):
        self.task: TaskSpec = CUSTOM_TASKS[self.TASK_NAME]
        xys, quats = _initial_layouts(self.task)
        picks = [m for m in self.task.objects if m in PICK_MODELS]
        if picks:
            db = json.loads(PICK_MODEL_JSON.read_text())
            infos = {m: {**db[m], "scales": [MODEL_SCALES.get(m, 1.0)]} for m in picks}
            kwargs["model_db_override"] = {**infos, **kwargs.get("model_db_override", {})}
        if self.OVERLAY_OBJECTS:
            kwargs.setdefault("rgb_always_overlay_objects", list(self.OVERLAY_OBJECTS))
        PutOnBridgeInSceneEnv.__init__(
            self,
            source_obj_name=self.task.objects[0],
            target_obj_name=self.task.objects[1],
            xy_configs=xys,
            quat_configs=quats,
            **kwargs,
        )

    def reset(self, seed=None, options=None):
        options = dict(options or {})
        self.set_episode_rng(seed)
        obj_init_options = dict(options.get("obj_init_options", {}))
        n = len(self._xy_configs) * len(self._quat_configs)
        q = len(self._quat_configs)
        episode_id = obj_init_options.get("episode_id", self._episode_rng.randint(n))
        obj_init_options.update(
            source_obj_id=0,
            target_obj_id=1,
            init_xys=self._xy_configs[(episode_id % n) // q],
            init_rot_quats=self._quat_configs[episode_id % q],
        )
        options["model_ids"] = list(self.task.objects)
        options["obj_init_options"] = obj_init_options
        obs, info = super(PutOnBridgeInSceneEnv, self).reset(seed=self._episode_seed, options=options)
        info.update({"episode_id": episode_id})
        return obs, info

    def _load_model(self):
        super()._load_model()
        seen: dict[str, int] = {}
        for obj in self.episode_objs:
            count = seen[obj.name] = seen.get(obj.name, 0) + 1
            if count > 1:
                obj.name = f"{obj.name}_{count}"

    def _initialize_actors(self):
        super()._initialize_actors()
        sizes = zip(self.episode_objs, self.episode_model_bbox_sizes, strict=True)
        self.episode_obj_bboxes_world = [quat2mat(obj.pose.q) @ size for obj, size in sizes]

    def _initialize_episode_stats(self):
        self.episode_stats = OrderedDict((self.task.pair_name(p), False) for p in self.task.goals + self.task.logged)
        self.episode_stats["moved_other_obj"] = False

    def _on(self, source: int, target: int, completely: bool, z_offset: float = 0.02) -> bool:
        src, tgt = self.episode_objs[source], self.episode_objs[target]
        offset = src.pose.transform(src.cmass_local_pose).p - tgt.pose.transform(tgt.cmass_local_pose).p
        half_src = self.episode_obj_bboxes_world[source] / 2
        half_tgt = self.episode_obj_bboxes_world[target] / 2
        if np.linalg.norm(offset[:2]) > np.linalg.norm(half_tgt[:2]) + 0.003:
            return False
        if not (offset[2] > 0 and offset[2] - half_tgt[2] - half_src[2] <= z_offset):
            return False
        if not completely:
            return True
        allowed = {tgt.id} | {link.id for link in self.agent.robot.get_links()}
        for contact in self._scene.get_contacts():
            ids = (contact.actor0.id, contact.actor1.id)
            if src.id not in ids:
                continue
            other = ids[1] if ids[0] == src.id else ids[0]
            if other not in allowed and np.linalg.norm(np.sum([p.impulse for p in contact.points], axis=0)) > 1e-6:
                return False
        return True

    def evaluate(self, **kwargs):
        on = {p: self._on(*p, z_offset=self.task.z_offset) for p in self.task.goals + self.task.logged}
        moving = {i for p in self.task.goals for i in p[:2]}
        starts = enumerate(zip(self.episode_objs, self.episode_obj_xyzs_after_settle, strict=True))
        moved_other = any(
            np.linalg.norm(np.asarray(xyz)[:2] - obj.pose.p[:2]) > 0.03 for i, (obj, xyz) in starts if i not in moving
        )
        stats = {self.task.pair_name(p): bool(v) for p, v in on.items()}
        stats["moved_other_obj"] = bool(moved_other)
        self.episode_stats.update(stats)
        return dict(stats, episode_stats=self.episode_stats, success=all(on[p] for p in self.task.goals))

    def get_language_instruction(self, **kwargs):
        return self.task.default_instruction


class CustomSinkScene(CustomBridgeScene, PutEggplantInBasketScene):
    """Sink scene using PutEggplantInBasketScene's sink asset and camera setup."""

    OVERLAY_OBJECTS = ("sink", "dummy_sink_target_plane")


def register_all() -> None:
    """Register every custom TaskSpec with ManiSkill2_real2sim once."""
    for name, spec in CUSTOM_TASKS.items():
        if name in _REGISTERED:
            continue
        base = CustomSinkScene if spec.scene_type == "sink" else CustomBridgeScene
        cls = type(name.split("-")[0], (base,), {"TASK_NAME": name, "__module__": __name__})
        globals()[cls.__name__] = cls
        register_env(name, max_episode_steps=spec.default_steps)(cls)
        _REGISTERED.add(name)


register_all()
