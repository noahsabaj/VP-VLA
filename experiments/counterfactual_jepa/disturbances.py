"""Disturbance regimes and bit-exact SAPIEN + controller snapshot cloning for SimplerEnv WidowX.

Four diagnostic regimes spanning arXiv:2611.24778's validity boundary and failure modes:
1. `additive_ee_drift`: smooth unknown additive EE translation bias per step (expected win).
2. `mass_friction`: unknown object friction & linear/angular damping shift during interaction.
3. `discontinuous_contact`: grasp / contact boundary transitions crossing non-smooth contact jumps.
4. `multiplicative_gain`: unknown actuator gain scaling a_eff = alpha * a (theorem failure mode #3).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

TASKS: tuple[str, ...] = (
    "PutSpoonOnTableClothInScene-v0",
    "PutCarrotOnPlateInScene-v0",
    "StackGreenCubeOnYellowCubeBakedTexInScene-v0",
)

REGIMES: tuple[str, ...] = (
    "additive_ee_drift",
    "mass_friction",
    "discontinuous_contact",
    "multiplicative_gain",
)

HORIZONS: tuple[int, ...] = (1, 3, 5, 10)

# Physical state vector layout:
# [ee_xyz (3), ee_quat (4), finger_mean (1), obj_xyz (3), obj_quat (4), ee_to_obj_dist (1), is_grasped (1)]
STATE_DIM = 17
READOUT_INDICES: tuple[int, ...] = (0, 1, 2, 8, 9, 10)  # [ee_xyz (3), obj_xyz (3)]
READOUT_DIM = len(READOUT_INDICES)

MAX_TRANS_STEP = 0.08  # meters per 5 Hz control step
MAX_ROT_STEP = 0.45  # radians per 5 Hz control step


@dataclass(frozen=True)
class DisturbanceSpec:
    """Hidden per-episode / per-trial physical disturbance `u` held fixed across paired (a, a') rollouts."""

    regime: str
    ee_drift: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    static_friction: float = 0.6
    dynamic_friction: float = 0.5
    linear_damping: float = 0.1
    angular_damping: float = 0.1
    gain_scale: float = 1.0

    def to_vector(self) -> np.ndarray:
        """Compact 8-D numeric encoding for logging and analysis."""
        return np.array(
            [
                float(self.ee_drift[0]),
                float(self.ee_drift[1]),
                float(self.ee_drift[2]),
                float(self.static_friction),
                float(self.dynamic_friction),
                float(self.linear_damping),
                float(self.angular_damping),
                float(self.gain_scale),
            ],
            dtype=np.float32,
        )

    @classmethod
    def nominal(cls, regime: str = "nominal") -> DisturbanceSpec:
        return cls(regime=regime)


def sample_disturbance(regime: str, rng: np.random.Generator) -> DisturbanceSpec:
    """Draw a hidden disturbance `u` for one of the four diagnostic regimes."""
    if regime == "additive_ee_drift":
        # Unknown calibration / wind-like additive EE drift: +-1.2 cm/step -> up to +-6 cm over h=5.
        drift = rng.uniform(-0.012, 0.012, size=3).astype(np.float64)
        return DisturbanceSpec(regime=regime, ee_drift=drift)

    if regime == "mass_friction":
        # Wide log-uniform friction & viscous resistance shift on the manipulated object.
        mu_s = float(np.exp(rng.uniform(np.log(0.08), np.log(2.5))))
        mu_d = float(np.clip(mu_s * rng.uniform(0.75, 0.95), 0.05, 2.4))
        lin_damp = float(np.exp(rng.uniform(np.log(0.02), np.log(12.0))))
        ang_damp = float(np.exp(rng.uniform(np.log(0.02), np.log(8.0))))
        return DisturbanceSpec(
            regime=regime,
            static_friction=mu_s,
            dynamic_friction=mu_d,
            linear_damping=lin_damp,
            angular_damping=ang_damp,
        )

    if regime == "discontinuous_contact":
        # Small unknown lateral/vertical calibration jitter + moderate friction variance right at the
        # contact / grasp boundary so factual vs counterfactual commands jump across contact regimes.
        drift = rng.uniform(-0.005, 0.005, size=3).astype(np.float64)
        mu_s = float(np.exp(rng.uniform(np.log(0.25), np.log(1.6))))
        return DisturbanceSpec(
            regime=regime,
            ee_drift=drift,
            static_friction=mu_s,
            dynamic_friction=0.85 * mu_s,
            linear_damping=float(rng.uniform(0.05, 1.5)),
            angular_damping=float(rng.uniform(0.05, 1.5)),
        )

    if regime == "multiplicative_gain":
        # Theorem failure mode #3: unknown actuator gain alpha in [0.40, 2.20] (log-symmetric around ~0.94).
        alpha = float(np.exp(rng.uniform(np.log(0.40), np.log(2.20))))
        return DisturbanceSpec(regime=regime, gain_scale=alpha)

    raise ValueError(f"Unknown disturbance regime: {regime!r} (expected one of {REGIMES})")


def transform_action(action: np.ndarray, dist: DisturbanceSpec) -> np.ndarray:
    """Map commanded 7-DOF action `a` -> executed physical action `a_exec` under hidden disturbance `dist`."""
    a = np.asarray(action, dtype=np.float64).reshape(7).copy()
    # Apply multiplicative gain first (1.0 outside multiplicative_gain regime), then additive drift.
    a[:3] = dist.gain_scale * a[:3] + dist.ee_drift
    a[3:6] = dist.gain_scale * a[3:6]
    a[:3] = np.clip(a[:3], -MAX_TRANS_STEP, MAX_TRANS_STEP)
    a[3:6] = np.clip(a[3:6], -MAX_ROT_STEP, MAX_ROT_STEP)
    a[6] = float(np.clip(a[6], -1.0, 1.0))
    return a


def apply_physics_disturbance(env: Any, dist: DisturbanceSpec) -> dict[str, Any]:
    """Apply object friction & damping parameters in SAPIEN (no-op if env lacks source actor)."""
    unwrapped = getattr(env, "unwrapped", env)
    obj = getattr(unwrapped, "episode_source_obj", None)
    scene = getattr(unwrapped, "_scene", None)
    applied: dict[str, Any] = {
        "static_friction": dist.static_friction,
        "dynamic_friction": dist.dynamic_friction,
        "linear_damping": dist.linear_damping,
        "angular_damping": dist.angular_damping,
        "applied_shapes": 0,
    }
    if obj is None:
        return applied

    if hasattr(obj, "set_damping"):
        obj.set_damping(float(dist.linear_damping), float(dist.angular_damping))

    if scene is not None and hasattr(scene, "create_physical_material") and hasattr(obj, "get_collision_shapes"):
        mat = scene.create_physical_material(
            float(dist.static_friction),
            float(dist.dynamic_friction),
            0.05,
        )
        shapes = obj.get_collision_shapes()
        for shape in shapes:
            if hasattr(shape, "set_physical_material"):
                shape.set_physical_material(mat)
                applied["applied_shapes"] += 1
    return applied


@dataclass
class EnvSnapshot:
    """Bit-exact snapshot of SAPIEN physics, ManiSkill2 task counters, and PD controller internal targets."""

    sim_state: np.ndarray
    scene_pack: Any
    controller_states: dict[str, dict[str, Any]]
    elapsed_steps: int | None
    consecutive_grasp: int | None
    joint_drives: list[tuple[float, float]] = field(default_factory=list)


_CTRL_ATTRS = (
    "_target_pose",
    "_target_qpos",
    "_start_qpos",
    "_last_drive_qpos_targets",
    "_interpolation_path",
    "_interpolation_path_vel",
    "_step",
    "_prev_action",
)


def _iter_subcontrollers(unwrapped: Any) -> list[tuple[str, Any]]:
    agent = getattr(unwrapped, "agent", None)
    if agent is None:
        return []
    ctrl = getattr(agent, "controller", None)
    if ctrl is None:
        mode = getattr(agent, "control_mode", None)
        ctrls_map = getattr(agent, "controllers", None)
        if mode is not None and isinstance(ctrls_map, dict):
            ctrl = ctrls_map.get(mode)
    if ctrl is None:
        return []
    sub = getattr(ctrl, "controllers", None)
    if isinstance(sub, dict):
        return list(sub.items())
    return [("root", ctrl)]


def _clone_val(val: Any) -> Any:
    if val is None or isinstance(val, (int, float, bool, str)):
        return val
    if isinstance(val, np.ndarray):
        return val.copy()
    # SAPIEN Pose exposes .p and .q (avoid deep-copying C++ pybind objects directly).
    if hasattr(val, "p") and hasattr(val, "q") and not isinstance(val, dict):
        p_arr = np.asarray(val.p, dtype=np.float64).copy()
        q_arr = np.asarray(val.q, dtype=np.float64).copy()
        return ("__sapien_pose__", p_arr, q_arr)
    return copy.deepcopy(val)


def _restore_val(val: Any, template: Any) -> Any:
    if isinstance(val, tuple) and len(val) == 3 and val[0] == "__sapien_pose__":
        _, p, q = val
        if template is not None and hasattr(template, "__class__"):
            return template.__class__(p=p.copy(), q=q.copy())
        return (p.copy(), q.copy())
    if isinstance(val, np.ndarray):
        return val.copy()
    return copy.deepcopy(val)


def capture_snapshot(env: Any) -> EnvSnapshot:
    """Capture full simulator + controller state so paired counterfactual rollouts start identically."""
    unwrapped = getattr(env, "unwrapped", env)
    sim_state = np.asarray(unwrapped.get_state(), dtype=np.float64).copy()
    scene = getattr(unwrapped, "_scene", None)
    scene_pack = scene.pack() if (scene is not None and hasattr(scene, "pack")) else None

    ctrl_states: dict[str, dict[str, Any]] = {}
    for name, sub in _iter_subcontrollers(unwrapped):
        saved: dict[str, Any] = {}
        for attr in _CTRL_ATTRS:
            if hasattr(sub, attr):
                saved[attr] = _clone_val(getattr(sub, attr))
        ctrl_states[name] = saved

    joint_drives: list[tuple[float, float]] = []
    agent = getattr(unwrapped, "agent", None)
    robot = getattr(agent, "robot", None) if agent is not None else None
    if robot is not None and hasattr(robot, "get_active_joints"):
        for joint in robot.get_active_joints():
            dt = float(getattr(joint, "drive_target", 0.0))
            dvt = float(getattr(joint, "drive_velocity_target", 0.0))
            joint_drives.append((dt, dvt))

    elapsed = getattr(env, "_elapsed_steps", None)
    consec = getattr(unwrapped, "consecutive_grasp", None)
    return EnvSnapshot(
        sim_state=sim_state,
        scene_pack=scene_pack,
        controller_states=ctrl_states,
        elapsed_steps=int(elapsed) if elapsed is not None else None,
        consecutive_grasp=int(consec) if consec is not None else None,
        joint_drives=joint_drives,
    )


def restore_snapshot(env: Any, snap: EnvSnapshot, dist: DisturbanceSpec | None = None) -> None:
    """Restore full simulator + controller state (and re-apply physics material/damping if provided)."""
    unwrapped = getattr(env, "unwrapped", env)
    scene = getattr(unwrapped, "_scene", None)
    if snap.scene_pack is not None and scene is not None and hasattr(scene, "unpack"):
        scene.unpack(snap.scene_pack)
    unwrapped.set_state(snap.sim_state.copy())

    agent = getattr(unwrapped, "agent", None)
    robot = getattr(agent, "robot", None) if agent is not None else None
    if robot is not None:
        if snap.joint_drives and hasattr(robot, "get_active_joints"):
            for joint, (dt, dvt) in zip(robot.get_active_joints(), snap.joint_drives, strict=False):
                if hasattr(joint, "set_drive_target"):
                    joint.set_drive_target(float(dt))
                if hasattr(joint, "set_drive_velocity_target"):
                    joint.set_drive_velocity_target(float(dvt))
        if hasattr(robot, "set_qf") and hasattr(robot, "dof"):
            robot.set_qf(np.zeros(int(robot.dof), dtype=np.float32))

    for name, sub in _iter_subcontrollers(unwrapped):
        saved = snap.controller_states.get(name)
        if not saved:
            continue
        for attr, val in saved.items():
            cur = getattr(sub, attr, None)
            setattr(sub, attr, _restore_val(val, cur))
        last_tgt = getattr(sub, "_last_drive_qpos_targets", None)
        if last_tgt is not None and hasattr(sub, "set_drive_targets"):
            sub.set_drive_targets(np.asarray(last_tgt, dtype=np.float64).copy())

    if snap.elapsed_steps is not None and hasattr(env, "_elapsed_steps"):
        env._elapsed_steps = int(snap.elapsed_steps)
    if snap.consecutive_grasp is not None and hasattr(unwrapped, "consecutive_grasp"):
        unwrapped.consecutive_grasp = int(snap.consecutive_grasp)
    if dist is not None:
        apply_physics_disturbance(env, dist)
    if scene is not None and hasattr(scene, "update_render"):
        scene.update_render()


def extract_physical_state(env: Any, obs: Any) -> tuple[np.ndarray, bool]:
    """Extract 17-D base-frame physical state vector and robot-object contact flag."""
    unwrapped = getattr(env, "unwrapped", env)
    ee_pose = np.asarray(obs.robot.ee_pose, dtype=np.float64).reshape(7)
    finger = float(obs.robot.finger_mean)

    # Object pose in robot base frame (consistent with ee_pose).
    obj_xyz = np.zeros(3, dtype=np.float64)
    obj_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    obj = getattr(unwrapped, "episode_source_obj", None)
    if obs.sim_truth is not None and obs.sim_truth.grasp_object is not None:
        obj_xyz = np.asarray(obs.sim_truth.grasp_object["center3"], dtype=np.float64).reshape(3)
    if obj is not None:
        obj_quat = np.asarray(obj.pose.q, dtype=np.float64).reshape(4)
        if np.allclose(obj_xyz, 0.0):
            obj_xyz = np.asarray(obj.pose.p, dtype=np.float64).reshape(3)

    ee_to_obj = float(np.linalg.norm(ee_pose[:3] - obj_xyz))
    is_grasped = 0.0
    agent = getattr(unwrapped, "agent", None)
    if agent is not None and obj is not None and hasattr(agent, "check_grasp"):
        try:
            is_grasped = 1.0 if bool(agent.check_grasp(obj)) else 0.0
        except Exception:
            is_grasped = 0.0

    # Check live impulse contact between any robot link and the manipulated source object.
    in_contact = False
    scene = getattr(unwrapped, "_scene", None)
    if scene is not None and obj is not None and hasattr(scene, "get_contacts"):
        robot_ids = set(int(i) for i in obs.robot.robot_link_ids)
        src_id = int(obj.id)
        for c in scene.get_contacts():
            ids = {int(c.actor0.id), int(c.actor1.id)}
            if src_id in ids and (ids & robot_ids):
                if any(float(np.linalg.norm(p.impulse)) > 1e-6 for p in c.points):
                    in_contact = True
                    break

    vec = np.concatenate(
        [
            ee_pose[:3],
            ee_pose[3:7],
            np.array([finger], dtype=np.float64),
            obj_xyz,
            obj_quat,
            np.array([ee_to_obj, is_grasped], dtype=np.float64),
        ]
    ).astype(np.float32)
    return vec, in_contact


def _canonicalize_state_quats(state: np.ndarray) -> np.ndarray:
    """Canonicalize quaternion hemisphere signs (ee_quat [3:7], obj_quat [11:15]) so q and -q compare identically."""
    out = np.asarray(state, dtype=np.float64).copy()
    for start in (3, 11):
        q = out[start : start + 4]
        idx = int(np.argmax(np.abs(q)))
        if q[idx] < 0.0:
            out[start : start + 4] = -q
    return out


def verify_snapshot_determinism(
    adapter: Any,
    dist: DisturbanceSpec,
    actions: np.ndarray,
    *,
    atol: float = 1e-3,
) -> float:
    """Assert that restoring `EnvSnapshot` and replaying `actions` reproduces physical readout positions within `atol`.

    Returns the max absolute error on the 6-D physical position readout (`READOUT_INDICES`: EE + object XYZ).
    """
    from vpvla.controllers.base import StepAction

    snap = capture_snapshot(adapter.env)

    def _roll() -> np.ndarray:
        last_obs = None
        for act in actions:
            a_exec = transform_action(act, dist)
            sa = StepAction(world_vector=a_exec[:3], rot_axangle=a_exec[3:6], gripper=float(a_exec[6]))
            last_obs, _, _, _ = adapter.step(sa)
        state, _ = extract_physical_state(adapter.env, last_obs)
        return state

    # Canonicalize PhysX contact solver caches identically before both rollouts (matches paired eval).
    restore_snapshot(adapter.env, snap, dist=dist)
    s1 = _canonicalize_state_quats(_roll())
    restore_snapshot(adapter.env, snap, dist=dist)
    s2 = _canonicalize_state_quats(_roll())
    restore_snapshot(adapter.env, snap, dist=dist)

    ro = np.array(READOUT_INDICES, dtype=np.int64)
    pos_err = float(np.max(np.abs(s1[ro] - s2[ro])))
    if pos_err > atol:
        full_err = float(np.max(np.abs(s1 - s2)))
        raise RuntimeError(
            f"Snapshot restoration non-deterministic: pos max |s1 - s2| = {pos_err:.6g} > {atol} "
            f"(full 17-D err = {full_err:.6g})"
        )
    return pos_err
