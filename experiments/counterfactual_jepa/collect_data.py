"""Collect unpaired factual trajectories, exact paired counterfactual test triplets,
and 1-shot hindsight planning tasks in SimplerEnv WidowX.

Runs in `SIMPLER_PYTHON` (the ManiSkill2 / SimplerEnv conda env). Uses `SimplerAdapter`
with guided manipulation trajectories (free transit, object push/slide, grasp-boundary
contact transitions, and pick-and-carry) so all four disturbance regimes genuinely excite
both smooth EE dynamics and non-smooth object/contact dynamics.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .disturbances import (
    HORIZONS,
    READOUT_INDICES,
    REGIMES,
    STATE_DIM,
    TASKS,
    DisturbanceSpec,
    apply_physics_disturbance,
    capture_snapshot,
    extract_physical_state,
    restore_snapshot,
    sample_disturbance,
    transform_action,
    verify_snapshot_determinism,
)

IMAGE_SIZE = 224
MAX_H = max(HORIZONS)


def resize_rgb(rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize HxWx3 uint8 RGB frame to (size, size, 3) uint8."""
    if rgb.shape[0] == size and rgb.shape[1] == size:
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8))
    return np.asarray(img.resize((size, size), Image.Resampling.BILINEAR), dtype=np.uint8)


def _step_towards(
    cur_pos: np.ndarray,
    target_pos: np.ndarray,
    *,
    max_step: float = 0.035,
    gripper: float = 1.0,
    rot_noise: np.ndarray | None = None,
) -> np.ndarray:
    delta = np.asarray(target_pos, dtype=np.float64) - np.asarray(cur_pos, dtype=np.float64)
    dist = float(np.linalg.norm(delta))
    if dist > max_step and dist > 1e-8:
        delta = delta * (max_step / dist)
    rot = np.zeros(3, dtype=np.float64) if rot_noise is None else np.asarray(rot_noise, dtype=np.float64)
    return np.concatenate([delta, rot, [float(gripper)]]).astype(np.float64)


def _smooth_action_chunk(
    rng: np.random.Generator,
    horizon: int,
    *,
    regime: str,
    ee_pos: np.ndarray,
    obj_pos: np.ndarray,
    gripper_init: float = 1.0,
    branch_mode: str = "random",
) -> np.ndarray:
    """Sample a smooth `horizon`-step 7-DOF action sequence tailored to excite `regime`."""
    seq = np.zeros((horizon, 7), dtype=np.float64)

    if regime == "discontinuous_contact":
        # Two qualitatively distinct manipulation intents near the contact boundary:
        # "engage" drives directly into/around the object and closes gripper;
        # "avoid" retreats or passes beside the object with open gripper.
        if branch_mode == "engage":
            to_obj = obj_pos - ee_pos
            step_vec = np.clip(to_obj / max(2.5, horizon * 0.4), -0.032, 0.032)
            lift_vec = np.array([rng.uniform(-0.015, 0.015), rng.uniform(-0.015, 0.015), rng.uniform(0.012, 0.025)])
            close_at = max(1, min(horizon - 1, int(rng.integers(1, max(2, horizon // 2 + 1)))))
            for t in range(horizon):
                if t < close_at:
                    seq[t, :3] = step_vec + rng.normal(0.0, 0.004, size=3)
                    seq[t, 6] = 1.0
                elif t == close_at:
                    seq[t, :3] = rng.normal(0.0, 0.003, size=3)
                    seq[t, 6] = -1.0
                else:
                    seq[t, :3] = lift_vec + rng.normal(0.0, 0.004, size=3)
                    seq[t, 6] = -1.0
                seq[t, 5] = float(rng.uniform(-0.08, 0.08))
            return seq
        if branch_mode == "avoid":
            # Pull away / sidestep without grasping.
            away = np.array(
                [rng.uniform(-0.028, 0.028), rng.uniform(-0.028, 0.028), rng.uniform(0.005, 0.025)],
                dtype=np.float64,
            )
            for t in range(horizon):
                seq[t, :3] = away + rng.normal(0.0, 0.004, size=3)
                seq[t, 5] = float(rng.uniform(-0.08, 0.08))
                seq[t, 6] = 1.0
            return seq

    if regime == "mass_friction":
        # Sweep horizontally through the object at table height so friction & damping govern object slide!
        to_obj_xy = obj_pos[:2] - ee_pos[:2]
        n = float(np.linalg.norm(to_obj_xy))
        if n > 0.015:
            base_dir = to_obj_xy / n
        else:
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            base_dir = np.array([np.cos(ang), np.sin(ang)])
        # Rotate slightly for counterfactual diversity while staying in a pushing corridor.
        theta = float(rng.uniform(-0.75, 0.75)) if branch_mode != "random" else float(rng.uniform(-0.4, 0.4))
        c, s = float(np.cos(theta)), float(np.sin(theta))
        rot_dir = np.array([c * base_dir[0] - s * base_dir[1], s * base_dir[0] + c * base_dir[1]])
        speed = float(rng.uniform(0.018, 0.036))
        z_err = float(np.clip((obj_pos[2] + 0.005) - ee_pos[2], -0.025, 0.015))
        for t in range(horizon):
            dz = z_err * 0.5 if t < 2 else float(rng.uniform(-0.002, 0.002))
            seq[t, :2] = rot_dir * speed + rng.normal(0.0, 0.003, size=2)
            seq[t, 2] = dz
            seq[t, 5] = float(rng.uniform(-0.05, 0.05))
            seq[t, 6] = -1.0  # closed fingers act as a sturdy pusher
        return seq

    # General smooth 3D trajectory (used for additive_ee_drift, multiplicative_gain, and free transit).
    vel = rng.uniform(-0.030, 0.030, size=3)
    # Keep EE safely above table surface when near low z.
    if ee_pos[2] < 0.08:
        vel[2] = abs(vel[2]) * 0.6 + 0.004
    elif ee_pos[2] > 0.28:
        vel[2] = -abs(vel[2]) * 0.6 - 0.004
    accel = rng.normal(0.0, 0.003, size=3)
    yaw_rate = float(rng.uniform(-0.10, 0.10))
    grip = float(gripper_init)
    for t in range(horizon):
        v_t = np.clip(vel + t * accel, -0.038, 0.038)
        seq[t, :3] = v_t + rng.normal(0.0, 0.002, size=3)
        seq[t, 5] = yaw_rate + float(rng.normal(0.0, 0.01))
        seq[t, 6] = grip
    return seq


def _exec_step(adapter: Any, action: np.ndarray, dist: DisturbanceSpec) -> Any:
    from vpvla.controllers.base import StepAction

    a_exec = transform_action(action, dist)
    sa = StepAction(world_vector=a_exec[:3], rot_axangle=a_exec[3:6], gripper=float(a_exec[6]))
    obs, _, _, _ = adapter.step(sa)
    return obs


def _prepare_anchor_state(
    adapter: Any,
    obs: Any,
    regime: str,
    rng: np.random.Generator,
    dist: DisturbanceSpec,
) -> Any:
    """Move the robot from episode reset into an informative anchor state `s_t` for `regime`."""
    obj_xyz = (
        np.asarray(obs.sim_truth.grasp_object["center3"], dtype=np.float64)
        if (obs.sim_truth is not None and obs.sim_truth.grasp_object is not None)
        else np.array([0.28, 0.0, 0.05], dtype=np.float64)
    )

    if regime in ("discontinuous_contact", "mass_friction"):
        # Position EE right next to / just above the object so subsequent steps immediately interact.
        if regime == "mass_friction":
            ang = float(rng.uniform(0.0, 2.0 * np.pi))
            offset = np.array([0.045 * np.cos(ang), 0.045 * np.sin(ang), 0.012], dtype=np.float64)
            grip = -1.0
        else:
            offset = np.array(
                [rng.uniform(-0.025, 0.025), rng.uniform(-0.025, 0.025), rng.uniform(0.015, 0.045)],
                dtype=np.float64,
            )
            grip = 1.0
        target = obj_xyz + offset
        target[2] = max(target[2], 0.03)
        n_approach = int(rng.integers(6, 13))
        for _ in range(n_approach):
            act = _step_towards(obs.robot.ee_pose[:3], target, max_step=0.038, gripper=grip)
            obs = _exec_step(adapter, act, dist)
            if float(np.linalg.norm(obs.robot.ee_pose[:3] - target)) < 0.015:
                break
        return obs

    # Smooth free-space / workspace approach for additive_ee_drift and multiplicative_gain.
    n_warmup = int(rng.integers(3, 10))
    waypoint = obj_xyz + np.array(
        [rng.uniform(-0.08, 0.08), rng.uniform(-0.08, 0.08), rng.uniform(0.06, 0.16)],
        dtype=np.float64,
    )
    waypoint[2] = float(np.clip(waypoint[2], 0.09, 0.25))
    grip = 1.0 if rng.random() < 0.7 else -1.0
    for _ in range(n_warmup):
        act = _step_towards(obs.robot.ee_pose[:3], waypoint, max_step=0.035, gripper=grip)
        obs = _exec_step(adapter, act, dist)
    return obs


def collect_factual_rollouts(
    adapters: dict[str, Any],
    *,
    episodes_per_task_regime: int,
    val_fraction: float,
    episode_steps: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Collect strictly UNPAIRED factual rollouts (zero counterfactual branching during training)."""
    rng = np.random.default_rng(seed)
    n_total = len(TASKS) * len(REGIMES) * episodes_per_task_regime

    rgbs = np.empty((n_total, episode_steps + 1, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    states = np.empty((n_total, episode_steps + 1, STATE_DIM), dtype=np.float32)
    actions = np.empty((n_total, episode_steps, 7), dtype=np.float32)
    contacts = np.empty((n_total, episode_steps + 1), dtype=np.uint8)
    task_ids = np.empty(n_total, dtype=np.int32)
    regime_ids = np.empty(n_total, dtype=np.int32)
    dist_params = np.empty((n_total, 8), dtype=np.float32)
    is_val = np.zeros(n_total, dtype=bool)

    idx = 0
    for t_idx, task_name in enumerate(TASKS):
        adapter = adapters[task_name]
        for r_idx, regime in enumerate(REGIMES):
            n_val = max(1, round(episodes_per_task_regime * val_fraction))
            for ep_local in range(episodes_per_task_regime):
                ep_id = idx
                dist = sample_disturbance(regime, rng)
                obs = adapter.reset(episode_id=ep_id, layout_seed=seed + 11, layout_per_episode=True)
                apply_physics_disturbance(adapter.env, dist)
                obs = _prepare_anchor_state(adapter, obs, regime, rng, dist)

                st0, c0 = extract_physical_state(adapter.env, obs)
                rgbs[idx, 0] = resize_rgb(obs.rgb)
                states[idx, 0] = st0
                contacts[idx, 0] = int(c0)

                # Execute continuous 40-step manipulation rollout made of 5-10 step smooth/contact segments.
                t = 0
                while t < episode_steps:
                    seg_len = min(episode_steps - t, int(rng.integers(5, 11)))
                    cur_st, _ = extract_physical_state(adapter.env, obs)
                    ee_pos = cur_st[:3].astype(np.float64)
                    obj_pos = cur_st[8:11].astype(np.float64)
                    mode = "engage" if (regime == "discontinuous_contact" and rng.random() < 0.55) else "random"
                    if regime == "discontinuous_contact" and mode != "engage":
                        mode = "avoid"
                    chunk = _smooth_action_chunk(
                        rng,
                        seg_len,
                        regime=regime,
                        ee_pos=ee_pos,
                        obj_pos=obj_pos,
                        gripper_init=1.0 if rng.random() < 0.5 else -1.0,
                        branch_mode=mode,
                    )
                    for k in range(seg_len):
                        obs = _exec_step(adapter, chunk[k], dist)
                        st, c = extract_physical_state(adapter.env, obs)
                        actions[idx, t] = chunk[k].astype(np.float32)
                        rgbs[idx, t + 1] = resize_rgb(obs.rgb)
                        states[idx, t + 1] = st
                        contacts[idx, t + 1] = int(c)
                        t += 1

                task_ids[idx] = t_idx
                regime_ids[idx] = r_idx
                dist_params[idx] = dist.to_vector()
                # Hold out the last `n_val` episodes per (task, regime) as disjoint factual validation.
                if ep_local >= episodes_per_task_regime - n_val:
                    is_val[idx] = True
                idx += 1

    return {
        "rgb": rgbs,
        "state": states,
        "actions": actions,
        "contacts": contacts,
        "task_id": task_ids,
        "regime_id": regime_ids,
        "dist_params": dist_params,
        "is_val": is_val,
    }


def collect_counterfactual_triplets(
    adapters: dict[str, Any],
    *,
    anchors_per_regime: int,
    seed: int,
) -> tuple[dict[str, np.ndarray], float]:
    """Collect exact paired counterfactual test triplets across all 4 regimes and all 4 horizons.

    From each anchor state s_t under fixed hidden disturbance u:
    1. Roll out factual action chunk a[0:MAX_H] -> save outcomes at h in HORIZONS.
    2. Restore bit-exact EnvSnapshot at s_t.
    3. Roll out counterfactual action chunk a'[0:MAX_H] -> save exact ground truth at h in HORIZONS.
    """
    rng = np.random.default_rng(seed)
    n_total = len(REGIMES) * anchors_per_regime
    n_h = len(HORIZONS)

    rgb_t = np.empty((n_total, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    rgb_obs = np.empty((n_total, n_h, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    rgb_cf = np.empty((n_total, n_h, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    state_t = np.empty((n_total, STATE_DIM), dtype=np.float32)
    state_obs = np.empty((n_total, n_h, STATE_DIM), dtype=np.float32)
    state_cf = np.empty((n_total, n_h, STATE_DIM), dtype=np.float32)

    contact_t = np.empty(n_total, dtype=np.uint8)
    contact_obs = np.empty((n_total, n_h), dtype=np.uint8)
    contact_cf = np.empty((n_total, n_h), dtype=np.uint8)

    a_fac = np.empty((n_total, MAX_H, 7), dtype=np.float32)
    a_cf = np.empty((n_total, MAX_H, 7), dtype=np.float32)

    task_ids = np.empty(n_total, dtype=np.int32)
    regime_ids = np.empty(n_total, dtype=np.int32)
    dist_params = np.empty((n_total, 8), dtype=np.float32)

    max_det_err = 0.0
    idx = 0
    for r_idx, regime in enumerate(REGIMES):
        for k in range(anchors_per_regime):
            t_idx = k % len(TASKS)
            adapter = adapters[TASKS[t_idx]]
            ep_id = 10_000 + idx  # strictly disjoint from factual train/val episode IDs
            dist = sample_disturbance(regime, rng)
            obs = adapter.reset(episode_id=ep_id, layout_seed=seed + 101, layout_per_episode=True)
            apply_physics_disturbance(adapter.env, dist)
            obs = _prepare_anchor_state(adapter, obs, regime, rng, dist)

            st0, c0 = extract_physical_state(adapter.env, obs)
            ee_pos = st0[:3].astype(np.float64)
            obj_pos = st0[8:11].astype(np.float64)

            if regime == "discontinuous_contact":
                # Deliberately pair one contact-engaging and one contact-avoiding branch (random order)
                # so the counterfactual crosses the contact discontinuity!
                if rng.random() < 0.5:
                    m_fac, m_cf = "engage", "avoid"
                else:
                    m_fac, m_cf = "avoid", "engage"
            else:
                m_fac, m_cf = "fac", "cf"

            seq_fac = _smooth_action_chunk(rng, MAX_H, regime=regime, ee_pos=ee_pos, obj_pos=obj_pos, branch_mode=m_fac)
            seq_cf = _smooth_action_chunk(rng, MAX_H, regime=regime, ee_pos=ee_pos, obj_pos=obj_pos, branch_mode=m_cf)

            # Bit-exact determinism verification on first 2 anchors of each regime.
            if k < 2:
                err = verify_snapshot_determinism(adapter, dist, seq_fac[:3])
                max_det_err = max(max_det_err, err)

            snap = capture_snapshot(adapter.env)
            rgb_t[idx] = resize_rgb(obs.rgb)
            state_t[idx] = st0
            contact_t[idx] = int(c0)
            a_fac[idx] = seq_fac.astype(np.float32)
            a_cf[idx] = seq_cf.astype(np.float32)

            # Factual rollout under hidden disturbance u (canonicalized via restore_snapshot to match cf branch)
            restore_snapshot(adapter.env, snap, dist=dist)
            cur_obs = obs
            for step_i in range(1, MAX_H + 1):
                cur_obs = _exec_step(adapter, seq_fac[step_i - 1], dist)
                if step_i in HORIZONS:
                    h_i = HORIZONS.index(step_i)
                    st, c = extract_physical_state(adapter.env, cur_obs)
                    rgb_obs[idx, h_i] = resize_rgb(cur_obs.rgb)
                    state_obs[idx, h_i] = st
                    contact_obs[idx, h_i] = int(c)

            # Exact state restoration -> Counterfactual rollout under IDENTICAL hidden disturbance u
            restore_snapshot(adapter.env, snap, dist=dist)
            cur_obs = obs
            for step_i in range(1, MAX_H + 1):
                cur_obs = _exec_step(adapter, seq_cf[step_i - 1], dist)
                if step_i in HORIZONS:
                    h_i = HORIZONS.index(step_i)
                    st, c = extract_physical_state(adapter.env, cur_obs)
                    rgb_cf[idx, h_i] = resize_rgb(cur_obs.rgb)
                    state_cf[idx, h_i] = st
                    contact_cf[idx, h_i] = int(c)

            task_ids[idx] = t_idx
            regime_ids[idx] = r_idx
            dist_params[idx] = dist.to_vector()
            idx += 1

    return (
        {
            "horizons": np.array(HORIZONS, dtype=np.int32),
            "rgb_t": rgb_t,
            "rgb_obs": rgb_obs,
            "rgb_cf": rgb_cf,
            "state_t": state_t,
            "state_obs": state_obs,
            "state_cf": state_cf,
            "contact_t": contact_t,
            "contact_obs": contact_obs,
            "contact_cf": contact_cf,
            "a_fac": a_fac,
            "a_cf": a_cf,
            "task_id": task_ids,
            "regime_id": regime_ids,
            "dist_params": dist_params,
        },
        max_det_err,
    )


def collect_hindsight_planning_tasks(
    adapters: dict[str, Any],
    *,
    tasks_per_regime: int,
    horizon: int,
    num_candidates: int,
    seed: int,
) -> dict[str, np.ndarray]:
    """Collect 1-shot hindsight planning benchmark tasks with exact SAPIEN evaluation of all K candidates.

    Protocol (matching arXiv:2611.24778):
    - From anchor state s_t under hidden disturbance u, generate K diverse candidate action chunks.
    - Roll out all K candidates under the hidden disturbance u -> ground-truth outcomes y_cand[k].
    - Pick one candidate k_goal as an achievable goal (saving state_goal & rgb_goal).
    - Also roll out the candidates under NOMINAL (undisturbed) physics to identify k_nom = the action
      an ideal nominal model would choose for Attempt 0!
    - Attempt 0 executes a_nom under the real disturbed physics -> observes state_obs & rgb_obs.
    - Downstream evaluator scores all K candidates in 1-shot hindsight (factual baseline vs residual reuse
      vs failure-gated hybrid vs oracle) using the exact pre-evaluated ground-truth cand_states!
    """
    rng = np.random.default_rng(seed)
    n_total = len(REGIMES) * tasks_per_regime

    rgb_t = np.empty((n_total, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    rgb_obs = np.empty((n_total, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    rgb_goal = np.empty((n_total, IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)

    state_t = np.empty((n_total, STATE_DIM), dtype=np.float32)
    state_obs = np.empty((n_total, STATE_DIM), dtype=np.float32)
    state_goal = np.empty((n_total, STATE_DIM), dtype=np.float32)

    cand_actions = np.empty((n_total, num_candidates, horizon, 7), dtype=np.float32)
    cand_states = np.empty((n_total, num_candidates, STATE_DIM), dtype=np.float32)
    cand_contacts = np.empty((n_total, num_candidates), dtype=np.uint8)
    nom_idx = np.empty(n_total, dtype=np.int32)
    goal_idx = np.empty(n_total, dtype=np.int32)

    task_ids = np.empty(n_total, dtype=np.int32)
    regime_ids = np.empty(n_total, dtype=np.int32)
    dist_params = np.empty((n_total, 8), dtype=np.float32)

    nominal_dist = DisturbanceSpec.nominal("nominal")
    idx = 0
    for r_idx, regime in enumerate(REGIMES):
        for k_task in range(tasks_per_regime):
            t_idx = k_task % len(TASKS)
            adapter = adapters[TASKS[t_idx]]
            ep_id = 30_000 + idx
            dist = sample_disturbance(regime, rng)
            obs = adapter.reset(episode_id=ep_id, layout_seed=seed + 303, layout_per_episode=True)
            apply_physics_disturbance(adapter.env, dist)
            obs = _prepare_anchor_state(adapter, obs, regime, rng, dist)

            st0, _ = extract_physical_state(adapter.env, obs)
            ee_pos = st0[:3].astype(np.float64)
            obj_pos = st0[8:11].astype(np.float64)
            snap = capture_snapshot(adapter.env)

            # Build K diverse candidate action chunks.
            cands = np.zeros((num_candidates, horizon, 7), dtype=np.float64)
            for c_i in range(num_candidates):
                if regime == "discontinuous_contact":
                    bmode = "engage" if (c_i % 2 == 0) else "avoid"
                else:
                    bmode = "cf"
                cands[c_i] = _smooth_action_chunk(
                    rng, horizon, regime=regime, ee_pos=ee_pos, obj_pos=obj_pos, branch_mode=bmode
                )

            # Evaluate all K candidates under true hidden disturbance u AND nominal physics.
            dist_outcomes = np.zeros((num_candidates, STATE_DIM), dtype=np.float32)
            nom_outcomes = np.zeros((num_candidates, STATE_DIM), dtype=np.float32)
            dist_contacts = np.zeros(num_candidates, dtype=np.uint8)
            dist_rgbs: list[np.ndarray] = []

            for c_i in range(num_candidates):
                restore_snapshot(adapter.env, snap, dist=dist)
                cur = obs
                for step_i in range(horizon):
                    cur = _exec_step(adapter, cands[c_i, step_i], dist)
                st_d, ct_d = extract_physical_state(adapter.env, cur)
                dist_outcomes[c_i] = st_d
                dist_contacts[c_i] = int(ct_d)
                dist_rgbs.append(resize_rgb(cur.rgb))

                restore_snapshot(adapter.env, snap, dist=nominal_dist)
                cur = obs
                for step_i in range(horizon):
                    cur = _exec_step(adapter, cands[c_i, step_i], nominal_dist)
                st_n, _ = extract_physical_state(adapter.env, cur)
                nom_outcomes[c_i] = st_n

            # Choose an unbiased achievable goal candidate whose nominal attempt fails under disturbance u
            # (avoids cherry-picking extreme worst-case outliers while guaranteeing non-trivial recovery tasks).
            ro = np.array(READOUT_INDICES, dtype=np.int64)
            pairs: list[tuple[float, int, int]] = []
            for g_i in range(num_candidates):
                y_g = dist_outcomes[g_i, ro]
                nom_dists = np.linalg.norm(nom_outcomes[:, ro] - y_g[None, :], axis=1)
                n_i = int(np.argmin(nom_dists))
                real_err = float(np.linalg.norm(dist_outcomes[n_i, ro] - y_g))
                pairs.append((real_err, g_i, n_i))
            failing_pairs = [p for p in pairs if p[0] > 0.025]
            if failing_pairs:
                _, chosen_goal, chosen_nom = failing_pairs[int(rng.integers(0, len(failing_pairs)))]
            else:
                pairs.sort(key=lambda item: item[0])
                _, chosen_goal, chosen_nom = pairs[len(pairs) * 3 // 4]

            # Restore snapshot cleanly before next episode.
            restore_snapshot(adapter.env, snap, dist=nominal_dist)

            rgb_t[idx] = resize_rgb(obs.rgb)
            rgb_obs[idx] = dist_rgbs[chosen_nom]
            rgb_goal[idx] = dist_rgbs[chosen_goal]
            state_t[idx] = st0
            state_obs[idx] = dist_outcomes[chosen_nom]
            state_goal[idx] = dist_outcomes[chosen_goal]
            cand_actions[idx] = cands.astype(np.float32)
            cand_states[idx] = dist_outcomes
            cand_contacts[idx] = dist_contacts
            nom_idx[idx] = chosen_nom
            goal_idx[idx] = chosen_goal
            task_ids[idx] = t_idx
            regime_ids[idx] = r_idx
            dist_params[idx] = dist.to_vector()
            idx += 1

    return {
        "horizon": np.int32(horizon),
        "rgb_t": rgb_t,
        "rgb_obs": rgb_obs,
        "rgb_goal": rgb_goal,
        "state_t": state_t,
        "state_obs": state_obs,
        "state_goal": state_goal,
        "cand_actions": cand_actions,
        "cand_states": cand_states,
        "cand_contacts": cand_contacts,
        "nom_idx": nom_idx,
        "goal_idx": goal_idx,
        "task_id": task_ids,
        "regime_id": regime_ids,
        "dist_params": dist_params,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Collect SimplerEnv counterfactual JEPA stress-test dataset.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for .npz datasets.")
    parser.add_argument(
        "--simplerenv-path",
        type=Path,
        default=Path(os.environ.get("SIMPLERENV_PATH", "/data2/noah/sim/SimplerEnv")),
        help="Path to SimplerEnv repo.",
    )
    parser.add_argument(
        "--factual-eps-per-cell",
        type=int,
        default=10,
        help="Factual episodes per (task, regime) cell (default 10 -> 120 eps x 30 windows = 3600 transitions).",
    )
    parser.add_argument("--factual-steps", type=int, default=40, help="Steps per factual rollout episode.")
    parser.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of factual episodes held for val.")
    parser.add_argument("--test-anchors-per-regime", type=int, default=200, help="Paired test anchors per regime.")
    parser.add_argument("--hindsight-tasks-per-regime", type=int, default=50, help="Hindsight planning tasks/regime.")
    parser.add_argument("--hindsight-horizon", type=int, default=5, help="Action-chunk horizon for hindsight planning.")
    parser.add_argument("--hindsight-candidates", type=int, default=24, help="Candidate actions per hindsight task.")
    parser.add_argument("--seed", type=int, default=2026, help="Master random seed.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing stage .npz outputs instead of resuming.",
    )
    args = parser.parse_args(argv)

    from vpvla.sim.adapter import SimplerAdapter, ensure_headless_env

    ensure_headless_env()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    print(f"[collect_data] Initializing SimplerAdapter for {len(TASKS)} WidowX tasks...", flush=True)
    adapters = {
        task: SimplerAdapter(task, args.simplerenv_path, max_episode_steps=max(120, args.factual_steps + 40))
        for task in TASKS
    }

    try:
        n_cells = len(TASKS) * len(REGIMES)
        expected_factual_eps = args.factual_eps_per_cell * n_cells
        factual_path = args.out_dir / "factual_rollouts.npz"
        n_factual_eps = -1
        n_tr = 0
        n_va = 0
        if not args.force and factual_path.is_file():
            with np.load(factual_path) as existing:
                if (
                    existing["rgb"].shape[0] == expected_factual_eps
                    and existing["rgb"].shape[1] == args.factual_steps + 1
                ):
                    n_factual_eps = int(existing["rgb"].shape[0])
                    n_tr = int((~existing["is_val"]).sum())
                    n_va = int(existing["is_val"].sum())
                    print(
                        f"[collect_data] 1/3 Reusing existing factual_rollouts.npz: {n_factual_eps} eps "
                        f"(train={n_tr}, val={n_va})",
                        flush=True,
                    )

        if n_factual_eps < 0:
            print(
                f"[collect_data] 1/3 Collecting unpaired factual rollouts "
                f"({args.factual_eps_per_cell} eps/cell x {n_cells} cells x {args.factual_steps} steps)...",
                flush=True,
            )
            t1 = time.perf_counter()
            factual = collect_factual_rollouts(
                adapters,
                episodes_per_task_regime=args.factual_eps_per_cell,
                val_fraction=args.val_fraction,
                episode_steps=args.factual_steps,
                seed=args.seed,
            )
            np.savez(factual_path, **factual)
            n_factual_eps = int(factual["rgb"].shape[0])
            n_tr = int((~factual["is_val"]).sum())
            n_va = int(factual["is_val"].sum())
            print(
                f"[collect_data] Saved factual_rollouts.npz: {n_factual_eps} eps "
                f"(train={n_tr}, val={n_va}) in {time.perf_counter() - t1:.1f}s",
                flush=True,
            )

        cf_path = args.out_dir / "counterfactual_test.npz"
        expected_cf_anchors = args.test_anchors_per_regime * len(REGIMES)
        max_det_err = 0.0
        reuse_cf = False
        if not args.force and cf_path.is_file():
            with np.load(cf_path) as existing_cf:
                if existing_cf["rgb_t"].shape[0] == expected_cf_anchors:
                    reuse_cf = True
                    print(
                        f"[collect_data] 2/3 Reusing existing counterfactual_test.npz ({expected_cf_anchors} anchors)",
                        flush=True,
                    )

        if not reuse_cf:
            print(
                f"[collect_data] 2/3 Collecting exact paired counterfactual test triplets "
                f"({args.test_anchors_per_regime} anchors/regime x {len(REGIMES)} regimes "
                f"x {len(HORIZONS)} horizons)...",
                flush=True,
            )
            t2 = time.perf_counter()
            cf_test, max_det_err = collect_counterfactual_triplets(
                adapters,
                anchors_per_regime=args.test_anchors_per_regime,
                seed=args.seed + 1000,
            )
            np.savez(cf_path, **cf_test)
            print(
                f"[collect_data] Saved counterfactual_test.npz: {cf_test['rgb_t'].shape[0]} anchors "
                f"(snapshot pos max_det_err={max_det_err:.2e}) in {time.perf_counter() - t2:.1f}s",
                flush=True,
            )

        print(
            f"[collect_data] 3/3 Collecting 1-shot hindsight planning tasks "
            f"({args.hindsight_tasks_per_regime} tasks/regime x {args.hindsight_candidates} cands, "
            f"h={args.hindsight_horizon})...",
            flush=True,
        )
        t3 = time.perf_counter()
        hindsight = collect_hindsight_planning_tasks(
            adapters,
            tasks_per_regime=args.hindsight_tasks_per_regime,
            horizon=args.hindsight_horizon,
            num_candidates=args.hindsight_candidates,
            seed=args.seed + 2000,
        )
        np.savez(args.out_dir / "hindsight_planning.npz", **hindsight)
        print(
            f"[collect_data] Saved hindsight_planning.npz: {hindsight['rgb_t'].shape[0]} tasks "
            f"in {time.perf_counter() - t3:.1f}s",
            flush=True,
        )
    finally:
        for ad in adapters.values():
            ad.close()

    meta = {
        "tasks": list(TASKS),
        "regimes": list(REGIMES),
        "horizons": list(HORIZONS),
        "image_size": IMAGE_SIZE,
        "state_dim": STATE_DIM,
        "readout_indices": list(READOUT_INDICES),
        "factual_episodes": n_factual_eps,
        "factual_train_episodes": n_tr,
        "factual_val_episodes": n_va,
        "factual_steps": args.factual_steps,
        "test_anchors_per_regime": args.test_anchors_per_regime,
        "hindsight_tasks_per_regime": args.hindsight_tasks_per_regime,
        "hindsight_horizon": args.hindsight_horizon,
        "hindsight_candidates": args.hindsight_candidates,
        "snapshot_max_det_err": max_det_err,
        "seed": args.seed,
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "dataset_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[collect_data] ALL DONE in {meta['wall_seconds']:.1f}s -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
