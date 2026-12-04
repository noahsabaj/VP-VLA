"""Unit and synthetic-physics verification tests for the arXiv:2611.24778 counterfactual JEPA stress-test."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from experiments.counterfactual_jepa.disturbances import (
    HORIZONS,
    READOUT_INDICES,
    REGIMES,
    STATE_DIM,
    DisturbanceSpec,
    apply_physics_disturbance,
    capture_snapshot,
    restore_snapshot,
    sample_disturbance,
    transform_action,
    verify_snapshot_determinism,
)
from experiments.counterfactual_jepa.jepa_models import (
    RidgeReadout,
    auprc_score,
    auroc_score,
    delta_r2_score,
    r2_score,
)
from experiments.counterfactual_jepa.plot_results import plot_summary
from experiments.counterfactual_jepa.run_eval import run_benchmark

# ---------------------------------------------------------------------------
# 1. Disturbance sampling & action transform tests
# ---------------------------------------------------------------------------


def test_sample_and_transform_all_regimes() -> None:
    rng = np.random.default_rng(123)
    base_act = np.array([0.02, -0.01, 0.015, 0.0, 0.0, 0.05, -1.0], dtype=np.float64)

    for reg in REGIMES:
        d = sample_disturbance(reg, rng)
        assert d.regime == reg
        assert d.to_vector().shape == (8,)
        out = transform_action(base_act, d)
        assert out.shape == (7,)
        assert out[6] == pytest.approx(-1.0)
        assert np.all(np.abs(out[:3]) <= 0.08 + 1e-12)
        assert np.all(np.abs(out[3:6]) <= 0.45 + 1e-12)

    # Additive EE drift shifts translation linearly without scaling rotation.
    d_add = DisturbanceSpec(regime="additive_ee_drift", ee_drift=np.array([0.01, -0.01, 0.005]))
    out_add = transform_action(base_act, d_add)
    np.testing.assert_allclose(out_add[:3], base_act[:3] + d_add.ee_drift)
    np.testing.assert_allclose(out_add[3:6], base_act[3:6])

    # Multiplicative gain scales translation and rotation uniformly.
    d_gain = DisturbanceSpec(regime="multiplicative_gain", gain_scale=1.5)
    out_gain = transform_action(base_act, d_gain)
    np.testing.assert_allclose(out_gain[:6], 1.5 * base_act[:6])

    with pytest.raises(ValueError, match="Unknown disturbance regime"):
        sample_disturbance("nonexistent_regime", rng)


# ---------------------------------------------------------------------------
# 2. Bit-exact EnvSnapshot capture/restore & determinism verification
# ---------------------------------------------------------------------------


@dataclass
class _FakePose:
    p: np.ndarray
    q: np.ndarray


class _FakeSubCtrl:
    def __init__(self) -> None:
        self._target_pose = _FakePose(np.array([0.1, 0.0, 0.2]), np.array([1.0, 0.0, 0.0, 0.0]))
        self._target_qpos = np.zeros(6, dtype=np.float64)
        self._last_drive_qpos_targets = np.zeros(6, dtype=np.float64)
        self._step = 0


class _FakeShape:
    def __init__(self) -> None:
        self.mat: tuple[float, float, float] | None = None

    def set_physical_material(self, mat: tuple[float, float, float]) -> None:
        self.mat = mat


class _FakeActor:
    def __init__(self) -> None:
        self.id = 42
        self.pose = _FakePose(np.array([0.25, 0.0, 0.05]), np.array([1.0, 0.0, 0.0, 0.0]))
        self.damping = (0.1, 0.1)
        self.shapes = [_FakeShape()]

    def set_damping(self, lin: float, ang: float) -> None:
        self.damping = (lin, ang)

    def get_collision_shapes(self) -> list[_FakeShape]:
        return self.shapes


class _FakeScene:
    def __init__(self) -> None:
        self.hidden_accumulator = 0.0
        self.render_updates = 0

    def pack(self) -> float:
        return self.hidden_accumulator

    def unpack(self, data: float) -> None:
        self.hidden_accumulator = float(data)

    def create_physical_material(self, s: float, d: float, r: float) -> tuple[float, float, float]:
        return (s, d, r)

    def get_contacts(self) -> list[Any]:
        return []

    def update_render(self) -> None:
        self.render_updates += 1


class _FakeEnv:
    def __init__(self) -> None:
        self.unwrapped = self
        self._scene = _FakeScene()
        self.episode_source_obj = _FakeActor()
        self._elapsed_steps = 5
        self.consecutive_grasp = 2
        self._state = np.array([0.1, 0.0, 0.2, 0.25, 0.0, 0.05], dtype=np.float64)
        self.arm_ctrl = _FakeSubCtrl()

        class _Agent:
            def __init__(self, ctrl: _FakeSubCtrl) -> None:
                self.controller = type("C", (), {"controllers": {"arm": ctrl}})()

            def check_grasp(self, _obj: Any) -> bool:
                return False

        self.agent = _Agent(self.arm_ctrl)

    def get_state(self) -> np.ndarray:
        return self._state.copy()

    def set_state(self, s: np.ndarray) -> None:
        self._state = s.copy()


class _FakeAdapter:
    def __init__(self) -> None:
        self.env = _FakeEnv()

    def step(self, action: Any) -> tuple[Any, bool, bool, dict[str, Any]]:
        # State depends on BOTH _target_pose and scene hidden_accumulator (verifies full restoration!).
        vec = action.to_env_vector()
        self.env.arm_ctrl._target_pose.p = self.env.arm_ctrl._target_pose.p + vec[:3]
        self.env._scene.hidden_accumulator += float(np.sum(vec[:3]))
        self.env._state[:3] = self.env.arm_ctrl._target_pose.p + 0.01 * self.env._scene.hidden_accumulator
        self.env._elapsed_steps += 1

        ee_pose = np.concatenate([self.env._state[:3], np.array([1.0, 0.0, 0.0, 0.0])])
        robot = type("R", (), {"ee_pose": ee_pose, "finger_mean": 0.03, "robot_link_ids": (1, 2)})()
        sim_truth = type("ST", (), {"grasp_object": {"center3": self.env._state[3:6]}})()
        obs = type("O", (), {"robot": robot, "sim_truth": sim_truth})()
        return obs, False, False, {}


def test_snapshot_restore_and_physics_disturbance() -> None:
    ad = _FakeAdapter()
    dist = DisturbanceSpec(regime="mass_friction", static_friction=1.8, dynamic_friction=1.5, linear_damping=4.0)
    info = apply_physics_disturbance(ad.env, dist)
    assert info["applied_shapes"] == 1
    assert ad.env.episode_source_obj.damping == (4.0, 0.1)
    assert ad.env.episode_source_obj.shapes[0].mat == (1.8, 1.5, 0.05)

    snap = capture_snapshot(ad.env)
    acts = np.array([[0.01, 0.02, -0.01, 0.0, 0.0, 0.0, 1.0], [0.02, -0.01, 0.01, 0.0, 0.0, 0.0, -1.0]])
    err = verify_snapshot_determinism(ad, dist, acts, atol=1e-6)
    assert err < 1e-10
    restore_snapshot(ad.env, snap, dist=dist)
    assert ad.env._elapsed_steps == 5
    assert ad.env.consecutive_grasp == 2
    assert ad.env._scene.render_updates >= 1


# ---------------------------------------------------------------------------
# 3. Pure NumPy metrics & Ridge linear-readout commutativity
# ---------------------------------------------------------------------------


def test_metrics_and_ridge_commutativity() -> None:
    rng = np.random.default_rng(7)
    z = rng.normal(size=(200, 32))
    w_true = rng.normal(size=(32, 6))
    y = z @ w_true + 0.01 * rng.normal(size=(200, 6))
    ro = RidgeReadout.fit(z[:150], y[:150], z[150:], y[150:])
    assert ro.val_r2 > 0.99

    # Linearity: g_phi(z_obs + f(z_t, a') - f(z_t, a)) == g_phi(z_obs) + g_phi(f(z_t, a')) - g_phi(f(z_t, a))
    z_obs = rng.normal(size=(10, 32))
    f_a = rng.normal(size=(10, 32))
    f_ap = rng.normal(size=(10, 32))
    lhs = ro.predict(z_obs + f_ap - f_a)
    rhs = ro.predict(z_obs) + ro.predict(f_ap) - ro.predict(f_a)
    np.testing.assert_allclose(lhs, rhs, atol=1e-5)

    assert r2_score(y[150:], ro.predict(z[150:])) > 0.99
    assert delta_r2_score(np.zeros_like(y[150:]), y[150:], ro.predict(z[150:])) > 0.99
    assert auroc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert auprc_score(np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert auroc_score(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3])) == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# 4. End-to-end synthetic-physics verification of arXiv:2611.24778 theorems
# ---------------------------------------------------------------------------


def _sim_synthetic_step(state: np.ndarray, action: np.ndarray, regime: str, dist: DisturbanceSpec) -> np.ndarray:
    """Fast 17-D synthetic physics capturing all 4 regimes faithfully for end-to-end verification."""
    s = state.copy().astype(np.float64)
    a = np.asarray(action, dtype=np.float64)
    ee = s[:3]
    obj = s[8:11]

    if regime == "additive_ee_drift":
        ee_next = ee + a[:3] + dist.ee_drift
        obj_next = obj.copy()
        finger = 0.035 if a[6] > 0 else 0.015
    elif regime == "mass_friction":
        ee_next = ee + a[:3]
        # Object slide depends nonlinearly on hidden friction & damping.
        mobility = 1.0 / (1.0 + 0.5 * dist.static_friction + 0.25 * dist.linear_damping)
        obj_next = obj + mobility * a[:3] * 0.8
        finger = 0.015
    elif regime == "discontinuous_contact":
        ee_next = ee + a[:3] + dist.ee_drift
        # Hard contact discontinuity when gripper closes (a[6] < 0) within 4 cm of object!
        near = float(np.linalg.norm(ee_next - obj)) < 0.06
        if a[6] < 0 and near:
            obj_next = obj + 1.4 * a[:3] + np.array([0.0, 0.0, 0.025])
            finger = 0.022
        else:
            obj_next = obj.copy()
            finger = 0.036 if a[6] > 0 else 0.010
    elif regime == "multiplicative_gain":
        # Exact theorem failure mode #3: multiplicative actuator gain scaling alpha * a!
        ee_next = ee + dist.gain_scale * a[:3]
        obj_next = obj.copy()
        finger = 0.035 if a[6] > 0 else 0.015
    else:
        raise ValueError(regime)

    s[:3] = ee_next
    s[7] = finger
    s[8:11] = obj_next
    s[15] = float(np.linalg.norm(ee_next - obj_next))
    s[16] = 1.0 if (a[6] < 0 and s[15] < 0.04) else 0.0
    return s.astype(np.float32)


def _roll_synth(s0: np.ndarray, actions: np.ndarray, regime: str, dist: DisturbanceSpec) -> np.ndarray:
    traj = np.empty((len(actions) + 1, STATE_DIM), dtype=np.float32)
    traj[0] = s0
    cur = s0.copy()
    for t in range(len(actions)):
        cur = _sim_synthetic_step(cur, actions[t], regime, dist)
        traj[t + 1] = cur
    return traj


def test_end_to_end_synthetic_benchmark_and_plotting(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic unpaired factual rollouts (40 episodes x 16 steps).
    n_ep, t_steps = 48, 16
    f_states = np.zeros((n_ep, t_steps + 1, STATE_DIM), dtype=np.float32)
    f_actions = np.zeros((n_ep, t_steps, 7), dtype=np.float32)
    f_is_val = np.zeros(n_ep, dtype=bool)
    f_reg = np.zeros(n_ep, dtype=np.int32)

    for i in range(n_ep):
        r_id = i % len(REGIMES)
        reg = REGIMES[r_id]
        dist = sample_disturbance(reg, rng)
        s0 = np.zeros(STATE_DIM, dtype=np.float32)
        s0[:3] = rng.uniform([0.2, -0.1, 0.08], [0.35, 0.1, 0.18])
        s0[3] = 1.0
        s0[7] = 0.035
        s0[8:11] = s0[:3] + rng.uniform(-0.025, 0.025, size=3)
        s0[11] = 1.0
        acts = np.zeros((t_steps, 7), dtype=np.float32)
        acts[:, :3] = rng.uniform(-0.025, 0.025, size=(t_steps, 3))
        acts[:, 6] = rng.choice([-1.0, 1.0], size=t_steps)
        f_states[i] = _roll_synth(s0, acts, reg, dist)
        f_actions[i] = acts
        f_reg[i] = r_id
        if i % 12 >= 10:
            f_is_val[i] = True

    # Tiny dummy RGB arrays (only used when running visual backbones; state_oracle skips encoding).
    np.savez(
        data_dir / "factual_rollouts.npz",
        rgb=np.zeros((n_ep, t_steps + 1, 8, 8, 3), dtype=np.uint8),
        state=f_states,
        actions=f_actions,
        contacts=np.zeros((n_ep, t_steps + 1), dtype=np.uint8),
        task_id=np.zeros(n_ep, dtype=np.int32),
        regime_id=f_reg,
        dist_params=np.zeros((n_ep, 8), dtype=np.float32),
        is_val=f_is_val,
    )

    # 2. Synthetic paired counterfactual test triplets (40 anchors/regime x 4 regimes x 4 horizons).
    n_per_reg = 40
    n_cf = len(REGIMES) * n_per_reg
    max_h = max(HORIZONS)
    state_t = np.zeros((n_cf, STATE_DIM), dtype=np.float32)
    state_obs = np.zeros((n_cf, len(HORIZONS), STATE_DIM), dtype=np.float32)
    state_cf = np.zeros((n_cf, len(HORIZONS), STATE_DIM), dtype=np.float32)
    a_fac = np.zeros((n_cf, max_h, 7), dtype=np.float32)
    a_cf = np.zeros((n_cf, max_h, 7), dtype=np.float32)
    cf_reg = np.zeros(n_cf, dtype=np.int32)

    idx = 0
    for r_id, reg in enumerate(REGIMES):
        for _ in range(n_per_reg):
            dist = sample_disturbance(reg, rng)
            s0 = np.zeros(STATE_DIM, dtype=np.float32)
            s0[:3] = rng.uniform([0.2, -0.1, 0.08], [0.35, 0.1, 0.18])
            s0[3] = 1.0
            s0[7] = 0.035
            s0[8:11] = s0[:3] + rng.uniform(-0.02, 0.02, size=3)
            s0[11] = 1.0

            af = np.zeros((max_h, 7), dtype=np.float32)
            ac = np.zeros((max_h, 7), dtype=np.float32)
            af[:, :3] = rng.uniform(-0.025, 0.025, size=(max_h, 3))
            ac[:, :3] = rng.uniform(-0.025, 0.025, size=(max_h, 3))
            if reg == "discontinuous_contact":
                af[:, 6] = -1.0
                ac[:, 6] = 1.0
            else:
                af[:, 6] = 1.0
                ac[:, 6] = 1.0

            tr_f = _roll_synth(s0, af, reg, dist)
            tr_c = _roll_synth(s0, ac, reg, dist)
            state_t[idx] = s0
            a_fac[idx] = af
            a_cf[idx] = ac
            cf_reg[idx] = r_id
            for h_i, h in enumerate(HORIZONS):
                state_obs[idx, h_i] = tr_f[h]
                state_cf[idx, h_i] = tr_c[h]
            idx += 1

    np.savez(
        data_dir / "counterfactual_test.npz",
        horizons=np.array(HORIZONS, dtype=np.int32),
        rgb_t=np.zeros((n_cf, 8, 8, 3), dtype=np.uint8),
        rgb_obs=np.zeros((n_cf, len(HORIZONS), 8, 8, 3), dtype=np.uint8),
        rgb_cf=np.zeros((n_cf, len(HORIZONS), 8, 8, 3), dtype=np.uint8),
        state_t=state_t,
        state_obs=state_obs,
        state_cf=state_cf,
        contact_t=np.zeros(n_cf, dtype=np.uint8),
        contact_obs=np.zeros((n_cf, len(HORIZONS)), dtype=np.uint8),
        contact_cf=np.zeros((n_cf, len(HORIZONS)), dtype=np.uint8),
        a_fac=a_fac,
        a_cf=a_cf,
        task_id=np.zeros(n_cf, dtype=np.int32),
        regime_id=cf_reg,
        dist_params=np.zeros((n_cf, 8), dtype=np.float32),
    )

    # 3. Synthetic 1-shot hindsight planning tasks (16 tasks/regime, h=5, K=16 candidates).
    n_hs_reg, hs_h, n_cand = 16, 5, 16
    n_hs = len(REGIMES) * n_hs_reg
    hs_st = np.zeros((n_hs, STATE_DIM), dtype=np.float32)
    hs_obs = np.zeros((n_hs, STATE_DIM), dtype=np.float32)
    hs_goal = np.zeros((n_hs, STATE_DIM), dtype=np.float32)
    hs_cact = np.zeros((n_hs, n_cand, hs_h, 7), dtype=np.float32)
    hs_cst = np.zeros((n_hs, n_cand, STATE_DIM), dtype=np.float32)
    hs_nom = np.zeros(n_hs, dtype=np.int32)
    hs_gidx = np.zeros(n_hs, dtype=np.int32)
    hs_reg = np.zeros(n_hs, dtype=np.int32)
    ro = np.array(READOUT_INDICES, dtype=np.int64)
    nom_dist = DisturbanceSpec.nominal()

    idx = 0
    for r_id, reg in enumerate(REGIMES):
        for _ in range(n_hs_reg):
            dist = sample_disturbance(reg, rng)
            s0 = np.zeros(STATE_DIM, dtype=np.float32)
            s0[:3] = rng.uniform([0.2, -0.1, 0.08], [0.35, 0.1, 0.18])
            s0[3] = 1.0
            s0[7] = 0.035
            s0[8:11] = s0[:3] + rng.uniform(-0.02, 0.02, size=3)
            s0[11] = 1.0

            cands = np.zeros((n_cand, hs_h, 7), dtype=np.float32)
            d_out = np.zeros((n_cand, STATE_DIM), dtype=np.float32)
            n_out = np.zeros((n_cand, STATE_DIM), dtype=np.float32)
            for c_i in range(n_cand):
                cands[c_i, :, :3] = rng.uniform(-0.025, 0.025, size=(1, 3))
                cands[c_i, :, 6] = -1.0 if (reg == "discontinuous_contact" and c_i % 2 == 0) else 1.0
                d_out[c_i] = _roll_synth(s0, cands[c_i], reg, dist)[-1]
                n_out[c_i] = _roll_synth(s0, cands[c_i], reg, nom_dist)[-1]

            g_i = int(rng.integers(0, n_cand))
            n_i = int(np.argmin(np.linalg.norm(n_out[:, ro] - d_out[g_i, ro][None, :], axis=1)))
            hs_st[idx] = s0
            hs_obs[idx] = d_out[n_i]
            hs_goal[idx] = d_out[g_i]
            hs_cact[idx] = cands
            hs_cst[idx] = d_out
            hs_nom[idx] = n_i
            hs_gidx[idx] = g_i
            hs_reg[idx] = r_id
            idx += 1

    np.savez(
        data_dir / "hindsight_planning.npz",
        horizon=np.int32(hs_h),
        rgb_t=np.zeros((n_hs, 8, 8, 3), dtype=np.uint8),
        rgb_obs=np.zeros((n_hs, 8, 8, 3), dtype=np.uint8),
        rgb_goal=np.zeros((n_hs, 8, 8, 3), dtype=np.uint8),
        state_t=hs_st,
        state_obs=hs_obs,
        state_goal=hs_goal,
        cand_actions=hs_cact,
        cand_states=hs_cst,
        cand_contacts=np.zeros((n_hs, n_cand), dtype=np.uint8),
        nom_idx=hs_nom,
        goal_idx=hs_gidx,
        task_id=np.zeros(n_hs, dtype=np.int32),
        regime_id=hs_reg,
        dist_params=np.zeros((n_hs, 8), dtype=np.float32),
    )

    out_json = tmp_path / "results_summary.json"
    summary = run_benchmark(
        data_dir,
        out_json,
        backbones=("state_oracle",),
        horizons=(1, 5),
        epochs=25,
        oracle_epochs=25,
        hidden=128,
        device="cpu",
        seed=2026,
    )
    assert out_json.is_file()

    # Core arXiv:2611.24778 scientific assertions on h=5:
    h5 = summary["results"]["state_oracle"]["by_horizon"]["5"]["per_regime"]
    # 1. On smooth additive EE drift, residual reuse cancels the hidden bias and crushes baseline!
    assert h5["additive_ee_drift"]["residual_reuse"]["phys_delta_r2"] > 0.70
    assert (
        h5["additive_ee_drift"]["residual_reuse"]["phys_delta_r2"]
        > h5["additive_ee_drift"]["factual_baseline"]["phys_delta_r2"] + 0.25
    )
    # 2. On multiplicative gain (theorem failure mode #3), residual reuse fails compared to additive drift,
    #    while the skip-connected paired oracle learns to recover alpha and beats raw residual reuse!
    assert (
        h5["multiplicative_gain"]["residual_reuse"]["phys_delta_r2"]
        < h5["additive_ee_drift"]["residual_reuse"]["phys_delta_r2"] - 0.15
    )
    assert (
        h5["multiplicative_gain"]["paired_oracle"]["phys_delta_r2"]
        > h5["multiplicative_gain"]["residual_reuse"]["phys_delta_r2"] + 0.10
    )
    # 3. Failure-mode detector probe has non-trivial signal (AUROC > 0.65) and improves soft-gated delta-R^2!
    fp = summary["results"]["state_oracle"]["failure_probe_all_horizons"]
    assert fp["full_probe"]["auroc_reuse_hurts"] > 0.65
    assert fp["full_probe"]["soft_gated_delta_r2"] >= fp["overall_cf_delta_r2"]

    # 4. 1-shot hindsight planning: residual reuse beats factual baseline on additive drift!
    hs_drift = summary["results"]["state_oracle"]["hindsight_planning"]["per_regime"]["additive_ee_drift"]["methods"]
    assert hs_drift["readout_residual_reuse"]["mean_err_m"] < hs_drift["readout_factual_base"]["mean_err_m"]

    # 5. Summary 4-panel figure renders cleanly without errors.
    pdf_p, png_p = plot_summary(out_json, tmp_path / "summary_fig")
    assert pdf_p.is_file() and pdf_p.stat().st_size > 1000
    assert png_p.is_file() and png_p.stat().st_size > 1000


def test_snapshot_restores_joint_drives_and_canonicalizes_quats() -> None:
    from experiments.counterfactual_jepa.disturbances import _canonicalize_state_quats

    class _FakeJoint:
        def __init__(self, dt: float, dvt: float) -> None:
            self.drive_target = dt
            self.drive_velocity_target = dvt

        def set_drive_target(self, val: float) -> None:
            self.drive_target = val

        def set_drive_velocity_target(self, val: float) -> None:
            self.drive_velocity_target = val

    class _FakeRobot:
        def __init__(self) -> None:
            self.joints = [_FakeJoint(0.25, -0.1), _FakeJoint(-0.5, 0.2)]
            self.dof = 2
            self.qf = np.array([3.0, -2.0], dtype=np.float32)

        def get_active_joints(self):
            return self.joints

        def set_qf(self, qf: np.ndarray) -> None:
            self.qf = qf.copy()

    class _FakeSubCtrl:
        def __init__(self) -> None:
            self._last_drive_qpos_targets = np.array([0.25, -0.5], dtype=np.float64)
            self.applied_targets: np.ndarray | None = None

        def set_drive_targets(self, t: np.ndarray) -> None:
            self.applied_targets = t.copy()

    class _FakeEnv:
        def __init__(self) -> None:
            self._state = np.array([1.0, 2.0], dtype=np.float64)
            self.sub = _FakeSubCtrl()
            self.agent = type(
                "A",
                (),
                {"robot": _FakeRobot(), "controller": type("C", (), {"controllers": {"arm": self.sub}})()},
            )()

        def get_state(self) -> np.ndarray:
            return self._state.copy()

        def set_state(self, s: np.ndarray) -> None:
            self._state = s.copy()

    env = _FakeEnv()
    snap = capture_snapshot(env)
    assert snap.joint_drives == [(0.25, -0.1), (-0.5, 0.2)]

    # Mutate joint drives, qf, and controller targets, then restore
    env.agent.robot.joints[0].set_drive_target(9.9)
    env.agent.robot.joints[0].set_drive_velocity_target(8.8)
    env.sub._last_drive_qpos_targets = np.array([7.0, 7.0])
    restore_snapshot(env, snap)

    assert env.agent.robot.joints[0].drive_target == pytest.approx(0.25)
    assert env.agent.robot.joints[0].drive_velocity_target == pytest.approx(-0.1)
    assert np.allclose(env.agent.robot.qf, 0.0)
    assert np.allclose(env.sub.applied_targets, [0.25, -0.5])

    s_pos = np.zeros(STATE_DIM, dtype=np.float64)
    s_pos[3:7] = [0.7, 0.0, 0.7, 0.0]
    s_pos[11:15] = [0.0, 0.0, 0.0, 1.0]
    s_neg = s_pos.copy()
    s_neg[3:7] *= -1.0
    s_neg[11:15] *= -1.0
    assert np.allclose(_canonicalize_state_quats(s_pos), _canonicalize_state_quats(s_neg))
