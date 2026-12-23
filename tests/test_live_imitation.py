"""Unit and end-to-end RPC concurrency tests for Human-Free Live Imitation (CPU-only, fast)."""

from __future__ import annotations

import json
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import asdict
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
from helpers import make_obs, rpc_server

from experiments.ark_memory import run_ark_live
from experiments.live_imitation import run_live
from experiments.live_imitation.plot_live import plot_live_summary
from experiments.live_imitation.run_live import main as run_live_main
from vpvla.config import REPO_ROOT, MachineConfig
from vpvla.controllers import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    InterventionConfig,
    InterventionMonitor,
    LiveImitationController,
    LivePolicyClient,
    MotionExecutor,
    ObjectLocalizer,
    PickAndPlaceController,
    PlanResult,
    RuleTaskPlanner,
    SimTruth,
    StepAction,
    SuccessModel,
    TwoModelASM,
)
from vpvla.controllers.support import PolicyCalibration, TrainingSupport
from vpvla.live import (
    ArkConfig,
    EpisodePayload,
    LiveDiffusionConfig,
    LiveDiffusionPolicy,
    LiveReplayBuffer,
)
from vpvla.provenance import held_lock_fds, run_lock
from vpvla.runner.live_runs import validate_live
from vpvla.scenes import suite_tasks
from vpvla.schema import EpisodeRecord, append_episode
from vpvla.services.live_learner import (
    LiveLearnerConfig,
    LiveLearnerEngine,
    make_live_learner_handler,
    run_benchmark,
)
from vpvla.services.live_learner import build_argparser as build_learner_argparser


class _FakePlanner:
    name = "fake"

    def __init__(self, ok: bool = True) -> None:
        self.ok = ok

    def seed(self, seed: int) -> None:
        pass

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        return np.array([0.2, 0.0, 0.15, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    def plan(self, qpos: np.ndarray, goal_pose: np.ndarray, view: Any) -> PlanResult:
        if not self.ok:
            return PlanResult(False, None, 0.001, "Failed")
        q0 = np.asarray(qpos[:6], dtype=np.float64)
        return PlanResult(True, np.stack([q0, q0 + 0.01]), 0.001, "Success")


class _FakeSAM:
    def segment(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return {
            "masks": np.zeros((0, 64, 64), dtype=np.uint8),
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "num_masks": 0,
        }


_make_obs = partial(
    make_obs,
    instruction="put the carrot on the plate",
    size=64,
    focal=100.0,
    camera_x=0.0,
    gray=120,
    ee_xyz=(0.15, 0.0, 0.15),
    ee_quat=(0.0, 1.0, 0.0, 0.0),
)


def _make_truth() -> SimTruth:
    return SimTruth(
        grasp_object={"center": np.array([0.2, 0.0]), "center3": np.array([0.2, 0.0, 0.02]), "top": 0.04, "bottom": 0.0},
        place_target={"center": np.array([0.2, 0.1]), "center3": np.array([0.2, 0.1, 0.02]), "top": 0.03, "bottom": 0.0},
    )


def _make_planner(*, pause_after_lift: bool = False) -> PickAndPlaceController:
    motion = MotionExecutor(planner=_FakePlanner(True), robot_spheres=lambda q: np.zeros((1, 4)))
    return PickAndPlaceController(
        motion,
        ObjectLocalizer(_FakeSAM(), target_source="sim"),
        RuleTaskPlanner(),
        pause_after_lift=pause_after_lift,
    )


def test_begin_takeover_open_gripper_and_handback_after_lift() -> None:
    """Regression test: begin_takeover(holding=False) must work even when first_look never ran."""
    planner = _make_planner(pause_after_lift=True)
    planner.reset("PutCarrotOnPlateInScene-v0/iid100/0", "put the carrot on the plate")
    obs_open = _make_obs(finger_mean=0.037, sim_truth=_make_truth())

    info = planner.begin_takeover(obs_open, GRIPPER_OPEN)
    assert info["takeover"] == "grasp"
    assert planner.phase == "transit_pregrasp"
    grasp_xyz, place_xyz = planner.current_targets()
    assert grasp_xyz is not None and place_xyz is not None
    assert grasp_xyz.shape == (3,) and place_xyz.shape == (3,)

    # Simulate reaching the end of lift with object grasped -> must pause in await_handback
    planner.phase = "lift"
    planner.motion.queue.clear()
    planner.motion.hold_remaining = 0
    obs_held = _make_obs(finger_mean=0.025, sim_truth=_make_truth())
    planner._advance_phase(obs_held)
    assert planner.phase == "await_handback"
    hold_action = planner.step(obs_held)
    assert not hold_action.terminate


def test_intervention_monitor_triggers() -> None:
    # 1. Seed episode & untrained policy triggers
    mon = InterventionMonitor(InterventionConfig(mode="progress_watchdog", seed_episodes=1, min_policy_version=2))
    assert mon.start_episode("t/0")
    assert mon.check_pre_step(0, policy_version=10) == "seed_episode"
    assert mon.start_episode("t/1")
    assert mon.check_pre_step(0, policy_version=1) == "untrained_policy"
    assert mon.check_pre_step(0, policy_version=2) is None

    # 2. High uncertainty trigger
    obs = _make_obs()
    assert mon.check_policy_step(obs, GRIPPER_OPEN, step_idx=1, chunk_std=0.05, policy_version=5) == "high_uncertainty"

    # 3. Stagnation trigger
    mon_stall = InterventionMonitor(
        InterventionConfig(
            mode="progress_watchdog", seed_episodes=0, min_policy_version=0, stall_window=4, uncertainty_threshold=0.0
        )
    )
    mon_stall.start_episode("t/stall")
    reasons = [
        mon_stall.check_policy_step(
            _make_obs(ee_xyz=(0.2, 0.0, 0.15)), GRIPPER_OPEN, step_idx=i, chunk_std=0.0, policy_version=5
        )
        for i in range(4)
    ]
    assert reasons[-1] == "stagnation"

    # 4. Divergence trigger
    mon_div = InterventionMonitor(
        InterventionConfig(
            mode="progress_watchdog",
            seed_episodes=0,
            min_policy_version=0,
            uncertainty_threshold=0.0,
            stall_window=20,
            divergence_steps=3,
        )
    )
    mon_div.start_episode("t/div")
    grasp = np.array([0.2, 0.0, 0.02])
    div_reason = None
    for i in range(5):
        div_reason = mon_div.check_policy_step(
            _make_obs(ee_xyz=(0.2 + 0.03 * i, 0.0, 0.15)),
            GRIPPER_OPEN,
            step_idx=i,
            chunk_std=0.0,
            policy_version=5,
            grasp_xyz=grasp,
        )
    assert div_reason == "diverging"

    # 5. Repeated missed grasp trigger
    mon_mg = InterventionMonitor(
        InterventionConfig(
            mode="progress_watchdog",
            seed_episodes=0,
            min_policy_version=0,
            uncertainty_threshold=0.0,
            stall_window=20,
            max_missed_grasps=2,
        )
    )
    mon_mg.start_episode("t/mg")
    obs_empty = _make_obs(finger_mean=0.005)
    assert mon_mg.check_policy_step(obs_empty, GRIPPER_CLOSED, step_idx=0, chunk_std=0.0, policy_version=5) is None
    assert mon_mg.check_policy_step(obs_empty, GRIPPER_CLOSED, step_idx=1, chunk_std=0.0, policy_version=5) is None
    assert mon_mg.check_policy_step(obs_empty, GRIPPER_OPEN, step_idx=2, chunk_std=0.0, policy_version=5) is None
    assert mon_mg.check_policy_step(obs_empty, GRIPPER_CLOSED, step_idx=3, chunk_std=0.0, policy_version=5) is None
    assert (
        mon_mg.check_policy_step(obs_empty, GRIPPER_CLOSED, step_idx=4, chunk_std=0.0, policy_version=5)
        == "missed_grasp"
    )

    # 6. Deadline rescue, curriculum_random, always_policy, and ASM gate
    assert mon_mg.check_pre_step(55, policy_version=5) == "deadline_rescue"

    mon_curr = InterventionMonitor(InterventionConfig(mode="curriculum_random", curriculum_steps=(3, 3)))
    mon_curr.start_episode("t/c")
    assert mon_curr.check_pre_step(2, policy_version=0) is None
    assert mon_curr.check_pre_step(3, policy_version=0) == "curriculum_takeover"

    mon_eval = InterventionMonitor(InterventionConfig(mode="always_policy"))
    assert not mon_eval.start_episode("t/e")
    assert mon_eval.check_pre_step(0, policy_version=0) is None

    # ASM gate suppresses intervention when planner predicted infeasible
    p_model = SuccessModel(["plan_ok"], tasks=[])
    p_model.model.mean = np.array([0.0])
    p_model.model.std = np.array([1.0])
    p_model.model.w = np.array([10.0])
    p_model.model.b = -5.0  # plan_ok=0 -> p_plan ~ 0.0067 < 0.5
    v_model = SuccessModel(["grasp_turn_rad"], tasks=[])
    v_model.model.mean = np.array([0.0])
    v_model.model.std = np.array([1.0])
    v_model.model.w = np.array([0.0])
    v_model.model.b = 0.0
    asm = TwoModelASM(p_model, v_model)
    mon_asm = InterventionMonitor(InterventionConfig(mode="progress_watchdog", asm_min_p_plan=0.5), asm=asm)
    assert not mon_asm.start_episode("t/asm", task_name="t", first_look_stats={"plans": [{"success": False}]})


@pytest.mark.parametrize(
    ("mode", "valid_depth", "feasible", "allowed"),
    [
        (None, 0.9, True, True),  # geometric rule chooses the planner
        (None, 0.1, True, False),
        ("scene", 0.9, True, True),  # the frozen policy is preferred, but the planner can do the task
        ("scene", 0.1, True, False),
        ("scene", 0.9, False, False),
    ],
)
def test_intervention_gate_reads_supported_and_calibrated_selectors(
    mode: str | None, valid_depth: float, feasible: bool, allowed: bool
) -> None:
    def model() -> SuccessModel:
        out = SuccessModel(["plan_ok"], tasks=[])
        out.model.mean, out.model.std, out.model.w = np.zeros(1), np.ones(1), np.zeros(1)
        return out

    asm = TwoModelASM(
        model(),
        model(),
        support=TrainingSupport(frozenset(["familiar"]), frozenset([("a", "b")])),
        calibration=PolicyCalibration(mode, {"put the carrot on the plate": (1,) * 8}) if mode else None,
    )
    stats = {
        "task_source": "vlm",
        "vlm_plan_feasible": feasible,
        "plans": [{"success": True}],
        "features": {"place_valid_depth_frac": valid_depth},
    }
    monitor = InterventionMonitor(InterventionConfig(), asm=asm)
    started = monitor.start_episode("t/0", first_look_stats=stats, instruction="put the carrot on the plate")
    assert started is allowed


def test_intervention_gate_keeps_blocking_infeasible_vlm_plans() -> None:
    asm = TwoModelASM(SuccessModel(["plan_ok"], tasks=[]), SuccessModel(["plan_ok"], tasks=[]))
    monitor = InterventionMonitor(InterventionConfig(), asm=asm)
    assert not monitor.start_episode("t/0", first_look_stats={"task_source": "vlm", "vlm_plan_feasible": False})


class _ScriptedLearner:
    """Proposes one gripper value per query, repeating the last, and counts the queries."""

    def __init__(self, *opens: float, chunk_std: float = 0.0) -> None:
        self.opens, self.chunk_std = opens, chunk_std
        self.queries = 0

    def status(self) -> dict[str, Any]:
        return {"policy_version": 1}

    def infer(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        value = self.opens[min(self.queries, len(self.opens) - 1)]
        self.queries += 1
        chunk = np.array([[0.0] * 6 + [value]])
        return {"action_chunk": chunk, "chunk_std": self.chunk_std, "policy_version": 1}


def _drive(
    learner: _ScriptedLearner, steps: int, *, closed_fingers: float = 0.025, **config: Any
) -> tuple[dict[str, Any], list[float]]:
    """Run a controller whose fingers follow the last command. By default they rest on an object when closed."""
    planner = _make_planner()
    ctrl = LiveImitationController(
        learner,  # type: ignore[arg-type]
        planner,
        InterventionMonitor(
            InterventionConfig(**{"seed_episodes": 0, "stall_window": 1000, "uncertainty_threshold": 0.0, **config})
        ),
        image_size=32,
        execute_steps=1,
        commit_to_learner=False,
    )
    ctrl.reset("PutCarrotOnPlateInScene-v0/iid100/0", "put the carrot on the plate")
    grippers = [GRIPPER_OPEN]
    for _ in range(steps):
        finger = 0.037 if grippers[-1] > 0.0 else closed_fingers
        grippers.append(ctrl.step(_make_obs(finger_mean=finger, sim_truth=_make_truth())).gripper)
    return ctrl.finish_episode(True, {}), grippers[1:]


@pytest.mark.parametrize(
    ("opens", "kind", "gripper"),
    [
        ((1.0, 1.0, 0.0), "grasp", GRIPPER_OPEN),  # the close raised the trigger and was never sent
        ((0.0, 0.0, 1.0), "holding", GRIPPER_CLOSED),  # so was the release
    ],
)
def test_takeover_ignores_the_policy_action_it_replaces(opens: tuple[float, ...], kind: str, gripper: float) -> None:
    out, grippers = _drive(_ScriptedLearner(*opens), 3, rescue_step=3)
    assert out["trigger_reasons"] == ["deadline_rescue"] and out["takeover_steps"] == [2]
    assert out["takeover"] == kind and grippers[-1] == gripper


@pytest.mark.parametrize(
    ("closed_fingers", "trigger", "takeovers", "contacts"),
    [
        (0.025, ["diverging"], [2], [2]),  # an object is held, so the farther plate becomes the target
        (0.005, [], [], []),  # the fingers closed on nothing, so the target stays the object
    ],
)
def test_holding_needs_a_close_that_was_executed(
    closed_fingers: float, trigger: list[str], takeovers: list[int], contacts: list[int]
) -> None:
    """The close is proposed at step 1, while the fingers are still open, and shows its effect at step 2."""
    out, _ = _drive(_ScriptedLearner(1.0, 0.0), 6, closed_fingers=closed_fingers, divergence_steps=1)
    assert (out["trigger_reasons"], out["takeover_steps"]) == (trigger, takeovers)
    assert out["grasp_contact_steps"] == contacts


def test_empty_close_counts_after_the_policy_proposes_to_reopen() -> None:
    learner = _ScriptedLearner(1.0, 0.0, 0.0, 1.0)
    out, _ = _drive(learner, 4, closed_fingers=0.005, max_missed_grasps=1)
    assert (out["trigger_reasons"], out["takeover_steps"], out["takeover"]) == (["missed_grasp"], [3], "grasp")


def test_curriculum_handback_returns_control_to_the_policy() -> None:
    learner = _ScriptedLearner(1.0, 1.0, 0.0)
    out, _ = _drive(learner, 60, mode="curriculum_random", curriculum_steps=(2, 2), handback_mode="after_lift")
    assert out["takeover_steps"] == [2]
    (handback,) = out["handback_steps"]
    assert learner.queries == 2 + 60 - handback


def test_second_takeover_keeps_the_object_the_planner_picked_up() -> None:
    learner = _ScriptedLearner(1.0, chunk_std=1.0)
    config = dict(seed_episodes=1, min_version_for_uncertainty=1, uncertainty_threshold=0.1, rescue_step=1000)
    out, grippers = _drive(learner, 60, handback_mode="after_lift", **config)
    (handback,) = out["handback_steps"]
    assert out["trigger_reasons"] == ["seed_episode", "high_uncertainty"]
    assert out["takeover_steps"] == [0, handback] and learner.queries == 1
    assert out["takeover"] == "holding"
    assert set(grippers[handback : handback + 5]) == {GRIPPER_CLOSED}


def test_planner_finishes_a_lift_that_ends_after_the_deadline() -> None:
    learner = _ScriptedLearner(1.0)
    out, grippers = _drive(learner, 100, rescue_step=3, handback_mode="after_lift")
    assert out["takeover_steps"] == [2] and out["handback_steps"] == [] and learner.queries == 3
    assert [plan["label"] for plan in out["plans"]][-1] == "place" and len(out["grip_after_lift"]) == 1
    assert grippers[-1] == GRIPPER_OPEN  # released on the plate


def test_dead_learner_stops_the_run_at_the_next_episode() -> None:
    engine = LiveLearnerEngine(_tiny_learner())
    client = LivePolicyClient(
        rpc=SimpleNamespace(call=make_live_learner_handler(engine), server_metadata={}, close=lambda: None)
    )
    ctrl = LiveImitationController(client, image_size=32)
    ctrl.reset("t/iid0/0", "put the carrot on the plate")
    engine._training_error = RuntimeError("out of memory")
    with pytest.raises(RuntimeError, match="Live learner failed: out of memory"):
        ctrl.reset("t/iid0/1", "put the carrot on the plate")


def test_evaluation_episodes_on_one_layout_share_the_routing_seed() -> None:
    requests: list[dict[str, Any]] = []

    def call(request: dict[str, Any]) -> dict[str, Any]:
        requests.append(request)
        return {"policy_version": 1}

    client = LivePolicyClient(rpc=SimpleNamespace(call=call, server_metadata={}, close=lambda: None))

    def seed(episode_key: str, eval_seed: int | None = 7) -> int | None:
        requests.clear()
        LiveImitationController(client, eval_seed=eval_seed, use_episode_memory=True).reset(episode_key, "put it")
        assert [r["type"] for r in requests] == ["reset_episode", "status"]
        return requests[0].get("routing_seed")

    assert seed("near/iid16/3") == seed("far/iid16/3") is not None
    assert len({seed("near/iid16/3"), seed("near/iid16/4"), seed("near/iid16/3", eval_seed=8)}) == 3
    assert seed("near/iid16/3", eval_seed=None) is None  # the learner draws one


def test_learner_and_client_share_a_default_port() -> None:
    from vpvla.services.live_learner import build_argparser

    assert build_argparser().get_default("port") == LivePolicyClient._DEFAULT_PORT


def test_replay_buffer_masking_wraparound_and_upweighting() -> None:
    buf = LiveReplayBuffer(capacity_steps=20, image_channels=3, image_size=16, chunk_horizon=4, seed=42)
    rng = np.random.default_rng(0)

    # Episode 1: failed episode (y=0) -> stored in buffer, 0 imitation steps
    t1 = 6
    res1 = buf.add_episode(
        EpisodePayload(
            frames=rng.integers(0, 255, size=(t1, 3, 16, 16), dtype=np.uint8),
            states=np.zeros((t1, 8), dtype=np.float32),
            actions=np.ones((t1, 7), dtype=np.float32) * 0.01,
            intervened=np.ones(t1, dtype=np.bool_),
            success=False,
        )
    )
    assert res1["imitation_steps_added"] == 0
    assert buf.size == 6 and buf.imitation_size == 0

    # Episode 2: success with mixed segments [0, 0, 1, 1, 1, 0, 1, 1] -> 5 valid imitation steps
    t2 = 8
    interv = np.array([False, False, True, True, True, False, True, True], dtype=np.bool_)
    acts = np.arange(t2 * 7, dtype=np.float32).reshape(t2, 7)
    res2 = buf.add_episode(
        EpisodePayload(
            frames=rng.integers(0, 255, size=(t2, 3, 16, 16), dtype=np.uint8),
            states=np.zeros((t2, 8), dtype=np.float32),
            actions=acts,
            intervened=interv,
            success=True,
            is_offline=True,
        )
    )
    assert res2["imitation_steps_added"] == 5
    # Check exact chunk boundary truncation at slot 6 + 2 = 8 (segment length 3 -> mask [1, 1, 1, 0])
    assert buf._masks[6 + 2].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert buf._masks[6 + 3].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert buf._masks[6 + 4].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert buf._masks[6 + 6].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert buf._masks[6 + 7].tolist() == [1.0, 0.0, 0.0, 0.0]

    # Episode 3: online episode triggers ring wraparound (6 + 8 + 10 = 24 > capacity 20)
    t3 = 10
    buf.add_episode(
        EpisodePayload(
            frames=np.full((t3, 3, 16, 16), 200, dtype=np.uint8),
            states=np.ones((t3, 8), dtype=np.float32),
            actions=np.full((t3, 7), 0.02, dtype=np.float32),
            intervened=np.ones(t3, dtype=np.bool_),
            success=True,
            is_offline=False,
        )
    )
    assert buf.size == 20
    # Upweighting Q1 check: new_data_ratio=0.25 with batch_size=20 -> 5 online (state=1) & 15 offline (state=0)
    batch = buf.sample_imitation_batch(20, device="cpu", new_data_ratio=0.25)
    assert batch is not None
    n_online_sampled = int((batch["obs_state"][:, 0] > 0.5).sum().item())
    assert n_online_sampled == 5

    # Serialization round-trip
    saved = buf.state_dict()
    buf2 = LiveReplayBuffer(capacity_steps=20, image_channels=3, image_size=16, chunk_horizon=4, seed=42)
    buf2.load_state_dict(saved)
    assert buf2.stats() == buf.stats()


def test_diffusion_policy_loss_sampling_and_checkpoint(tmp_path: Path) -> None:
    # Test both 3-ch single-task and 6-ch visual-prompt multi-task configs
    for in_ch, n_tasks in ((3, 1), (6, 4)):
        cfg = LiveDiffusionConfig(
            image_size=32,
            in_channels=in_ch,
            backbone="tiny",
            base_channels=16,
            embed_dim=32,
            denoiser_width=64,
            denoiser_blocks=2,
            fourier_dim=16,
            num_tasks=n_tasks,
            chunk_horizon=5,
            noise_levels=4,
        )
        policy = LiveDiffusionPolicy(cfg)
        rgb = torch.randint(0, 255, (4, in_ch, 32, 32), dtype=torch.uint8)
        state = torch.randn(4, 8)
        actions = torch.zeros(4, 5, 7)
        mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.float32)
        tids = torch.zeros(4, dtype=torch.long)

        loss = policy.compute_loss(rgb, state, actions, mask, tids)
        assert torch.isfinite(loss)
        loss.backward()

        policy.eval()
        chunk, chunk_std, cands = policy.sample_chunks(rgb[0], state[0], task_id=0, num_candidates=4, eta=1.0)
        assert chunk.shape == (5, 7)
        assert cands.shape == (4, 5, 7)
        assert np.isfinite(chunk).all() and chunk_std >= 0.0
        assert set(np.unique(chunk[:, 6]).tolist()).issubset({0.0, 1.0})

    # A reloaded checkpoint restores the counters and the buffer size
    tiny_cfg = LiveLearnerConfig(
        model=LiveDiffusionConfig(
            image_size=32,
            backbone="tiny",
            base_channels=16,
            embed_dim=32,
            denoiser_width=64,
            denoiser_blocks=1,
            fourier_dim=16,
            noise_levels=4,
        ),
        device="cpu",
        use_bf16=False,
        batch_size=8,
        steps_per_block=2,
        min_imitation_steps=4,
        buffer_capacity=128,
        update_mode="offline",
        seed=7,
    )
    eng = LiveLearnerEngine(tiny_cfg)
    eng.buffer.add_episode(
        EpisodePayload(
            frames=np.zeros((10, 3, 32, 32), dtype=np.uint8),
            states=np.zeros((10, 8), dtype=np.float32),
            actions=np.zeros((10, 7), dtype=np.float32),
            intervened=np.ones(10, dtype=np.bool_),
            success=True,
        )
    )
    eng.train_steps(4)
    ckpt = eng.save_checkpoint(tmp_path / "latest.pt")

    eng2 = LiveLearnerEngine(tiny_cfg)
    eng2.load_checkpoint(ckpt)
    assert eng2.status()["grad_steps"] == 4
    assert eng2.status()["policy_version"] == eng.status()["policy_version"]
    assert eng2.buffer.imitation_size == 10

    bench = run_benchmark(tiny_cfg, steps=4, infer_queries=3)
    assert bench["train_steps_per_sec"] > 0.0 and bench["median_infer_ms"] >= 0.0


def test_live_learner_end_to_end_rpc_concurrency(request: pytest.FixtureRequest) -> None:
    """Spin up live learner RPC server on Unix socket and verify concurrent training + live inference."""
    tiny_model = LiveDiffusionConfig(
        image_size=32,
        backbone="tiny",
        base_channels=16,
        embed_dim=32,
        denoiser_width=64,
        denoiser_blocks=1,
        fourier_dim=16,
        chunk_horizon=5,
        execute_steps=3,
        noise_levels=4,
    )
    engine = LiveLearnerEngine(
        LiveLearnerConfig(
            model=tiny_model,
            device="cpu",
            use_bf16=False,
            batch_size=8,
            steps_per_block=2,
            min_imitation_steps=4,
            buffer_capacity=256,
            update_mode="live",
            num_candidates=4,
            seed=0,
        )
    )
    engine.start()
    request.addfinalizer(engine.stop)

    with (
        rpc_server(make_live_learner_handler(engine)) as sock_path,
        closing(LivePolicyClient(unix_socket=str(sock_path), use_shm=False)) as client,
    ):
        planner = _make_planner()
        monitor = InterventionMonitor(
            InterventionConfig(
                mode="progress_watchdog", seed_episodes=1, min_policy_version=1, uncertainty_threshold=0.0
            )
        )
        ctrl = LiveImitationController(
            policy_client=client,
            planner=planner,
            monitor=monitor,
            image_size=32,
            execute_steps=3,
            commit_to_learner=True,
            run_first_look=True,
        )

        # Episode 0: seed episode -> planner takes over from step 0 and commits 6 steps
        ctrl.reset("PutCarrotOnPlateInScene-v0/iid100/0", "put the carrot on the plate")
        for _ in range(6):
            ctrl.step(_make_obs(sim_truth=_make_truth()))
        out0 = ctrl.finish_episode(True, {})
        assert out0["intervened_steps"] == 6 and out0["autonomy_frac"] == 0.0
        assert out0["commit"]["imitation_steps_added"] == 6

        # Wait briefly for concurrent background learner thread to advance policy_version > 0
        wait_until = time.monotonic() + 10.0
        while time.monotonic() < wait_until:
            if client.status()["policy_version"] >= 2:
                break
            time.sleep(0.05)
        st = client.status()
        assert st["policy_version"] >= 2 and st["grad_steps"] >= 4

        # Episode 1: autonomous policy steps now run with freshly published live weights!
        ctrl.reset("PutCarrotOnPlateInScene-v0/iid100/1", "put the carrot on the plate")
        for _ in range(4):
            act = ctrl.step(_make_obs(sim_truth=_make_truth()))
            assert isinstance(act, StepAction)
        out1 = ctrl.finish_episode(True, {})
        assert out1["policy_steps"] == 4 and out1["autonomy_frac"] == 1.0
        assert out1["policy_version_end"] >= 2 and out1["median_weight_age_ms"] >= 0.0


def test_batch_mode_retrains_on_schedule() -> None:
    tiny_model = LiveDiffusionConfig(
        image_size=32,
        backbone="tiny",
        base_channels=16,
        embed_dim=32,
        denoiser_width=64,
        denoiser_blocks=1,
        fourier_dim=16,
        noise_levels=4,
    )
    eng = LiveLearnerEngine(
        LiveLearnerConfig(
            model=tiny_model,
            device="cpu",
            use_bf16=False,
            batch_size=4,
            steps_per_block=2,
            min_imitation_steps=4,
            update_mode="batch",
            batch_collect_episodes=2,
            batch_train_steps=4,
        )
    )
    req = {
        "frames": np.zeros((6, 3, 32, 32), dtype=np.uint8),
        "states": np.zeros((6, 8), dtype=np.float32),
        "actions": np.zeros((6, 7), dtype=np.float32),
        "intervened": np.ones(6, dtype=np.bool_),
        "success": True,
    }
    r1 = eng.commit_episode(req)
    assert r1["batch_steps_trained"] == 0 and eng.status()["grad_steps"] == 0
    r2 = eng.commit_episode(req)
    assert r2["batch_steps_trained"] == 4 and eng.status()["grad_steps"] == 4


def test_plot_live_summary_and_cli_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    run_live_main(["--name", "smoke_dry", "--out-root", str(tmp_path), "--dry-run"])
    out = capsys.readouterr().out
    assert "DRY RUN live_imitation smoke_dry" in out

    rdir = tmp_path / "live_carrot"
    rdir.mkdir()
    (rdir / "config.json").write_text(json.dumps({"name": "live_carrot", "update_mode": "live"}), encoding="utf-8")
    (rdir / "live_curve.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"active_minutes": 0.0, "eval_success": 0.0}),
                json.dumps({"active_minutes": 10.0, "eval_success": 0.625}),
                json.dumps({"active_minutes": 20.0, "eval_success": 0.875}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (rdir / "train_episodes.jsonl").write_text(
        "\n".join(
            [json.dumps({"active_wall_seconds": 60.0 * i, "autonomy_frac": min(1.0, i * 0.15)}) for i in range(1, 8)]
        )
        + "\n",
        encoding="utf-8",
    )
    pdf, png = plot_live_summary([rdir], tmp_path / "summary_v0.1")
    assert pdf == tmp_path / "summary_v0.1.pdf" and png == tmp_path / "summary_v0.1.png"
    assert pdf.is_file() and png.is_file()


def _plotted_run(root: Path, name: str, mode: str = "live", success: tuple[float, ...] = (0.25, 0.5)) -> Path:
    folder = root / name
    folder.mkdir()
    (folder / "config.json").write_text(json.dumps({"name": name, "update_mode": mode}))
    rows = [{"active_minutes": 5.0 * i, "eval_success": value} for i, value in enumerate(success)]
    (folder / "live_curve.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return folder


def test_plot_live_refuses_a_run_without_results(tmp_path: Path) -> None:
    good, empty = _plotted_run(tmp_path, "good"), _plotted_run(tmp_path, "empty", success=())
    for missing in (empty, tmp_path / "mistyped"):
        with pytest.raises(ValueError, match=missing.name):
            plot_live_summary([good, missing], tmp_path / "figure")
    (good / "config.json").unlink()
    with pytest.raises(FileNotFoundError, match="good"):
        plot_live_summary([good], tmp_path / "figure")
    assert not list(tmp_path.glob("figure*"))


def test_plot_live_separates_runs_and_reads_the_published_anchors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import matplotlib.pyplot as plt

    figures: list[Any] = []
    monkeypatch.setattr(plt, "close", figures.append)
    runs = [_plotted_run(tmp_path, name, mode) for name, mode in (("a", "live"), ("b", "live"), ("c", "batch"))]
    plot_live_summary(runs, tmp_path / "figure")
    monkeypatch.undo()
    (figure,) = figures
    success, _, final = figure.axes
    curves = [line for line in success.lines if line.get_label() in "abc"]
    assert len({line.get_color() for line in curves}) == 3
    assert [line.get_linestyle() for line in curves] == ["-", "-", "--"]

    ledger = json.loads((REPO_ROOT / "paper/data/verified_results.json").read_text())
    table, planner = ledger["marriage_study"]["table"], ledger["pending_gap1"]["cells"]["T1_harsh"]["vlmplan_pct"]
    anchors = [line.get_ydata()[0] for line in success.lines if line not in curves]
    assert anchors == [table[name]["T1"] for name in ("small_policy", "VLA-0", "VLA-P", "VLA-PL")]
    assert [bar.get_height() for bar in final.patches] == [50.0, 50.0, 50.0, planner, table["VLA-P"]["T1"]]
    assert all("T1 four-task average" in text.get_text() for text in success.texts)
    assert "Success" in final.get_title()
    plt.close(figure)


def test_pause_drains_update_publishes_and_holds_weights(monkeypatch) -> None:
    cfg = LiveLearnerConfig(
        model=LiveDiffusionConfig(
            image_size=32,
            backbone="tiny",
            base_channels=16,
            embed_dim=32,
            denoiser_width=64,
            denoiser_blocks=1,
            fourier_dim=16,
            noise_levels=4,
        ),
        device="cpu",
        batch_size=2,
        min_imitation_steps=0,
        steps_per_block=25,
        buffer_capacity=32,
    )
    engine = LiveLearnerEngine(cfg)
    entered, release, paused = threading.Event(), threading.Event(), threading.Event()

    def step():
        entered.set()
        assert release.wait(5)
        engine._grad_steps += 1
        return 1.0

    def freeze():
        engine.pause()
        paused.set()

    monkeypatch.setattr(engine, "_train_one_step", step)
    engine.start()
    try:
        assert entered.wait(5)
        t = threading.Thread(target=freeze)
        t.start()
        assert engine._pause_training.wait(5) and not paused.is_set()
        release.set()
        t.join(timeout=5)
        assert paused.is_set()
        assert engine.status()["policy_version"] == engine.status()["grad_steps"] == 1
        with pytest.raises(RuntimeError, match="frozen"):
            engine.train_steps(1)
        assert engine.status()["grad_steps"] == 1
    finally:
        release.set()
        engine.stop()


def _tiny_learner(*, backbone: str = "tiny", in_channels: int = 3, **overrides: Any) -> LiveLearnerConfig:
    defaults: dict[str, Any] = dict(
        model=LiveDiffusionConfig(
            image_size=32,
            in_channels=in_channels,
            backbone=backbone,
            base_channels=8,
            embed_dim=32,
            spatial_keypoint_channels=16,
            denoiser_width=32,
            denoiser_blocks=1,
            fourier_dim=16,
            noise_levels=4,
        ),
        ark=ArkConfig(d_model=32, num_layers=2, num_heads=4, lora_rank=4, num_sampled_queries=2),
        seq_len=6,
        iid_batch_size=4,
        device="cpu",
        batch_size=4,
        min_imitation_steps=4,
        buffer_capacity=64,
        update_mode="offline",
        seed=3,
    )
    return LiveLearnerConfig(**{**defaults, **overrides})


def _episode(steps: int, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    return {
        "frames": rng.integers(0, 255, size=(steps, 3, 32, 32), dtype=np.uint8),
        "states": (rng.standard_normal((steps, 8)) * 0.1).astype(np.float32),
        "actions": (rng.standard_normal((steps, 7)) * 0.01).astype(np.float32),
        "intervened": np.ones(steps, dtype=np.bool_),
        "success": True,
    }


def _assert_same_state(a: dict[str, Any], b: dict[str, Any]) -> None:
    assert a.keys() == b.keys()
    for key, value in a.items():
        if isinstance(value, np.ndarray):
            assert value.dtype == b[key].dtype, key
            np.testing.assert_array_equal(value, b[key], err_msg=key)
        else:
            assert value == b[key], key


def test_periodic_checkpoints_continue_after_an_unaligned_start(tmp_path: Path) -> None:
    engine = LiveLearnerEngine(
        _tiny_learner(
            update_mode="live", steps_per_block=5, checkpoint_every_steps=10, checkpoint_dir=str(tmp_path / "ckpt")
        )
    )
    engine.commit_episode(_episode(12))
    engine.train_steps(3)
    engine.start()
    try:
        deadline = time.monotonic() + 30.0
        while engine._grad_steps < 24 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        engine.stop()
    engine._check_training()
    saved = torch.load(tmp_path / "ckpt/latest.pt", weights_only=True)
    assert saved["grad_steps"] >= 20 and saved["grad_steps"] % 10 == 0


def test_requests_raise_after_the_training_thread_failed() -> None:
    engine = LiveLearnerEngine(_tiny_learner(update_mode="live"))
    engine._training_error = RuntimeError("out of memory")
    frame, state = np.zeros((3, 32, 32), np.uint8), np.zeros(8, np.float32)
    for request in (
        lambda: engine.infer(frame, state),
        lambda: engine.observe_step(frame, state),
        lambda: engine.commit_episode(_episode(12)),
    ):
        with pytest.raises(RuntimeError, match="Live learner failed: out of memory"):
            request()
    assert engine.buffer.size == 0


def test_concurrent_saves_of_one_path_do_not_collide(tmp_path: Path) -> None:
    engine = LiveLearnerEngine(_tiny_learner())
    engine.commit_episode(_episode(12))
    errors: list[Exception] = []

    def save() -> None:
        try:
            for _ in range(20):
                engine.save_checkpoint(tmp_path / "latest.pt")
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=save) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert [p.name for p in tmp_path.iterdir()] == ["latest.pt"]


def test_failed_save_keeps_the_previous_checkpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = LiveLearnerEngine(_tiny_learner())
    path = engine.save_checkpoint(tmp_path / "latest.pt")
    before = path.read_bytes()

    def full_disk(payload: Any, target: Path) -> None:
        target.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", full_disk)
    with pytest.raises(OSError, match="disk full"):
        engine.save_checkpoint(path)
    assert path.read_bytes() == before and [p.name for p in tmp_path.iterdir()] == ["latest.pt"]


def test_live_checkpoint_holds_weights_and_sampler_of_one_step(tmp_path: Path) -> None:
    engine = LiveLearnerEngine(_tiny_learner(update_mode="live"))
    engine.commit_episode(_episode(12))
    engine.start()
    try:
        for i in range(6):
            saved = torch.load(engine.save_checkpoint(tmp_path / f"{i}.pt"), weights_only=True)
            expected = np.random.default_rng(3)
            for _ in range(saved["grad_steps"]):
                expected.integers(0, 12, size=4)
            assert saved["buffer"]["rng_state"] == expected.bit_generator.state
            time.sleep(0.01)
    finally:
        engine.stop()
    assert saved["grad_steps"] > 0


@pytest.mark.parametrize("policy_type", ["markov", "ark"])
@pytest.mark.parametrize("backbone", ["tiny", "mock_levjepa"])
def test_resumed_training_matches_uninterrupted_training(tmp_path: Path, policy_type: str, backbone: str) -> None:
    engine = LiveLearnerEngine(_tiny_learner(policy_type=policy_type, backbone=backbone))
    for seed in range(3):
        engine.commit_episode(_episode(12, seed))
    engine.train_steps(4)
    engine._start_monotonic -= 100.0
    path = engine.save_checkpoint(tmp_path / "latest.pt")
    engine.train_steps(5)

    resumed = LiveLearnerEngine(_tiny_learner(policy_type=policy_type, backbone=backbone, seed=99))
    resumed.load_checkpoint(path)
    assert resumed.status()["wall_seconds"] >= 100.0
    resumed.train_steps(5)
    assert resumed.status()["grad_steps"] == engine.status()["grad_steps"] == 9
    expected = engine.train_model.state_dict()
    for name, value in resumed.train_model.state_dict().items():
        assert torch.equal(value, expected[name]), name


@pytest.mark.parametrize("episodes", [0, 3])
def test_checkpoint_stores_replay_as_tensors_and_reads_older_arrays(tmp_path: Path, episodes: int) -> None:
    cfg = _tiny_learner(buffer_capacity=30)
    engine = LiveLearnerEngine(cfg)
    for seed in range(episodes):
        engine.commit_episode(_episode(12, seed))
    expected = engine.buffer.state_dict()
    path = engine.save_checkpoint(tmp_path / "new.pt")
    saved = torch.load(path, weights_only=True)
    assert not any(isinstance(v, np.ndarray) for v in saved["buffer"].values())
    older = tmp_path / "older.pt"
    torch.save({**saved, "buffer": expected}, older)

    batch = engine.buffer.sample_imitation_batch(6)
    for source in (path, older):
        other = LiveLearnerEngine(_tiny_learner(buffer_capacity=30, seed=8))
        other.load_checkpoint(source)
        _assert_same_state(other.buffer.state_dict(), expected)
        again = other.buffer.sample_imitation_batch(6)
        assert (again is None) == (batch is None) == (episodes == 0)
        if batch is not None:
            assert all(torch.equal(batch[k], again[k]) for k in batch)


def test_loading_a_checkpoint_requires_paused_training_and_refreshes_features(tmp_path: Path) -> None:
    source = LiveLearnerEngine(_tiny_learner(backbone="mock_vit"))
    source.commit_episode(_episode(12, 1))
    path = source.save_checkpoint(tmp_path / "latest.pt")

    engine = LiveLearnerEngine(_tiny_learner(backbone="mock_vit", update_mode="live"))
    engine.commit_episode(_episode(12, 2))
    engine.start()
    try:
        with pytest.raises(RuntimeError, match="Pause"):
            engine.load_checkpoint(path)
        engine.pause()
        engine.load_checkpoint(path)
    finally:
        engine.stop()
    assert torch.equal(engine.buffer._features[:12], engine._encode_episode(_episode(12, 1)["frames"]))


def test_session_stores_evict_the_least_recently_used_episode() -> None:
    engine = LiveLearnerEngine(_tiny_learner(policy_type="ark", backbone="mock_levjepa", max_sessions=2))
    frame, state = np.zeros((3, 32, 32), dtype=np.uint8), np.zeros(8, dtype=np.float32)
    engine.reset_episode("a")
    engine.reset_episode("b")
    assert engine.observe_step(frame, state, session_id="a")["cache_step"] == 1
    engine.reset_episode("c")
    assert list(engine._caches) == list(engine._frame_histories) == ["a", "c"]
    engine.reset_episode("a")
    assert list(engine._caches) == list(engine._frame_histories) == ["c", "a"]
    assert engine._caches["a"].step == 0 and not engine._frame_histories["a"]


@pytest.mark.parametrize("policy_type", ["markov", "ark"])
def test_inference_runs_once_on_the_cuda_stream(policy_type: str, monkeypatch: pytest.MonkeyPatch) -> None:
    engine = LiveLearnerEngine(_tiny_learner(policy_type=policy_type))
    events: list[str] = []

    @contextmanager
    def stream(_stream: Any):
        events.append("enter")
        yield
        events.append("exit")

    monkeypatch.setattr(torch.cuda, "stream", stream)
    engine._infer_stream = SimpleNamespace(synchronize=lambda: events.append("synchronize"))
    frame, state = np.zeros((3, 32, 32), dtype=np.uint8), np.zeros(8, dtype=np.float32)
    engine.infer(frame, state)
    assert events == ["enter", "exit", "synchronize"]
    engine.observe_step(frame, state)
    assert events == ["enter", "exit", "synchronize"] * (2 if policy_type == "ark" else 1)


def test_frozen_backbone_rejects_visual_prompt_channels() -> None:
    with pytest.raises(ValueError, match="3-channel"):
        LiveLearnerEngine(_tiny_learner(backbone="mock_vit", in_channels=6))
    engine = LiveLearnerEngine(_tiny_learner(backbone="mock_vit"))
    with pytest.raises(ValueError, match="3-channel"):
        engine.vision_extractor.encode_step(np.zeros((6, 32, 32), dtype=np.uint8))


def test_learner_main_serves_the_engine_and_stops_it(monkeypatch: pytest.MonkeyPatch) -> None:
    from vpvla.services import live_learner

    calls, stopped = [], []

    def serve(args: Any, *, handler: Any, metadata: dict[str, Any]) -> None:
        calls.append((args, handler({"type": "status"}), metadata))
        raise KeyboardInterrupt

    monkeypatch.setattr(live_learner, "serve_rpc", serve)
    monkeypatch.setattr(LiveLearnerEngine, "stop", lambda self: stopped.append(True))
    with pytest.raises(KeyboardInterrupt):
        live_learner.main(
            "--device cpu --backbone tiny --image-size 32 --buffer-capacity 16 --update-mode offline "
            "--start-paused --port 4321 --unix-socket /tmp/x.sock --idle-timeout 7".split()
        )
    args, status, metadata = calls[0]
    assert (args.port, args.unix_socket, args.idle_timeout) == (4321, "/tmp/x.sock", 7)
    assert status["paused"] and stopped == [True]
    assert metadata["service"] == "live_learner" and metadata["update_mode"] == "offline"
    assert metadata["model"]["backbone"] == "tiny"


class _RunnerHarness:
    """Drives the real `run_worker` and learner engine with a fake simulator and planner."""

    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch, **config: Any) -> None:
        self.root = root
        self.cfg = run_live.LiveRunConfig(
            name="cpu", target_source="sim", backbone="tiny", image_size=32, eval_episodes=2, **config
        )
        self.seen: list[tuple[str, int]] = []
        self.first_reasons: list[str | None] = []
        monkeypatch.setattr(run_live, "ensure_headless_env", lambda: None)
        monkeypatch.setattr(run_live, "_build_planner", lambda *args, **kwargs: None)
        monkeypatch.setattr(run_live, "SimplerAdapter", lambda *args: SimpleNamespace(close=lambda: None))
        monkeypatch.setattr(run_live, "LivePolicyClient", lambda *args, **kwargs: self.client)
        monkeypatch.setattr(run_live, "evaluate_episode", self._evaluate)

    def _evaluate(self, **kwargs: Any) -> EpisodeRecord:
        ctrl, task, index = kwargs["controller"], kwargs["task_name"], kwargs["episode_id"]
        folder = kwargs["run_dir"].relative_to(self.root).parts[0]
        self.seen.append((folder, index))
        if ctrl.commit_to_learner:
            assert not self.engine.status()["paused"] and kwargs["layout_seed"] == self.cfg.train_layout_seed
            ctrl.monitor.start_episode(f"{task}/{index}", task_name=task, first_look_stats={})
            self.first_reasons.append(ctrl.monitor.check_pre_step(0, policy_version=0))
            self.client.commit_episode(**_episode(8, index))
        else:
            assert self.engine.status()["paused"] and kwargs["layout_seed"] == self.cfg.eval_layout_seed
            assert ctrl.planner is None and ctrl.monitor.cfg.mode == "always_policy"
        record = EpisodeRecord(
            f"{task}/e{kwargs['layout_seed']}/{index}",
            task,
            index,
            kwargs["layout_seed"],
            True,
            "put the carrot on the plate",
            True,
            8,
            1.0,
            controller={"autonomy_frac": 0.25},
        )
        append_episode(kwargs["run_dir"], record)
        return record

    def run(self) -> LiveLearnerEngine:
        """One worker process and its learner, resumed from `latest.pt` as the launcher does."""
        self.seen.clear()
        self.engine = LiveLearnerEngine(_tiny_learner(update_mode=self.cfg.update_mode, steps_per_block=2))
        latest = self.root / "checkpoints/latest.pt"
        if latest.exists():
            self.engine.load_checkpoint(latest)
        self.engine.pause()
        self.engine.start()
        handler = make_live_learner_handler(self.engine)
        self.client = LivePolicyClient(rpc=SimpleNamespace(call=handler, server_metadata={}, close=lambda: None))
        try:
            run_live.run_worker(
                {
                    "config": self.cfg.to_dict(),
                    "machine": asdict(MachineConfig()),
                    "endpoints": {"host": "localhost", "learner_port": 0},
                    "run_dir": str(self.root),
                }
            )
        finally:
            self.engine.stop()
        return self.engine

    def rows(self, name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (self.root / name).read_text().splitlines()]


def test_live_worker_evaluates_checkpoints_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    harness = _RunnerHarness(tmp_path, monkeypatch, max_episodes=1)
    first = harness.run()
    probe = [("eval_probes", 0), ("eval_probes", 1)]
    assert harness.seen == [*probe, ("train_rollouts", 0), *probe]
    curve = harness.rows("live_curve.jsonl")
    assert [row["train_episodes"] for row in curve] == [0, 1]
    assert curve[1]["eval_ok"] == curve[1]["eval_total"] == 2 and curve[1]["recent_autonomy_frac"] == 0.25
    assert all((tmp_path / f"checkpoints/{row['probe_tag']}.pt").is_file() for row in curve)

    resumed = harness.run()
    assert harness.seen == [] and harness.rows("live_curve.jsonl") == curve
    assert resumed.status()["grad_steps"] == first.status()["grad_steps"] == curve[1]["learner_status"]["grad_steps"]

    harness.cfg.max_episodes = 2
    harness.run()
    assert harness.seen == [("train_rollouts", 1), *probe]
    assert [row["train_episodes"] for row in harness.rows("live_curve.jsonl")] == [0, 1, 2]
    assert [row["episode_idx"] for row in harness.rows("train_episodes.jsonl")] == [0, 1]


@pytest.mark.parametrize("selector", [None, "selector.json"])
def test_offline_worker_collects_planner_demos_then_trains(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selector: str | None
) -> None:
    prefers_policy = SimpleNamespace(decide=lambda *args, **kwargs: {"p_planner": 0.0})
    monkeypatch.setattr(run_live, "TwoModelASM", SimpleNamespace(load=lambda path: prefers_policy))
    harness = _RunnerHarness(
        tmp_path,
        monkeypatch,
        update_mode="offline",
        offline_episodes=2,
        offline_train_steps=3,
        selector_path=selector,
    )
    engine = harness.run()
    assert harness.seen == [("offline_demos", 0), ("offline_demos", 1), ("eval_probes", 0), ("eval_probes", 1)]
    assert harness.first_reasons == ["seed_episode"] * 2
    assert engine.status()["grad_steps"] == 3 and engine.status()["offline_imitation_steps"] == 16
    (row,) = harness.rows("live_curve.jsonl")
    assert row["probe_tag"] == "offline_final" and row["offline_train_res"]["steps_run"] == 3
    harness.run()
    assert harness.seen == [] and harness.rows("live_curve.jsonl") == [row]


def _labelled_episode(value: int, steps: int) -> EpisodePayload:
    """Every frame, state and action holds `value`, so a sampled row names the episode it came from."""
    return EpisodePayload(
        frames=np.full((steps, 3, 8, 8), value, dtype=np.uint8),
        states=np.full((steps, 8), value, dtype=np.float32),
        actions=np.full((steps, 7), value, dtype=np.float32),
        intervened=np.ones(steps, dtype=np.bool_),
        success=True,
    )


@pytest.mark.parametrize("lengths", [(8, 8, 8), (10, 10)])
def test_full_replay_buffer_loads_into_a_larger_one(lengths: tuple[int, ...]) -> None:
    small = LiveReplayBuffer(capacity_steps=20, image_size=8)
    for value, steps in enumerate(lengths, 1):
        small.add_episode(_labelled_episode(value, steps))
    large = LiveReplayBuffer(capacity_steps=40, image_size=8)
    large.load_state_dict(small.state_dict())
    large.add_episode(_labelled_episode(9, 8))
    assert large.size == large.imitation_size == 28
    values, counts = np.unique(large.state_dict()["states"][:, 0], return_counts=True)
    expected = {1: 4, 2: 8, 3: 8, 9: 8} if len(lengths) == 3 else {1: 10, 2: 10, 9: 8}
    assert dict(zip(values.tolist(), counts.tolist(), strict=True)) == expected
    batch = large.sample_sequence_batch(64, 12)
    for state, valid in zip(batch["obs_state"][..., 0], batch["valid_mask"], strict=True):
        value = int(state[0])
        assert int(valid.sum()) == expected[value] and set(state[valid].tolist()) == {value}


def test_loading_an_older_snapshot_drops_the_rows_after_it() -> None:
    buf = LiveReplayBuffer(capacity_steps=32, image_size=8)
    buf.add_episode(_labelled_episode(1, 6))
    snapshot = buf.state_dict()
    buf.add_episode(_labelled_episode(2, 10))
    buf.load_state_dict(snapshot)
    buf.add_episode(_labelled_episode(3, 4))
    batch = buf.sample_sequence_batch(32, 12)
    for state, valid in zip(batch["obs_state"][..., 0], batch["valid_mask"], strict=True):
        assert len(set(state[valid].tolist())) == 1


def test_rejected_episode_leaves_the_replay_buffer_unchanged() -> None:
    buf = LiveReplayBuffer(capacity_steps=8, image_size=8, feature_shape=(2, 3))
    good = _labelled_episode(1, 8)
    buf.add_episode(good, features=torch.ones(8, 2, 3))
    before, features = buf.state_dict(), buf._features.clone()
    small_frames = _labelled_episode(9, 5)
    small_frames.frames = small_frames.frames[..., :4, :4]
    for episode, feats in (
        (_labelled_episode(9, 5), torch.full((5, 2, 4), 9.0)),
        (_labelled_episode(9, 5), torch.full((4, 2, 3), 9.0)),
        (_labelled_episode(9, 5), None),
        (small_frames, torch.full((5, 2, 3), 9.0)),
    ):
        with pytest.raises(ValueError, match=r"features|frames"):
            buf.add_episode(episode, features=feats)
        _assert_same_state(buf.state_dict(), before)
        assert torch.equal(buf._features, features)

    with pytest.raises(ValueError, match="features"):
        buf.reencode_features(lambda frames: torch.zeros(len(frames), 1, 3))
    assert torch.equal(buf._features, features)
    plain = LiveReplayBuffer(capacity_steps=8, image_size=8)
    plain.add_episode(good)
    with pytest.raises(ValueError, match="feature_shape"):
        plain.reencode_features(lambda frames: torch.zeros(len(frames), 2, 3))
    with pytest.raises(ValueError, match="feature_shape"):
        LiveReplayBuffer(capacity_steps=8, image_size=8).add_episode(good, features=torch.ones(8, 2, 3))


def test_restored_rows_cannot_be_sampled_before_their_features_exist() -> None:
    source = LiveReplayBuffer(capacity_steps=16, image_size=8, feature_shape=(1, 1))
    source.add_episode(_labelled_episode(5, 6), features=torch.full((6, 1, 1), 5.0))
    buf = LiveReplayBuffer(capacity_steps=16, image_size=8, feature_shape=(1, 1))
    with pytest.raises(ValueError, match="encode_episode_fn"):
        buf.load_state_dict(source.state_dict())
    assert buf.size == 0

    samples: list[dict[str, torch.Tensor]] = []
    reader = threading.Thread(target=lambda: samples.append(buf.sample_imitation_batch(4)))

    def encode(frames: np.ndarray) -> torch.Tensor:
        reader.start()
        reader.join(timeout=0.2)
        assert reader.is_alive() and not samples
        return torch.full((len(frames), 1, 1), float(frames[0, 0, 0, 0]))

    buf.load_state_dict(source.state_dict(), encode_episode_fn=encode)
    reader.join(timeout=5.0)
    assert set(samples[0]["obs_feat"].flatten().tolist()) == {5.0}


LEARNER_COMMANDS = {
    "live": (
        "--device cuda --backbone resnet34 --in-channels 3 --image-size 128 --chunk-horizon 5 --execute-steps 2 "
        "--num-tasks 1 --batch-size 256 --lr 0.0003 --steps-per-block 5 --update-mode live "
        "--batch-collect-episodes 10 --batch-train-steps 250 --start-paused --checkpoint-every-steps 0 "
        "--checkpoint-dir RUN/checkpoints --seed 0 --tf32 --use-bf16"
    ),
    "ark": (
        "--device cuda --policy-type ark --backbone resnet18 --spatial-keypoint-channels 96 --feat-noise-std 0.02 "
        "--patch-dropout 0.05 --feature-cache-device auto --vision-encode-batch-size 32 --buffer-capacity 50000 "
        "--image-size 160 --chunk-horizon 5 --execute-steps 2 --num-tasks 2 --seq-len 64 --iid-batch-size 128 "
        "--iid-loss-weight 0.5 --ark-d-model 256 --ark-layers 3 --ark-heads 8 --ark-kv-groups 2 --ark-lora-rank 16 "
        "--ark-routing-mode learned --ark-target-linear-frac 0.85 --ark-approx-weight 2.0 --ark-budget-lr 0.05 "
        "--ark-async-shift 0 --ark-async-mode exp_only --state-noise-std 0.02 --mem-lag-max 32 --mem-lag-prob 0.75 "
        "--mem-dropout 0.1 --batch-size 16 --lr 0.0003 --weight-decay 0.01 --steps-per-block 5 --update-mode live "
        "--batch-collect-episodes 10 --batch-train-steps 250 --start-paused --checkpoint-every-steps 0 "
        "--checkpoint-dir RUN/checkpoints --seed 0 --tf32 --use-bf16 --compile"
    ),
}


def _launch(kind: str, root: Path, monkeypatch: pytest.MonkeyPatch, *argv: str) -> tuple[list[list[str]], dict]:
    """Run a live runner's command line with stubbed processes. Return the server commands and the worker's job."""
    module = {"live": run_live, "ark": run_ark_live}[kind]
    machine = MachineConfig(
        simpler_python="simpler", starvla_python="starvla", sam31_python="sam", vlm_python="vlm", off_limits_gpus=[3]
    )
    guard = ["simpler", "-m", "vpvla.runner.gpu_guard"]
    servers: list[list[str]] = []
    jobs: list[dict] = []

    @contextmanager
    def owned(*_args: Any):
        with run_lock(root):
            yield root

    def popen(cmd: list[str], **_kwargs: Any) -> SimpleNamespace:
        assert cmd[:3] == guard
        servers.append(cmd[3:])
        return SimpleNamespace(poll=lambda: 0 if jobs else None)

    def worker(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        assert cmd[:-1] == [*guard, "simpler", "-m", module.__name__, "--worker-job"]
        assert kwargs["cwd"] == str(REPO_ROOT)
        # The worker inherits the run lock, so one that outlives a killed launcher still blocks a resume.
        assert len(kwargs["pass_fds"]) == 1 and kwargs["pass_fds"] == held_lock_fds()
        jobs.append(json.loads(Path(cmd[-1]).read_text()))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(MachineConfig, "resolve", lambda *_args: machine)
    monkeypatch.setattr(module, "live_run", owned)
    monkeypatch.setattr("vpvla.runner.live_runs.allocate_ports", lambda n: list(range(9000, 9000 + n)))
    monkeypatch.setattr("vpvla.runner.servers.wait_port", lambda *args, **kwargs: None)
    monkeypatch.setattr("subprocess.Popen", popen)
    monkeypatch.setattr("subprocess.run", worker)
    module.main(["--name", "demo", *argv])
    (job,) = jobs
    assert job["machine"] == asdict(machine) and job["run_dir"] == str(root)
    return servers, job


@pytest.mark.parametrize("kind", ["live", "ark"])
def test_live_launcher_commands(kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servers, job = _launch(kind, tmp_path, monkeypatch, "--task-source", "vlm")
    ends = job["endpoints"]
    expected = {
        "learner": ["starvla", "-m", "vpvla.services.live_learner"],
        "sam": ["sam", "-m", "vpvla.services.sam31"],
        "vlm": ["vlm", "-m", "vpvla.services.vlm"],
    }
    flags = {
        "learner": LEARNER_COMMANDS[kind].replace("RUN", str(tmp_path)).split(),
        "sam": ["--tf32"],
        "vlm": ["--attn", "sdpa", "--tf32"],
    }
    assert ends["host"] == "127.0.0.1" and [ends[f"{role}_port"] for role in expected] == [9000, 9001, 9002]
    assert servers == [
        [*cmd, "--port", str(ends[f"{role}_port"]), "--unix-socket", ends[f"{role}_socket"], *flags[role]]
        for role, cmd in expected.items()
    ]


@pytest.mark.parametrize("kind", ["live", "ark"])
def test_live_launcher_forwards_every_learner_setting(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = {"batch_collect_episodes": 4, "batch_train_steps": 9, "batch_size": 3}
    argv = [f"--{name.replace('_', '-')}={value}" for name, value in settings.items()]
    argv += ["--update-mode=batch", "--target-source=sim", "--no-bf16", "--seed=5", "--resume"]
    if kind == "ark":
        settings |= {"lr": 0.5, "state_noise_std": 0.125, "ark_routing_mode": "all_kv", "ark_async_layers": [0, 2]}
        argv += ["--lr=0.5", "--state-noise-std=0.125", "--ark-routing-mode=all_kv", "--ark-async-layers", "0", "2"]
        argv += ["--include-prev-action", "--no-current-vis-skip"]
    latest = tmp_path / "checkpoints/latest.pt"
    latest.parent.mkdir()
    latest.touch()

    (learner,), job = _launch(kind, tmp_path, monkeypatch, *argv)
    config, received = job["config"], vars(build_learner_argparser().parse_args(learner[3:]))
    assert config | settings == config
    shared = config.keys() & received.keys()
    assert settings.keys() <= shared and {key: received[key] for key in shared} == {key: config[key] for key in shared}
    assert received["use_bf16"] is False and received["compile"] is config["compile_model"]
    assert received["resume_from"] == str(latest) and received["start_paused"]


def test_live_launcher_starts_sam_only_for_camera_targets_and_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for number, (kind, argv, expected) in enumerate(
        [
            ("live", [], True),
            ("live", ["--target-source=sim"], False),
            ("live", ["--target-source=sim", "--use-visual-prompts"], True),
            ("ark", [], True),
            ("ark", ["--target-source=sim", "--probe=blackout"], False),
            ("ark", ["--target-source=sim", "--probe=cue_flash"], True),
        ],
        start=1,
    ):
        servers, job = _launch(kind, tmp_path, monkeypatch, *argv)
        assert [cmd[0] for cmd in servers] == (["starvla", "sam"] if expected else ["starvla"])
        assert ("sam_port" in job["endpoints"]) == expected
        # Every attempt has its own logs, so a resumed run keeps the trace that explains the interruption.
        assert len(list(tmp_path.glob("logs/*/live_learner.log"))) == number


@pytest.mark.parametrize("kind", ["live", "ark"])
def test_command_line_defaults_are_the_config_defaults(
    kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = {"live": run_live.LiveRunConfig, "ark": run_ark_live.ArkLiveRunConfig}[kind]
    assert _launch(kind, tmp_path, monkeypatch)[1]["config"] == config("demo").to_dict()
    assert config("demo").execute_steps == 2

    argv = ["--selector=gate.json", "--no-bf16", "--minutes=2.5", "--tasks", "PutSpoonOnTableClothInScene-v0"]
    changes = {
        "selector_path": "gate.json",
        "use_bf16": False,
        "minutes": 2.5,
        "tasks": ["PutSpoonOnTableClothInScene-v0"],
    }
    if kind == "live":
        argv += ["--compile"]
        changes |= {"compile_model": True}
    else:
        argv += ["--no-compile", "--no-causal-eval", "--probe=cue_flash", "--uncertainty-threshold=0.5"]
        changes |= {"compile_model": False, "run_causal_eval": False, "probe": "cue_flash", "shared_task_id": True}
        changes |= {"uncertainty_threshold": 0.5}
    assert _launch(kind, tmp_path, monkeypatch, *argv)[1]["config"] == config("demo", **changes).to_dict()


def test_live_suite_option_selects_its_tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def tasks(*argv: str) -> list[str]:
        return _launch("live", tmp_path, monkeypatch, *argv)[1]["config"]["tasks"]

    assert tasks("--suite", "simpler") == list(suite_tasks("simpler"))
    chosen = "PutSpoonOnTableClothInScene-v0"
    assert tasks("--suite", "simpler", "--tasks", chosen) == [chosen]


@pytest.mark.parametrize("config", [run_live.LiveRunConfig, run_ark_live.ArkLiveRunConfig])
@pytest.mark.parametrize("field", ["batch_collect_episodes", "batch_train_steps"])
def test_batch_schedule_must_be_positive(config: Any, field: str) -> None:
    with pytest.raises(ValueError, match=field):
        validate_live(config("demo", update_mode="batch", **{field: 0}), MachineConfig())


@pytest.mark.parametrize("config", [run_live.LiveRunConfig, run_ark_live.ArkLiveRunConfig])
def test_data_ratio_is_rejected_but_older_configs_load(config: Any) -> None:
    saved = config("demo").to_dict()
    assert saved["new_data_ratio"] is None
    validate_live(config.from_dict(saved), MachineConfig())
    with pytest.raises(ValueError, match="new_data_ratio"):
        validate_live(config.from_dict({**saved, "new_data_ratio": 0.25}), MachineConfig())


def test_live_planner_needs_no_detector_with_simulator_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(run_live, "MPlibPlanner", lambda **kwargs: SimpleNamespace())
    monkeypatch.setattr("vpvla.controllers.motion.RobotSpheres", lambda **kwargs: None)
    planner = run_live._build_planner(run_live.LiveRunConfig("demo", target_source="sim"), {"host": "localhost"})
    assert isinstance(planner.task_planner, RuleTaskPlanner) and planner.localizer.target_source == "sim"
