"""Unit and end-to-end RPC concurrency tests for Human-Free Live Imitation (CPU-only, fast)."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from experiments.live_imitation.plot_live import plot_live_summary
from experiments.live_imitation.run_live import main as run_live_main
from vpvla.controllers import (
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    CameraObservation,
    InterventionConfig,
    InterventionMonitor,
    LiveImitationController,
    LivePolicyClient,
    MotionExecutor,
    ObjectLocalizer,
    Observation,
    PickAndPlaceController,
    PlanResult,
    RobotState,
    RuleTaskPlanner,
    SimTruth,
    StepAction,
    SuccessModel,
    TwoModelASM,
)
from vpvla.live import (
    EpisodePayload,
    LiveDiffusionConfig,
    LiveDiffusionPolicy,
    LiveReplayBuffer,
)
from vpvla.services.live_learner import (
    LiveLearnerConfig,
    LiveLearnerEngine,
    make_live_learner_handler,
    run_benchmark,
)
from vpvla.services.rpc import RpcServer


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
    def segment(self, *args: Any, **kwargs: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return np.zeros((0, 64, 64), dtype=bool), np.zeros((0, 4)), np.zeros((0,))


def _make_obs(
    *,
    ee_xyz: tuple[float, float, float] = (0.15, 0.0, 0.15),
    finger_mean: float = 0.037,
    instruction: str = "put the carrot on the plate",
    sim_truth: SimTruth | None = None,
) -> Observation:
    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    depth = np.full((64, 64), 0.5, dtype=np.float64)
    cam = CameraObservation(
        rgb=rgb,
        depth=depth,
        intrinsic=np.array([[100.0, 0.0, 32.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]]),
        base_from_cam=np.eye(4),
    )
    pose = np.array([*ee_xyz, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    robot = RobotState(
        qpos=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, finger_mean, finger_mean], dtype=np.float64),
        target_pose=pose.copy(),
        ee_pose=pose.copy(),
        finger_mean=finger_mean,
    )
    return Observation(rgb=rgb, camera=cam, robot=robot, instruction=instruction, sim_truth=sim_truth)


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
    act_open = StepAction.hold(GRIPPER_OPEN)
    assert mon.check_policy_step(obs, act_open, step_idx=1, chunk_std=0.05, policy_version=5) == "high_uncertainty"

    # 3. Stagnation trigger
    mon_stall = InterventionMonitor(
        InterventionConfig(
            mode="progress_watchdog", seed_episodes=0, min_policy_version=0, stall_window=4, uncertainty_threshold=0.0
        )
    )
    mon_stall.start_episode("t/stall")
    reasons = [
        mon_stall.check_policy_step(
            _make_obs(ee_xyz=(0.2, 0.0, 0.15)), act_open, step_idx=i, chunk_std=0.0, policy_version=5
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
            act_open,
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
    act_close = StepAction.hold(GRIPPER_CLOSED)
    obs_empty = _make_obs(finger_mean=0.005)
    assert mon_mg.check_policy_step(obs_empty, act_close, step_idx=0, chunk_std=0.0, policy_version=5) is None
    assert mon_mg.check_policy_step(obs_empty, act_close, step_idx=1, chunk_std=0.0, policy_version=5) is None
    assert mon_mg.check_policy_step(obs_empty, act_open, step_idx=2, chunk_std=0.0, policy_version=5) is None
    assert mon_mg.check_policy_step(obs_empty, act_close, step_idx=3, chunk_std=0.0, policy_version=5) is None
    assert mon_mg.check_policy_step(obs_empty, act_close, step_idx=4, chunk_std=0.0, policy_version=5) == "missed_grasp"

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

    # Checkpoint atomic save & resume parity via LiveLearnerEngine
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


def test_live_learner_end_to_end_rpc_concurrency() -> None:
    """Spin up live learner RPC server on Unix socket and verify concurrent training + live inference."""
    sock_dir = Path(tempfile.mkdtemp(prefix="vpvla_t_", dir="/tmp"))
    sock_path = sock_dir / "li.sock"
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

    srv = RpcServer(
        handler=make_live_learner_handler(engine),
        unix_socket=sock_path,
        use_shm=False,
        metadata={"service": "live_learner"},
    )
    loop = asyncio.new_event_loop()
    server_task_holder: dict[str, Any] = {}

    def _run_srv() -> None:
        asyncio.set_event_loop(loop)
        task = loop.create_task(srv.run())
        server_task_holder["task"] = task
        try:
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            pass

    t = threading.Thread(target=_run_srv, daemon=True)
    t.start()
    deadline = time.monotonic() + 10.0
    while not sock_path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sock_path.exists()

    client = LivePolicyClient(unix_socket=str(sock_path), use_shm=False)
    try:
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
    finally:
        client.close()
        engine.stop()
        if "task" in server_task_holder:
            loop.call_soon_threadsafe(server_task_holder["task"].cancel)
        t.join(timeout=5.0)
        loop.close()
        shutil.rmtree(sock_dir, ignore_errors=True)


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
    pdf, png = plot_live_summary([rdir], tmp_path / "summary")
    assert pdf.is_file() and png.is_file()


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
