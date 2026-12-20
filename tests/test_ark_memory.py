"""Unit, mathematical-parity, gradient-isolation, and stateful RPC tests for Ark episodic memory."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from experiments.ark_memory.memory_probes import (
    BlackoutTransform,
    CueFlashTransform,
    TwoPlatesRuleTaskPlanner,
    make_routing_override_fn,
)
from vpvla.controllers.base import CameraObservation, Observation, RobotState
from vpvla.controllers.live_imitation import LivePolicyClient
from vpvla.controllers.perception import LocatedObject
from vpvla.controllers.planner import PickAndPlaceController
from vpvla.controllers.task_planners import MoveStep, MultiStepRuleTaskPlanner
from vpvla.live.ark import ArkConfig, ArkStack
from vpvla.live.ark_policy import ArkTemporalDiffusionConfig, ArkTemporalDiffusionPolicy
from vpvla.live.buffer import EpisodePayload, LiveReplayBuffer
from vpvla.live.network import LiveDiffusionConfig
from vpvla.services.live_learner import LiveLearnerConfig, LiveLearnerEngine, make_live_learner_handler
from vpvla.services.rpc import RpcServer


def _tiny_ark_cfg(**overrides) -> ArkConfig:
    defaults = dict(
        d_model=64,
        num_layers=2,
        num_heads=4,
        num_kv_groups=2,
        lora_rank=8,
        target_linear_frac=0.85,
        num_sampled_queries=4,
    )
    defaults.update(overrides)
    return ArkConfig(**defaults)


def _tiny_policy_cfg(**ark_overrides) -> ArkTemporalDiffusionConfig:
    return ArkTemporalDiffusionConfig(
        vision=LiveDiffusionConfig(
            image_size=32,
            in_channels=3,
            backbone="tiny",
            base_channels=8,
            embed_dim=32,
            denoiser_width=64,
            denoiser_blocks=2,
            fourier_dim=16,
            chunk_horizon=5,
            execute_steps=2,
            noise_levels=4,
            color_jitter=False,
        ),
        ark=_tiny_ark_cfg(**ark_overrides),
        seq_len=8,
    )


@pytest.mark.parametrize(
    "pattern",
    ["learned", "all_kv", "all_linear", "alternating", "first_only", "last_only", "random_per_layer"],
)
def test_ark_sequence_matches_step_decode_exact(pattern: str) -> None:
    """Exact numerical parity (< 1e-5 fp32) between parallel `forward_sequence` and `step_decode`."""
    torch.manual_seed(42)
    cfg = _tiny_ark_cfg(routing_mode="learned")
    stack = ArkStack(cfg).eval()
    # Give non-zero LoRA weights so the linear-branch QK-LoRA path is actively exercised
    with torch.no_grad():
        for blk in stack.blocks:
            blk.mixer.lora_q_b.weight.normal_(0.0, 0.1)
            blk.mixer.lora_k_b.weight.normal_(0.0, 0.1)
            blk.mixer.w_f.weight.normal_(0.0, 0.2)

    b, t_len, d = 2, 13, cfg.d_model
    x = torch.randn((b, t_len, d), dtype=torch.float32)

    override_seq: object
    if pattern == "learned":
        override_seq = None
    elif pattern == "all_kv":
        override_seq = "all_kv"
    elif pattern == "all_linear":
        override_seq = "all_linear"
    elif pattern == "alternating":
        m = torch.zeros((b, cfg.num_layers, t_len, cfg.num_kv_groups), dtype=torch.bool)
        m[:, :, ::2, :] = True
        override_seq = m
    elif pattern == "first_only":
        m = torch.zeros((b, cfg.num_layers, t_len, cfg.num_kv_groups), dtype=torch.bool)
        m[:, :, 0, :] = True
        override_seq = m
    elif pattern == "last_only":
        m = torch.zeros((b, cfg.num_layers, t_len, cfg.num_kv_groups), dtype=torch.bool)
        m[:, :, -1, :] = True
        override_seq = m
    else:
        override_seq = torch.rand((b, cfg.num_layers, t_len, cfg.num_kv_groups)) > 0.65

    with torch.no_grad():
        seq_out, _ = stack.forward_sequence(x, routing_override=override_seq, compute_router_loss=False)

        cache = stack.init_cache(batch_size=b, device="cpu")
        step_outs = []
        for t in range(t_len):
            step_ov = override_seq[:, :, t, :] if isinstance(override_seq, torch.Tensor) else override_seq
            out_t, _ = stack.step_decode(x[:, t], cache, routing_override=step_ov)
            step_outs.append(out_t)
        dec_out = torch.stack(step_outs, dim=1)

    max_diff = float(torch.max(torch.abs(seq_out - dec_out)).item())
    assert max_diff < 1e-5, f"Parity failed for pattern={pattern}: max_diff={max_diff:.3e}"


def test_ark_padding_and_causality() -> None:
    """Future tokens and right-padded garbage tokens must never influence earlier valid outputs."""
    torch.manual_seed(7)
    cfg = _tiny_ark_cfg()
    stack = ArkStack(cfg).eval()
    x1 = torch.randn((2, 10, cfg.d_model))
    x2 = x1.clone()
    x2[:, 6:, :] = torch.randn((2, 4, cfg.d_model)) * 50.0
    valid = torch.ones((2, 10), dtype=torch.bool)
    valid[0, 6:] = False
    valid[1, 6:] = False

    with torch.no_grad():
        out1, _ = stack.forward_sequence(x1, valid_mask=valid, compute_router_loss=False)
        out2, _ = stack.forward_sequence(x2, valid_mask=valid, compute_router_loss=False)

    assert float(torch.max(torch.abs(out1[:, :6] - out2[:, :6])).item()) == 0.0
    assert float(torch.max(torch.abs(out1[:, 6:])).item()) == 0.0


def test_ark_gradient_isolation() -> None:
    """Ark Section 3.2: diffusion loss must give 0 grad to router; router loss must give 0 grad to backbone."""
    torch.manual_seed(11)
    policy = ArkTemporalDiffusionPolicy(_tiny_policy_cfg()).train()
    router_param_ids = {id(p) for p in policy.ark.router_parameters()}
    assert len(router_param_ids) == 2 * policy.cfg.ark.num_layers * 1  # weight + bias per layer

    b, t_len = 2, 8
    obs_rgb = torch.randint(0, 255, (b, t_len, 3, 32, 32), dtype=torch.uint8)
    obs_state = torch.randn((b, t_len, 8)) * 0.1
    prev_act = torch.randn((b, t_len, 7)) * 0.01
    valid_mask = torch.ones((b, t_len), dtype=torch.bool)

    # 1. Verify router_loss alone touches ONLY router params
    policy.zero_grad(set_to_none=True)
    vis = policy._encode_frames(obs_rgb)
    tokens = policy._build_step_tokens(vis, policy.normalizer.normalize_state(obs_state), prev_act, None)
    _, aux = policy.ark.forward_sequence(tokens, valid_mask, compute_router_loss=True, update_budget_dual=False)
    aux["router_loss"].backward()

    router_grad_norm = sum(
        float(p.grad.abs().sum().item()) for p in policy.ark.router_parameters() if p.grad is not None
    )
    backbone_grad_norm = sum(
        float(p.grad.abs().sum().item())
        for p in policy.parameters()
        if id(p) not in router_param_ids and p.grad is not None
    )
    assert router_grad_norm > 0.0
    assert backbone_grad_norm == 0.0

    # 2. Verify diffusion-only loss (without router_loss) gives 0 grad to router params
    policy.zero_grad(set_to_none=True)
    vis = policy._encode_frames(obs_rgb)
    tokens = policy._build_step_tokens(vis, policy.normalizer.normalize_state(obs_state), prev_act, None)
    mem, _ = policy.ark.forward_sequence(tokens, valid_mask, compute_router_loss=False)
    diff_dummy = (mem**2).mean()
    diff_dummy.backward()
    for p in policy.ark.router_parameters():
        assert p.grad is None or float(p.grad.abs().sum().item()) == 0.0

    # 3. Verify T=1 i.i.d. visual-anchor co-batch works cleanly and preserves strict gradient isolation
    policy.zero_grad(set_to_none=True)
    iid_batch = {
        "obs_rgb": torch.randint(0, 255, (4, 3, 32, 32), dtype=torch.uint8),
        "obs_state": torch.randn((4, 8)) * 0.1,
        "actions": torch.randn((4, 5, 7)) * 0.01,
        "chunk_mask": torch.ones((4, 5)),
    }
    total_loss, m = policy.compute_loss(
        obs_rgb,
        obs_state,
        torch.randn((b, t_len, 5, 7)) * 0.01,
        torch.ones((b, t_len, 5)),
        valid_mask,
        iid_batch=iid_batch,
        iid_loss_weight=0.5,
    )
    assert m["iid_diffusion_loss"] > 0.0
    total_loss.backward()
    assert sum(float(p.grad.abs().sum().item()) for p in policy.ark.router_parameters() if p.grad is not None) > 0.0


def test_ark_budget_dual_convergence_and_checkpoint() -> None:
    """Router dual budget weight should drive realized linear fraction near c_lin^* and persist in state_dict."""
    torch.manual_seed(3)
    cfg = _tiny_ark_cfg(target_linear_frac=0.85, approx_loss_weight=0.2, budget_lr=1.5, budget_lambda_init=2.0)
    stack = ArkStack(cfg).train()
    opt = torch.optim.Adam(stack.router_parameters(), lr=5e-2)
    x = torch.randn((4, 16, cfg.d_model))

    realized = 0.0
    for _ in range(120):
        opt.zero_grad(set_to_none=True)
        _, aux = stack.forward_sequence(x, compute_router_loss=True, update_budget_dual=True)
        aux["router_loss"].backward()
        opt.step()
        realized = float(aux["realized_linear_frac"].item())

    assert 0.78 <= realized <= 0.98, f"Expected linear fraction near 0.85, got {realized:.3f}"
    assert 0.0 <= float(stack.budget_lambda.item()) <= cfg.budget_lambda_max

    sd = stack.state_dict()
    reloaded = ArkStack(cfg)
    reloaded.load_state_dict(sd)
    assert float(reloaded.budget_lambda.item()) == pytest.approx(float(stack.budget_lambda.item()))
    assert float(reloaded.budget_ema.item()) == pytest.approx(float(stack.budget_ema.item()))


def test_ark_causal_rerouting_and_memory_footprint() -> None:
    """Verify decode-time causal overrides change carried KV scalars and outputs cleanly."""
    torch.manual_seed(9)
    cfg = _tiny_ark_cfg(routing_mode="learned")
    stack = ArkStack(cfg).eval()
    xs = torch.randn((20, 1, cfg.d_model))

    outputs: dict[str, torch.Tensor] = {}
    carried: dict[str, dict[str, int]] = {}
    for mode in ("all_kv", "all_linear", "drop_keyframes", "keep_only_keyframes"):
        ov_fn = make_routing_override_fn(mode, keyframe_steps=(0, 5))
        cache = stack.init_cache(batch_size=1, device="cpu")
        with torch.no_grad():
            for t in range(20):
                ov = ov_fn(t) if ov_fn is not None else None
                out_t, _ = stack.step_decode(xs[t], cache, routing_override=ov)
        outputs[mode] = out_t
        carried[mode] = cache.carried_scalars()

    assert carried["all_linear"]["kv"] == 0
    assert carried["keep_only_keyframes"]["retained_entries"] == 5 * cfg.num_layers * cfg.num_kv_groups
    assert carried["all_kv"]["retained_entries"] == 20 * cfg.num_layers * cfg.num_kv_groups
    assert carried["keep_only_keyframes"]["kv"] < carried["all_kv"]["kv"]
    assert float(torch.max(torch.abs(outputs["all_kv"] - outputs["all_linear"])).item()) > 1e-4


def test_sequence_buffer_episode_isolation_and_ring_wrap() -> None:
    """Sequence sampling must never cross episode boundaries even after ring wrap-around."""
    buf = LiveReplayBuffer(capacity_steps=25, image_channels=3, image_size=8, chunk_horizon=4, seed=0)

    # Write 4 episodes totaling 40 steps into capacity=25 so episodes 0 & 1 are overwritten / truncated
    for ep_idx in range(1, 5):
        t = 10
        frames = np.zeros((t, 3, 8, 8), dtype=np.uint8)
        frames[:, 0, :, :] = ep_idx  # channel 0 encodes ground-truth episode ID
        frames[:, 1, :, :] = np.arange(t, dtype=np.uint8)[:, None, None]  # channel 1 encodes step_in_ep
        states = np.full((t, 8), float(ep_idx), dtype=np.float32)
        actions = np.arange(t * 7, dtype=np.float32).reshape(t, 7) * 1e-3 + ep_idx * 0.01
        intervened = np.array([False, False, False, True, True, True, True, True, True, True], dtype=np.bool_)
        buf.add_episode(
            EpisodePayload(
                frames=frames,
                states=states,
                actions=actions,
                intervened=intervened,
                success=True,
                task_id=ep_idx % 2,
            )
        )

    batch = buf.sample_sequence_batch(batch_size=24, seq_len=12, device="cpu")
    assert batch is not None
    obs_rgb = batch["obs_rgb"].numpy()
    valid = batch["valid_mask"].numpy()
    cmask = batch["chunk_mask"].numpy()
    prev_a = batch["prev_actions"].numpy()
    acts = batch["actions"].numpy()

    for i in range(24):
        v_idx = np.flatnonzero(valid[i])
        assert len(v_idx) >= 1
        # Left-aligned valid prefix
        assert np.array_equal(v_idx, np.arange(len(v_idx)))
        ep_ids = obs_rgb[i, v_idx, 0, 0, 0]
        steps = obs_rgb[i, v_idx, 1, 0, 0].astype(int)
        # Strict single-episode isolation & consecutive step order
        assert len(set(ep_ids.tolist())) == 1
        assert np.array_equal(np.diff(steps), np.ones(len(steps) - 1, dtype=int))
        # Policy steps (step < 3) must have valid_mask=True and chunk_mask=0.0
        ep_num = int(ep_ids[0])
        for pos, stp in enumerate(steps):
            if stp < 3:
                assert float(cmask[i, pos].sum()) == 0.0
            else:
                assert float(cmask[i, pos].sum()) > 0.0
            if stp == 0:
                assert np.allclose(prev_a[i, pos], 0.0)
            else:
                expected_prev = np.arange((stp - 1) * 7, stp * 7, dtype=np.float32) * 1e-3 + ep_num * 0.01
                assert np.allclose(prev_a[i, pos], expected_prev, atol=1e-6)
                if pos > 0 and stp - 1 >= 3:
                    assert np.allclose(prev_a[i, pos], acts[i, pos - 1, 0], atol=1e-6)
        # Padded tail must be zero-masked
        if len(v_idx) < 12:
            assert float(cmask[i, len(v_idx) :].sum()) == 0.0

    # Checkpoint state_dict round-trip
    snap = buf.state_dict()
    buf2 = LiveReplayBuffer(capacity_steps=25, image_channels=3, image_size=8, chunk_horizon=4, seed=1)
    buf2.load_state_dict(snap)
    batch2 = buf2.sample_sequence_batch(batch_size=4, seq_len=8, device="cpu")
    assert batch2 is not None and batch2["obs_rgb"].shape == (4, 8, 3, 8, 8)


def test_ark_live_learner_stateful_rpc_and_checkpoint(tmp_path: Path) -> None:
    """End-to-end stateful Ark RPC server test: reset_episode, observe_step, infer, train, checkpoint."""
    cfg = LiveLearnerConfig(
        model=_tiny_policy_cfg().vision,
        policy_type="ark",
        ark=_tiny_ark_cfg(),
        seq_len=8,
        device="cpu",
        use_bf16=False,
        batch_size=2,
        steps_per_block=2,
        min_imitation_steps=4,
        buffer_capacity=128,
        update_mode="batch",
        checkpoint_dir=str(tmp_path / "ckpts"),
    )
    engine = LiveLearnerEngine(cfg)
    sock_dir = Path(tempfile.mkdtemp(prefix="vpvla_ark_t_", dir="/tmp"))
    sock_path = sock_dir / "ark.sock"
    server = RpcServer(handler=make_live_learner_handler(engine), unix_socket=sock_path, use_shm=False)
    loop = asyncio.new_event_loop()
    holder: dict[str, Any] = {}

    def _run_srv() -> None:
        asyncio.set_event_loop(loop)
        task = loop.create_task(server.run())
        holder["task"] = task
        try:
            loop.run_until_complete(task)
        except asyncio.CancelledError:
            pass

    thread = threading.Thread(target=_run_srv, daemon=True)
    thread.start()
    deadline = time.monotonic() + 10.0
    while not sock_path.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert sock_path.exists()

    client = LivePolicyClient(unix_socket=str(sock_path), use_shm=False)
    try:
        rng = np.random.default_rng(0)
        ep_t = 12
        commit = client.commit_episode(
            frames=rng.integers(0, 255, size=(ep_t, 3, 32, 32), dtype=np.uint8),
            states=rng.standard_normal((ep_t, 8)).astype(np.float32) * 0.1,
            actions=rng.standard_normal((ep_t, 7)).astype(np.float32) * 0.01,
            intervened=np.ones(ep_t, dtype=np.bool_),
            success=True,
        )
        assert commit["imitation_steps_added"] == ep_t

        tr = client.train_steps(3)
        assert tr["steps_run"] == 3 and tr["policy_version"] >= 1

        st = client.status()
        assert st["policy_type"] == "ark"
        assert "ark" in st and 0.0 <= st["ark"]["realized_linear_frac"] <= 1.0

        # Stateful episode decode sequence: reset -> infer -> observe_step -> infer(override)
        client.reset_episode("ep_test")
        rgb = rng.integers(0, 255, size=(3, 32, 32), dtype=np.uint8)
        state = np.zeros(8, dtype=np.float32)
        r1 = client.infer(rgb, state, session_id="ep_test", prev_action=np.zeros(7, dtype=np.float32))
        assert r1["action_chunk"].shape == (5, 7)
        assert r1["cache_step"] == 1

        r2 = client.observe_step(rgb, state, session_id="ep_test", prev_action=r1["action_chunk"][0])
        assert r2["cache_step"] == 2

        r3 = client.infer(rgb, state, session_id="ep_test", routing_override="all_kv")
        assert r3["cache_step"] == 3
        assert r3["kv_retained_frac"] == pytest.approx(1.0)

        ckpt_file = str(tmp_path / "ckpts" / "test.pt")
        client.save_checkpoint(ckpt_file, include_buffer=True)
        loaded = client.load_checkpoint(ckpt_file, load_buffer=True)
        assert loaded["grad_steps"] == 3
    finally:
        client.close()
        if "task" in holder:
            loop.call_soon_threadsafe(holder["task"].cancel)
        thread.join(timeout=5.0)
        loop.close()
        shutil.rmtree(sock_dir, ignore_errors=True)


def test_multistep_rule_planner_probes_and_takeover_advance() -> None:
    """Verify MultiStepRuleTaskPlanner, CueFlash/Blackout probes, and multi-step takeover skip."""
    mp = MultiStepRuleTaskPlanner()
    p2 = mp.plan("k", "put the spoon on the towel and the carrot on the plate", np.zeros((32, 32, 3), dtype=np.uint8))
    assert p2.feasible and [(s.object_name, s.target_name) for s in p2.steps] == [
        ("spoon", "towel"),
        ("carrot", "plate"),
    ]

    p3 = mp.plan(
        "k",
        "put the spoon on the towel, the carrot on the plate, and the green cube on the yellow cube",
        np.zeros((32, 32, 3), dtype=np.uint8),
    )
    assert p3.feasible and len(p3.steps) == 3

    # Fake SAM returning two distinct plate masks at different depths
    class _FakeSAM:
        def segment(self, rgb: np.ndarray, prompt: str, threshold: float = 0.5) -> dict:
            m_near = np.zeros(rgb.shape[:2], dtype=bool)
            m_far = np.zeros(rgb.shape[:2], dtype=bool)
            m_near[40:55, 10:25] = True  # closer plate
            m_far[5:20, 40:55] = True  # farther plate
            return {"masks": [m_near, m_far], "scores": [0.95, 0.92]}

    rgb64 = np.full((64, 64, 3), 100, dtype=np.uint8)
    depth64 = np.full((64, 64), 0.9, dtype=np.float32)
    depth64[40:55, 10:25] = 0.55  # closer depth
    depth64[5:20, 40:55] = 0.95  # farther depth
    obs_near = Observation(
        rgb=rgb64,
        instruction="put the carrot on the plate that is closer to the camera",
        camera=CameraObservation(rgb=rgb64, depth=depth64, intrinsic=np.eye(3), base_from_cam=np.eye(4)),
        robot=RobotState(qpos=np.zeros(8), ee_pose=np.zeros(7), target_pose=np.zeros(7), finger_mean=0.03),
    )
    tp = TwoPlatesRuleTaskPlanner(_FakeSAM())
    tp.observe(obs_near)
    plan_near = tp.plan("e0", obs_near.instruction, rgb64)
    assert plan_near.feasible and plan_near.steps[0].target_point is not None
    assert plan_near.steps[0].target_point[1] > 35.0  # chose closer plate!

    # CueFlash modifies only steps < 5
    cue = CueFlashTransform(cue_steps=5, sam_client=_FakeSAM(), task_planner=tp)
    cue.reset("e0", obs_near.instruction)
    base_chw = np.full((3, 32, 32), 100, dtype=np.uint8)
    f0 = cue(obs_near, base_chw, 0)
    f5 = cue(obs_near, base_chw, 5)
    assert not np.array_equal(f0, base_chw)
    assert np.array_equal(f5, base_chw)

    # Blackout zeroes only [12, 24)
    blk = BlackoutTransform(start_step=12, end_step=24)
    assert np.array_equal(blk(obs_near, base_chw, 11), base_chw)
    assert int(blk(obs_near, base_chw, 15).sum()) == 0
    assert np.array_equal(blk(obs_near, base_chw, 24), base_chw)

    # Multi-step takeover skips already-completed subtask 0 (spoon already on towel)
    class _StubMotion:
        planner = None
        gripper = 1.0

        def reset_state(self) -> None: ...
        def obstacle_view(self, *_a, **_kw):
            return None

    class _StubLocalizer:
        sam_model = None

        def locate(self, _obs, _view, name: str | None, _which: str, **_kw) -> LocatedObject | None:
            coords = {
                "spoon": np.array([0.10, 0.05]),
                "towel": np.array([0.11, 0.06]),  # within 0.065m -> completed!
                "carrot": np.array([-0.10, -0.10]),
                "plate": np.array([0.20, 0.20]),
            }
            if name in coords:
                return LocatedObject(center=coords[name], top=0.05, bottom=0.0)
            return None

    ctrl = PickAndPlaceController(_StubMotion(), _StubLocalizer(), task_planner=mp)  # type: ignore[arg-type]
    ctrl.steps = [MoveStep("spoon", "towel"), MoveStep("carrot", "plate")]
    ctrl.step_index = 0
    assert ctrl._advance_completed_steps(obs_near) == 1


@pytest.mark.parametrize("async_mode", ["exp_only", "full_mixer"])
@pytest.mark.parametrize("async_shift", [1, 2])
@pytest.mark.parametrize("pattern", ["learned", "all_kv", "all_linear", "alternating", "first_only", "random_per_layer"])
def test_async_ark_sequence_matches_step_decode_exact(async_mode: str, async_shift: int, pattern: str) -> None:
    """Exact fp32 parity (< 1e-5) for Async-Ark (`exp_only`) and full-mixer Async Attention (`full_mixer`)."""
    torch.manual_seed(123)
    cfg = _tiny_ark_cfg(
        num_layers=3,
        routing_mode="learned",
        async_shift=async_shift,
        async_mode=async_mode,
        async_layers=(1, 2) if async_shift == 2 else None,
    )
    # Verify JSON/dict round-trip preserves async fields cleanly
    rt = ArkConfig.from_dict(cfg.to_dict())
    assert rt == cfg

    stack = ArkStack(cfg).eval()
    with torch.no_grad():
        for blk in stack.blocks:
            blk.mixer.lora_q_b.weight.normal_(0.0, 0.1)
            blk.mixer.lora_k_b.weight.normal_(0.0, 0.1)
            blk.mixer.w_f.weight.normal_(0.0, 0.2)

    b, t_len, d = 2, 11, cfg.d_model
    x = torch.randn((b, t_len, d), dtype=torch.float32)

    override_seq: object
    if pattern == "learned":
        override_seq = None
    elif pattern == "all_kv":
        override_seq = "all_kv"
    elif pattern == "all_linear":
        override_seq = "all_linear"
    elif pattern == "alternating":
        m = torch.zeros((b, cfg.num_layers, t_len, cfg.num_kv_groups), dtype=torch.bool)
        m[:, :, ::2, :] = True
        override_seq = m
    elif pattern == "first_only":
        m = torch.zeros((b, cfg.num_layers, t_len, cfg.num_kv_groups), dtype=torch.bool)
        m[:, :, 0, :] = True
        override_seq = m
    else:
        override_seq = torch.rand((b, cfg.num_layers, t_len, cfg.num_kv_groups)) > 0.6

    with torch.no_grad():
        seq_out, _ = stack.forward_sequence(x, routing_override=override_seq, compute_router_loss=False)
        assert torch.isfinite(seq_out).all()

        cache = stack.init_cache(batch_size=b, device="cpu")
        step_outs = []
        for t in range(t_len):
            step_ov = override_seq[:, :, t, :] if isinstance(override_seq, torch.Tensor) else override_seq
            out_t, _ = stack.step_decode(x[:, t], cache, routing_override=step_ov)
            assert torch.isfinite(out_t).all()
            step_outs.append(out_t)
        dec_out = torch.stack(step_outs, dim=1)

        # Confirm T=1 edge case (both branches empty when all_kv & async_shift >= 1) never produces NaN
        out_t1, _ = stack.forward_sequence(x[:, :1], routing_override="all_kv", compute_router_loss=False)
        assert torch.isfinite(out_t1).all()

    max_diff = float(torch.max(torch.abs(seq_out - dec_out)).item())
    assert max_diff < 1e-5, f"Async parity failed ({async_mode}, n={async_shift}, {pattern}): max_diff={max_diff:.3e}"


@pytest.mark.parametrize("async_mode", ["exp_only", "full_mixer"])
def test_async_ark_causality_padding_and_nontrivial_shift(async_mode: str) -> None:
    """Async attention must preserve strict causality, zero padding leakage, and differ from sync."""
    torch.manual_seed(31)
    sync_cfg = _tiny_ark_cfg(num_layers=2, async_shift=0, async_mode=async_mode)
    async_cfg = _tiny_ark_cfg(num_layers=2, async_shift=1, async_mode=async_mode)
    sync_stack = ArkStack(sync_cfg).eval()
    async_stack = ArkStack(async_cfg).eval()
    async_stack.load_state_dict(sync_stack.state_dict())

    x1 = torch.randn((2, 9, sync_cfg.d_model))
    x2 = x1.clone()
    x2[:, 5:, :] = torch.randn((2, 4, sync_cfg.d_model)) * 25.0
    valid = torch.ones((2, 9), dtype=torch.bool)
    valid[:, 5:] = False

    with torch.no_grad():
        a1, _ = async_stack.forward_sequence(x1, valid_mask=valid, routing_override="all_kv", compute_router_loss=False)
        a2, _ = async_stack.forward_sequence(x2, valid_mask=valid, routing_override="all_kv", compute_router_loss=False)
        s1, _ = sync_stack.forward_sequence(x1, valid_mask=valid, routing_override="all_kv", compute_router_loss=False)

    assert float(torch.max(torch.abs(a1[:, :5] - a2[:, :5])).item()) == 0.0
    assert float(torch.max(torch.abs(a1[:, 5:])).item()) == 0.0
    assert float(torch.max(torch.abs(a1[:, :5] - s1[:, :5])).item()) > 1e-3


@pytest.mark.parametrize("backbone", ["mock_vit", "mock_levjepa"])
@pytest.mark.parametrize("policy_type", ["ark", "markov"])
def test_frozen_vision_cached_features_learner_and_resume(
    backbone: str,
    policy_type: str,
    tmp_path: Path,
) -> None:
    """End-to-end test for frozen ViT patch extraction, cached-feature buffer, Async-Ark, and resume."""
    rng = np.random.default_rng(77)
    cfg = LiveLearnerConfig(
        model=LiveDiffusionConfig(
            image_size=32,
            in_channels=3,
            backbone=backbone,
            embed_dim=32,
            spatial_keypoint_channels=16,
            denoiser_width=64,
            denoiser_blocks=2,
            fourier_dim=16,
            chunk_horizon=5,
            execute_steps=2,
            noise_levels=4,
            color_jitter=False,
        ),
        policy_type=policy_type,
        ark=_tiny_ark_cfg(async_shift=1, async_mode="exp_only"),
        seq_len=8,
        iid_batch_size=8,
        iid_loss_weight=0.5,
        device="cpu",
        use_bf16=False,
        batch_size=4,
        min_imitation_steps=4,
        buffer_capacity=24,  # Small capacity to test ring-buffer wraparound with cached features
        feature_cache_device="cpu",
        vision_encode_batch_size=4,
        update_mode="offline",
        seed=5,
    )
    engine = LiveLearnerEngine(cfg)
    assert engine.vision_extractor is not None
    assert engine.buffer.has_features

    # 1. Verify bit-for-bit train-vs-eval temporal pairing parity ([max(0, t-4), t] for mock_levjepa)
    frames_ep = rng.integers(0, 255, size=(10, 3, 32, 32), dtype=np.uint8)
    ep_feats = engine.vision_extractor.encode_episode(frames_ep, batch_size=4, out_device="cpu")
    engine.reset_episode("parity_sess")
    for t in range(10):
        with engine._gpu_lock:
            step_feat = engine._prepare_live_obs_locked(frames_ep[t], "parity_sess").squeeze(0)
        max_diff = float(torch.max(torch.abs(ep_feats[t].float() - step_feat.float())).item())
        assert max_diff < 1e-6, f"Train/eval temporal feature mismatch at t={t} for {backbone}: {max_diff}"

    # 2. Commit 3 episodes (30 steps > capacity 24 -> exercises ring wraparound with cached features)
    for _ in range(3):
        frames = rng.integers(0, 255, size=(10, 3, 32, 32), dtype=np.uint8)
        engine.commit_episode(
            {
                "frames": frames,
                "states": rng.standard_normal((10, 8)).astype(np.float32) * 0.1,
                "actions": rng.standard_normal((10, 7)).astype(np.float32) * 0.01,
                "intervened": np.ones(10, dtype=np.bool_),
                "success": True,
            }
        )

    # Cached batches return `obs_feat` and omit raw uint8 `obs_rgb` by default
    seq_b = engine.buffer.sample_sequence_batch(4, 12, device="cpu")
    assert seq_b is not None and "obs_feat" in seq_b and "obs_rgb" not in seq_b
    # Padded feature positions must stay strictly zero
    pad_mask = ~seq_b["valid_mask"]
    if bool(pad_mask.any().item()):
        assert float(seq_b["obs_feat"][pad_mask].abs().max().item()) == 0.0

    # 3. Train, observe_step, and infer
    res = engine.train_steps(3)
    assert res["steps_run"] == 3 and res["policy_version"] >= 1
    st = engine.status()
    assert st["uses_frozen_vision"] is True and st["backbone"] == backbone
    assert np.isfinite(st["train_loss"])

    engine.reset_episode("eval_s")
    obs_reply = engine.observe_step(frames_ep[0], np.zeros(8, dtype=np.float32), session_id="eval_s")
    assert obs_reply["policy_type"] == policy_type
    inf_reply = engine.infer(frames_ep[1], np.zeros(8, dtype=np.float32), session_id="eval_s", num_candidates=4)
    assert inf_reply["action_chunk"].shape == (5, 7)
    assert np.isfinite(inf_reply["action_chunk"]).all()

    # 4. Crash-safe checkpoint save (without duplicating cached features) + reload + auto-reencode
    ckpt_path = tmp_path / f"{backbone}_{policy_type}.pt"
    engine.save_checkpoint(ckpt_path, include_buffer=True)
    raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert "features" not in raw_ckpt["buffer"]

    engine2 = LiveLearnerEngine(cfg)
    engine2.load_checkpoint(ckpt_path, load_buffer=True)
    assert engine2.buffer.has_features
    res2 = engine2.train_steps(2)
    assert res2["steps_run"] == 2
    assert np.isfinite(engine2.status()["train_loss"])


@pytest.mark.parametrize("policy_type", ["ark", "markov"])
def test_eval_ddim_pairs_noise_without_changing_training_rng(policy_type: str) -> None:
    cfg = LiveLearnerConfig(
        policy_type=policy_type,
        model=_tiny_policy_cfg().vision,
        ark=_tiny_ark_cfg(),
        device="cpu",
        buffer_capacity=16,
        num_candidates=3,
    )
    engine = LiveLearnerEngine(cfg)
    rpc = make_live_learner_handler(engine)
    rpc({"type": "pause"})
    request = {
        "type": "infer",
        "obs_rgb": np.zeros((3, 32, 32), dtype=np.uint8),
        "obs_state": np.zeros(8, dtype=np.float32),
        "eta": 0.0,
    }
    rng = torch.get_rng_state()
    chunks = []
    for seed in (123, 456, 123):
        rpc({"type": "reset_episode"})
        chunks.append(rpc({**request, "sample_seed": seed})["action_chunk"])
    np.testing.assert_array_equal(chunks[0], chunks[2])
    assert not np.array_equal(chunks[0], chunks[1])
    assert torch.equal(rng, torch.get_rng_state())


def test_offline_ark_runner_trains_and_keeps_identical_snapshot(tmp_path, monkeypatch) -> None:
    """Exercise both sides of the learner RPC boundary with a tiny CPU model and a fake environment."""
    import json
    from dataclasses import asdict
    from types import SimpleNamespace

    from experiments.ark_memory import run_ark_live as runner
    from vpvla.config import MachineConfig
    from vpvla.runner.live_runs import live_run
    from vpvla.schema import EpisodeRecord, append_episode

    cfg = runner.ArkLiveRunConfig(
        name="cpu",
        tasks=["PutCarrotOnPlateInScene-v0"],
        out_root=str(tmp_path),
        backbone="tiny",
        update_mode="offline",
        offline_episodes=2,
        offline_train_steps=3,
        image_size=32,
        eval_episodes=1,
        probe="blackout",
        target_source="sim",
    )
    machine = MachineConfig()
    engine = LiveLearnerEngine(
        LiveLearnerConfig(
            policy_type="ark",
            model=_tiny_policy_cfg().vision,
            ark=_tiny_ark_cfg(),
            seq_len=4,
            device="cpu",
            buffer_capacity=32,
            batch_size=2,
            iid_batch_size=0,
            update_mode="offline",
        )
    )
    engine.pause()
    handle = make_live_learner_handler(engine)
    client = LivePolicyClient(rpc=SimpleNamespace(call=handle, server_metadata={}, close=lambda: None))
    snapshots = []

    def episode(**kwargs):
        task, idx, ctrl = kwargs["task_name"], kwargs["episode_id"], kwargs["controller"]
        if ctrl.commit_to_learner:
            assert not engine.status()["paused"]
            client.commit_episode(
                frames=np.full((5, 3, 32, 32), idx, dtype=np.uint8),
                states=np.zeros((5, 8), dtype=np.float32),
                actions=np.zeros((5, 7), dtype=np.float32),
                success=True,
                intervened=np.ones(5, dtype=np.bool_),
            )
        else:
            st = client.status()
            assert st["paused"] and ctrl.eval_seed == cfg.seed
            snapshots.append((st["grad_steps"], st["policy_version"]))
        rec = EpisodeRecord(
            f"{task}/e{kwargs['layout_seed']}/{idx}", task, idx, kwargs["layout_seed"], True, "test", True, 5, 1.0
        )
        append_episode(kwargs["run_dir"], rec)
        return rec

    monkeypatch.setattr(runner, "LivePolicyClient", lambda *args, **kwargs: client)
    monkeypatch.setattr(runner, "_build_planner", lambda *args: (None, None, None))
    monkeypatch.setattr(runner, "SimplerAdapter", lambda *args: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(runner, "ensure_headless_env", lambda: None)
    monkeypatch.setattr(runner, "evaluate_episode", episode)
    with live_run(cfg, machine, "ark_memory") as root:
        job = {
            "config": cfg.to_dict(),
            "machine": asdict(machine),
            "endpoints": {"host": "localhost", "learner_port": 0},
            "run_dir": str(root),
        }
        runner.run_worker(job)
    assert len(snapshots) == 6 and set(snapshots) == {(3, 1)}
    assert (root / "checkpoints/latest.pt").exists()
    curve = root / "live_curve.jsonl"
    assert json.loads(curve.read_text())["train_episodes"] == 2
    with pytest.raises(FileExistsError), live_run(cfg, machine, "ark_memory"):
        pytest.fail("silent overwrite")
    cfg.resume = True
    cfg.seed += 1
    with pytest.raises(ValueError, match="seed"), live_run(cfg, machine, "ark_memory"):
        pytest.fail("seed drift")
    cfg.seed -= 1
    # Simulate interruption after a third episode journal entry, before checkpoint publication.
    with (root / "train_episodes.jsonl").open("a") as f:
        f.write('{"partial"')
    snapshots.clear()
    with live_run(cfg, machine, "ark_memory"):
        runner.run_worker({**job, "config": cfg.to_dict()})
    assert len(snapshots) == 5 and set(snapshots) == {(3, 1)}
    assert (
        len(curve.read_text().splitlines()) == 1 and len((root / "train_episodes.jsonl").read_text().splitlines()) == 2
    )
    assert next(root.glob("interrupted-*/train_episodes.jsonl")).read_text().endswith('{"partial"')


def test_compiled_policy_checkpoint_transfers_to_eager_and_back():
    from vpvla.live.weights import load_policy_state, portable_state

    eager = torch.nn.Sequential(torch.nn.Linear(4, 3))
    wrapped = torch.nn.Sequential(torch.nn.Module())
    wrapped[0].add_module("_orig_mod", torch.nn.Linear(4, 3))
    load_policy_state(eager, wrapped.state_dict())
    assert torch.equal(eager[0].weight, wrapped[0]._orig_mod.weight)
    with torch.no_grad():
        eager[0].weight.zero_()
    load_policy_state(wrapped, eager.state_dict())
    assert not torch.count_nonzero(wrapped[0]._orig_mod.weight)
    with pytest.raises(ValueError, match="Ambiguous"):
        portable_state({**eager.state_dict(), **wrapped.state_dict()})
    with pytest.raises(ValueError, match="Incompatible"):
        load_policy_state(eager, {})


def test_fixed_history_cue_replay_is_paired_and_late_markov_effect_is_zero():
    from experiments.ark_memory.cue_replay import STEPS, compare, readout, rms_mm
    from vpvla.live.network import LiveDiffusionPolicy

    torch.manual_seed(33)
    cfg = _tiny_policy_cfg()
    trace = {
        "centers": np.array([[0.25, 0.65], [0.75, 0.35]]),
        "frames": np.random.default_rng(20).integers(0, 255, (STEPS, 3, 32, 32), dtype=np.uint8),
        "state": np.zeros((STEPS, 8), np.float32),
        "action": np.zeros((STEPS, 7), np.float32),
    }
    for policy in (LiveDiffusionPolicy(cfg.vision), ArkTemporalDiffusionPolicy(cfg)):
        results = {k: values for k, values, _ in compare(policy.eval(), trace, 322)}
        assert set(results) == {"early_4", "early_12", "early_30", "visible_30"}
        assert results["visible_30"]["candidates_mm"] > 0
        assert results["early_4"]["redraw_mm"] > 0
        if isinstance(policy, LiveDiffusionPolicy):
            assert results["early_30"]["selected_mm"] == results["early_12"]["candidates_mm"] == 0
    assert np.all(readout(np.ones((8, 2, 2))) == 0.5)
    assert np.all(readout(np.tile([[[-1], [1]]], (8, 1, 1))) == 1.0)
    delta = np.zeros((8, 5, 7))
    delta[:, :2, 0] = 0.003
    delta[:, 2:, :] = 100
    assert rms_mm(delta, np.zeros_like(delta)) == pytest.approx(3.0)


@pytest.mark.parametrize("kind", ["markov", "ark"])
def test_frozen_eval_ignores_optimizer_and_reuses_seeded_actions(tmp_path, kind):
    model_cfg = _tiny_policy_cfg()
    engine = LiveLearnerEngine(
        LiveLearnerConfig(
            policy_type=kind,
            model=model_cfg.vision,
            ark=model_cfg.ark,
            seq_len=6,
            device="cpu",
            buffer_capacity=32,
            update_mode="offline",
            ark_include_state=True,
            include_prev_action=True,
        )
    )
    engine.pause()
    ckpt = engine.save_checkpoint(tmp_path / "step.pt", include_buffer=False)
    saved = torch.load(ckpt, map_location="cpu", weights_only=True)
    saved["optimizer_state"] = {"not_a_current_optimizer": True}
    saved["model_state"] = {k.replace("encoder.", "encoder._orig_mod.", 1): v for k, v in saved["model_state"].items()}
    torch.save(saved, ckpt)
    frozen = LiveLearnerEngine.frozen_checkpoint(ckpt)
    assert frozen.status()["paused"]
    with pytest.raises(RuntimeError, match="frozen"):
        frozen.train_steps(1)
    frame = np.random.default_rng(71).integers(0, 255, (3, 32, 32), dtype=np.uint8)
    state = np.zeros(8, dtype=np.float32)

    def query(client):
        if kind == "ark":
            client.reset_episode("episode")
            client.observe_step(frame, state, session_id="episode")
        return client.infer(frame, state, session_id="episode", sample_seed=133, eta=0.0)["action_chunk"]

    np.testing.assert_array_equal(query(engine), query(frozen))
    np.testing.assert_array_equal(query(frozen), query(frozen))


def test_probe_audit_reports_drift_and_rejects_assistance(tmp_path):
    from experiments.learning_audit import probe
    from vpvla.schema import EpisodeRecord, append_episode

    task = "PutCarrotOnPlateInScene-v0"
    controller = {
        "trigger_mode": "always_policy",
        "intervened_steps": 0,
        "policy_steps": 4,
        "policy_version_start": 8,
        "policy_version_end": 8,
    }
    cfg = dict(tasks=[task], eval_layout_seed=31, eval_episodes=1)
    score = dict(eval_total=1, eval_ok=1, eval_success=1.0, per_task_success={task: 1.0})
    row = EpisodeRecord(f"{task}/e31/0", task, 0, 31, True, "put carrot on plate", True, 4, 1.0, controller=controller)
    append_episode(tmp_path, row)
    assert probe(tmp_path, cfg, score, 8)[1]
    assert not probe(tmp_path, cfg, score, 7)[1]
    controller["takeover_steps"] = [1]
    append_episode(tmp_path / "mixed", row)
    with pytest.raises(ValueError, match="assisted"):
        probe(tmp_path / "mixed", cfg, score, 8)


def test_assisted_placement_replays_prefix_and_refreshes_marker_only_after_handoff():
    from types import SimpleNamespace

    from experiments.ark_memory.placement import TASK, AfterPickup, Playback, Prefix

    recorded = np.zeros((9, 7), dtype=np.float32)
    recorded[:, 0] = 0.002
    prefix = Prefix(171, np.zeros((3, 3)), recorded, 7, {"near": (0.25, 0.5), "far": (0.75, 0.5)}, Path("demo.npz"))
    frames = []

    class Engine:
        cfg = SimpleNamespace(policy_type="ark")

        def reset_episode(self, session):
            frames.clear()

        def status(self):
            return {"policy_version": 1}

        def observe_step(self, img, state, **kw):
            assert kw["task_id"] == 0
            frames.append(img)
            return {}

        def infer(self, img, state, **kw):
            self.observe_step(img, state, **kw)
            assert kw["sample_seed"] is not None
            return {"action_chunk": np.zeros((2, 7)), "policy_version": 1}

    image = np.full((160, 160, 3), 99, dtype=np.uint8)
    obs = Observation(
        rgb=image,
        instruction="recorded",
        camera=CameraObservation(rgb=image, depth=np.ones((160, 160)), intrinsic=np.eye(3), base_from_cam=np.eye(4)),
        robot=RobotState(
            qpos=np.zeros(8),
            ee_pose=np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
            target_pose=np.zeros(7),
            finger_mean=0.02,
        ),
    )
    ref = Playback(prefix)
    ref.reset("key", "recorded")
    assert [ref.step(obs).terminate for _ in range(9)] == [False] * 8 + [True]
    for timing in ("refresh", "early"):
        xyz = np.zeros((3, 3))
        ctrl = AfterPickup(Engine(), prefix, "near", timing, lambda xyz=xyz: xyz)
        ctrl.reset(TASK + "/e100/171", "recorded")
        for i in range(14):
            if i == 7:
                xyz[0, 2] = 0.05
            act = ctrl.step(obs)
            assert act.world_vector[0] == pytest.approx(0.002 if i < 7 else 0.0)
        assert len(frames) == 14
        assert all(
            bool((frame != 99).any()) == (i < 5 or (timing == "refresh" and 7 <= i < 12))
            for i, frame in enumerate(frames)
        )
        info = ctrl.finish_episode(False, {"steps": 14})
        assert info["intervened_steps"] == 7 and info["policy_steps"] == 7
        assert info["lift_mm"] == 50 and info["autonomy_frac"] == 0.5


def test_retargeted_carry_preserves_pickup_and_lands_at_the_other_center(tmp_path):
    from experiments.ark_memory.placement import Prefix
    from experiments.ark_memory.retarget import commands

    labels = np.zeros((10, 7))
    labels[:2, 0] = 0.01
    labels[2:7, 0] = 0.01
    labels[2:7, 2] = 0.001
    labels[2:7, 3] = 0.002
    labels[7:, 6] = 1
    initial = np.array([[0.0, 0.0, 0.0], [-0.05, 0.0, 0.0], [0.0, -0.12, 0.0]])
    p = Prefix(170, initial, labels, 2, {}, tmp_path / "sample.npz")
    original = commands(p, "far")
    near = commands(p, "near")
    for first, second in zip(original[:2], near[:2], strict=True):
        np.testing.assert_array_equal(first.to_env_vector(), second.to_env_vector())
    assert all(a.gripper > 0 for a in near[-3:])
    assert all(a.gripper < 0 and np.linalg.norm(a.world_vector) <= 0.0200001 for a in near[2:-3])
    assert not any(a.terminate for a in near[:-1]) and near[-1].terminate
    np.testing.assert_allclose(sum(a.world_vector for a in near[2:-3]), [0, 0.12, 0.005], atol=1e-8)
    np.testing.assert_allclose(sum(a.rot_axangle for a in near[2:-3]), [0.01, 0, 0], atol=1e-8)
    labels[:, 6] = 0
    with pytest.raises(ValueError, match="release"):
        commands(p, "near")
