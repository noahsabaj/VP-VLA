"""Unit tests for the full optimization stack:
- Shared-memory (SHM) NumPy IPC encode/decode + leak-free cleanup
- Dynamic micro-batching RpcServer (policy, SAM 3.1, VLM, mimic-video) + error isolation
- VLM deterministic `decompose_task` LRU cache & batched greedy `generate`
- Lazy `policy.reset()`, Frame-0 VLM handoff, `action_stride`, and `sam_refresh_every`
- Shared Pinocchio `RobotSpheres`, `MPlibPlanner` screw pre-check, fast float32 `CameraView` & `voxel_downsample`
- `mimic-video` T5 prompt cache, `configure_action_steps`, batched `MimicSessions`, and reversible patcher
- Automated 64-ep Pareto sweep winner selection and config generation
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from experiments.paper.patches.apply_mimic_video_fast_patch import (
    V2W_BATCH_OLD,
    V2W_GUIDANCE_OLD,
    VAM_PROC_OLD,
    VAM_REL,
    VIDEO2WORLD_REL,
    apply_patches,
    check_patches,
    revert_patches,
)
from experiments.paper.sweep_optimizations import (
    CandidateResult,
    generate_optimized_configs,
    select_winner,
)
from vpvla.config import EvalConfig, MachineConfig, PlannerConfig, PolicyConfig
from vpvla.controllers.base import CameraObservation, Observation, RobotState
from vpvla.controllers.geometry import CameraView, voxel_downsample
from vpvla.controllers.motion import MotionExecutor, MPlibPlanner, RobotSpheres
from vpvla.controllers.selector import SelectorController, SuccessModel, TwoModelASM
from vpvla.controllers.vpvla_policy import VpvlaPolicyController
from vpvla.runner.servers import build_server_plan
from vpvla.services.mimic_video import (
    MimicSessions,
    configure_action_steps,
    install_prompt_cache,
)
from vpvla.services.policy import make_policy_handlers
from vpvla.services.rpc import SHM_NAME_MAX, RpcClient, RpcServer, ShmRecvCache, ShmSendPool, packb, unpackb
from vpvla.services.sam31 import make_sam_batch_handler
from vpvla.services.vlm import VLMModel, make_vlm_batch_handler


def test_shm_pool_roundtrip_resize_and_cleanup() -> None:
    pool = ShmSendPool(threshold_bytes=1024, prefix="vpvla_test")
    recv = ShmRecvCache(max_handles=4)
    try:
        small = np.arange(8, dtype=np.float32)
        large1 = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
        large2 = np.linspace(-1.0, 1.0, 40 * 40 * 3, dtype=np.float32).reshape(40, 40, 3)

        raw = packb({"small": small, "img1": large1, "img2": large2}, shm_pool=pool)
        assert b"__shm_ndarray__" in raw
        out = unpackb(raw, shm_cache=recv)
        np.testing.assert_array_equal(out["small"], small)
        np.testing.assert_array_equal(out["img1"], large1)
        np.testing.assert_array_equal(out["img2"], large2)

        # Bigger array triggers slot resize and still decodes cleanly
        huge = np.ones((120, 120, 3), dtype=np.uint8) * 7
        raw2 = packb({"huge": huge}, shm_pool=pool)
        out2 = unpackb(raw2, shm_cache=recv)
        np.testing.assert_array_equal(out2["huge"], huge)
    finally:
        recv.close()
        pool.close()
        assert len(pool._slots) == 0


@pytest.mark.skipif(os.name != "posix", reason="Independent POSIX shared memory cleanup")
def test_exiting_worker_cannot_unlink_sender_slot() -> None:
    pool = ShmSendPool(threshold_bytes=16)
    try:
        # Each reader has a different lifetime and an independent multiprocessing tracker.
        frames = np.arange(1000, dtype=np.int32)
        raw = packb(frames, shm_pool=pool)
        script = """import sys
from vpvla.services.rpc import unpackb
assert unpackb(sys.stdin.buffer.read()).sum()==499500
"""
        for _ in range(2):
            p = subprocess.run([sys.executable, "-c", script], input=raw, capture_output=True, check=True, timeout=20)
            assert b"resource_tracker" not in p.stderr
    finally:
        pool.close()


def test_shared_descriptors_must_fit_owned_storage() -> None:
    pool, cache = ShmSendPool(threshold_bytes=16), ShmRecvCache()
    try:
        d = pool.encode_array(np.arange(1000, dtype=np.int32))
        for bad in ({b"shape": (-1,)}, {b"nbytes": 0}, {b"shape": (2**32, 2**32)}, {b"dtype": "O"}):
            with pytest.raises(ValueError):
                cache.decode_descriptor({**d, **bad})
        assert cache.decode_descriptor(d).sum() == 499500
    finally:
        cache.close()
        pool.close()


def test_shm_slot_names_fit_the_macos_limit() -> None:
    # Linux accepts a long name, so only this test finds a name that macOS refuses ("File name too long").
    pool = ShmSendPool(threshold_bytes=1024, prefix="a_prefix_much_longer_than_the_limit")
    try:
        names = [pool.encode_array(np.zeros(4096, dtype=np.uint8))[b"name"] for _ in range(3)]
        assert all(len(name) <= SHM_NAME_MAX for name in names)
        assert all(name.startswith("a_prefix_") for name in names)
        assert len(set(names)) == 3
    finally:
        pool.close()


def test_rpc_server_dynamic_batching_and_error_isolation() -> None:
    batch_sizes: list[int] = []

    def batch_handler(reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        batch_sizes.append(len(reqs))
        if any(r.get("fail") for r in reqs):
            raise RuntimeError("batch boom")
        return [{"val": r["x"] * 2} for r in reqs]

    def single_handler(req: dict[str, Any]) -> dict[str, Any]:
        if req.get("fail"):
            raise ValueError("single bad item")
        return {"val": req["x"] * 2}

    srv = RpcServer(
        handler=single_handler,
        batch_handler=batch_handler,
        max_batch_size=4,
        batch_wait_ms=15.0,
        use_shm=False,
    )

    async def exercise() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        srv._batch_queue = asyncio.Queue()
        srv._active_connections = 3
        task = asyncio.create_task(srv._batch_loop())
        loop = asyncio.get_running_loop()
        try:
            futs = [loop.create_future() for _ in range(3)]
            for i, f in enumerate(futs):
                await srv._batch_queue.put(({"x": i + 1}, f))
            ok_res = await asyncio.gather(*futs)

            # Error in 1 item falls back cleanly so siblings succeed
            futs2 = [loop.create_future() for _ in range(2)]
            await srv._batch_queue.put(({"x": 10}, futs2[0]))
            await srv._batch_queue.put(({"x": 20, "fail": True}, futs2[1]))
            err_res = await asyncio.gather(*futs2)
            return list(ok_res), list(err_res)
        finally:
            await srv._batch_queue.put(None)
            await task

    ok_res, err_res = asyncio.run(exercise())
    assert ok_res == [{"val": 2}, {"val": 4}, {"val": 6}]
    assert batch_sizes[0] == 3
    assert err_res[0] == {"val": 20}
    assert "single bad item" in err_res[1]["error"]


def test_policy_sam_and_vlm_batch_handlers() -> None:
    # 1. Policy batch handler coalesces examples into one predict_action call
    class FakePolicy:
        def __init__(self) -> None:
            self.batch_sizes: list[int] = []

        def predict_action(self, examples, **kwargs):
            self.batch_sizes.append(len(examples))
            b = len(examples)
            arr = np.arange(b * 7 * 7, dtype=np.float32).reshape(b, 7, 7)
            return {"normalized_actions": arr}

    pol = FakePolicy()
    _, pol_batch = make_policy_handlers(pol)
    replies = pol_batch(
        [
            {"examples": [{"image": [], "lang": "a"}], "do_sample": False},
            {"type": "ping", "request_id": "p1"},
            {"examples": [{"image": [], "lang": "b"}], "do_sample": False},
        ]
    )
    assert pol.batch_sizes == [2]
    assert replies[1]["type"] == "ping"
    assert replies[0]["data"]["normalized_actions"].shape == (1, 7, 7)
    assert replies[2]["data"]["normalized_actions"].shape == (1, 7, 7)
    assert replies[0]["data"]["normalized_actions"][0, 0, 0] == 0.0
    assert replies[2]["data"]["normalized_actions"][0, 0, 0] == 49.0

    # 2. SAM batch handler merges identical frames into a single segment_many call
    class FakeSAM:
        def __init__(self) -> None:
            self.calls: list[list[str]] = []

        def segment(self, image, text_prompt, threshold=0.5, mask_threshold=0.5):
            return self.segment_many(image, [text_prompt], threshold, mask_threshold)[0]

        def segment_many(self, image, text_prompts, threshold=0.5, mask_threshold=0.5):
            self.calls.append(list(text_prompts))
            return [{"prompt": p, "num_masks": 1} for p in text_prompts]

    sam = FakeSAM()
    sam_batch = make_sam_batch_handler(sam)
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    s_out = sam_batch(
        [
            {"image": img, "text_prompt": "spoon", "threshold": 0.5},
            {"image": img, "text_prompts": ["carrot", "plate"], "threshold": 0.5},
        ]
    )
    assert sam.calls == [["spoon", "carrot", "plate"]]
    assert s_out[0]["prompt"] == "spoon"
    assert [r["prompt"] for r in s_out[1]["results"]] == ["carrot", "plate"]

    # 3. VLM batch handler batches greedy generate() calls together
    class FakeVLM:
        def __init__(self) -> None:
            self.gen_batches: list[int] = []

        def generate(self, images, prompt, max_new_tokens=384):
            return {"text": f"single:{prompt}"}

        def generate_batch(self, items):
            self.gen_batches.append(len(items))
            return [{"text": f"batched:{p}"} for _, p, _ in items]

        def decompose_task(self, task_description, max_new_tokens=256):
            return {"subtasks": [task_description], "raw_response": "{}"}

    vlm = FakeVLM()
    vlm_batch = make_vlm_batch_handler(vlm)
    v_out = vlm_batch(
        [
            {"action": "generate", "images": [img], "prompt": "p1"},
            {"action": "decompose_task", "task_description": "d1"},
            {"action": "generate", "images": [img], "prompt": "p2"},
        ]
    )
    assert vlm.gen_batches == [2]
    assert v_out[0]["text"] == "batched:p1"
    assert v_out[1]["subtasks"] == ["d1"]
    assert v_out[2]["text"] == "batched:p2"


def test_vlm_decompose_task_lru_cache() -> None:
    vlm = object.__new__(VLMModel)
    vlm.seed_per_query = True
    vlm._decompose_cache_size = 4
    import collections

    vlm._decompose_cache = collections.OrderedDict()
    calls = 0

    def fake_run_chat(images, prompt, *, max_new_tokens, greedy=False):
        nonlocal calls
        calls += 1
        return '{"subtasks": ["pick spoon", "place spoon on towel"]}'

    vlm._run_chat = fake_run_chat  # type: ignore[method-assign]
    r1 = vlm.decompose_task("put spoon on towel")
    r2 = vlm.decompose_task("put spoon on towel")
    assert r1["subtasks"] == ["pick spoon", "place spoon on towel"]
    assert r2["subtasks"] == r1["subtasks"]
    assert calls == 1  # second call served directly from cache


def _dummy_obs(instruction: str = "put spoon on towel") -> Observation:
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    depth = np.full((32, 32), 0.5, dtype=np.float32)
    cam = CameraObservation(
        rgb=rgb,
        depth=depth,
        intrinsic=np.array([[100.0, 0.0, 16.0], [0.0, 100.0, 16.0], [0.0, 0.0, 1.0]]),
        base_from_cam=np.eye(4),
    )
    robot = RobotState(
        qpos=np.zeros(8, dtype=np.float64),
        ee_pose=np.array([0.2, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
        target_pose=np.array([0.2, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
        finger_mean=0.037,
    )
    return Observation(rgb=rgb, camera=cam, robot=robot, instruction=instruction)


def test_lazy_selector_reset_handoff_action_stride_and_sam_cadence() -> None:
    # Build minimal policy mocks
    vlm_calls = {"decompose": 0, "detect": 0}
    sam_calls = {"n": 0}
    pol_calls = {"n": 0}

    class FakeVLMClient:
        def decompose_task(self, task):
            vlm_calls["decompose"] += 1
            return ["pick spoon", "place spoon on towel"]

        def detect_subtask(self, **kwargs):
            vlm_calls["detect"] += 1
            return {"decision": "continue", "target_object": "spoon", "target_location": "towel"}

    class FakeSAMClient:
        def segment_many(self, image, prompts, threshold=0.5, mask_threshold=0.5):
            sam_calls["n"] += 1
            h, w = image.shape[:2]
            m = np.zeros((1, h, w), dtype=np.uint8)
            m[0, 5:10, 5:10] = 1
            res = {
                "masks": m,
                "boxes": np.array([[5, 5, 10, 10]], dtype=np.float32),
                "scores": np.array([0.9], dtype=np.float32),
            }
            return [res for _ in prompts]

        def segment(self, image, prompt, threshold=0.5, mask_threshold=0.5):
            return self.segment_many(image, [prompt], threshold, mask_threshold)[0]

    class FakePolicyRpc:
        def call(self, payload):
            pol_calls["n"] += 1
            # Return 7-step chunk keeping gripper OPEN (>0.5) so stride executes cleanly
            chunk = np.zeros((1, 7, 7), dtype=np.float32)
            chunk[0, :, 0] = 0.1
            chunk[0, :, 6] = 1.0
            return {"data": {"normalized_actions": chunk}}

    norm_stats = {
        "q01": np.full(7, -1.0),
        "q99": np.full(7, 1.0),
        "mask": np.ones(7, dtype=bool),
    }

    # Test 1: action_stride=3 and sam_refresh_every=2 across 6 steps -> 2 policy calls, 1 SAM call!
    pol = VpvlaPolicyController(
        "unused.pt",
        policy_rpc=FakePolicyRpc(),  # type: ignore[arg-type]
        sam_client=FakeSAMClient(),  # type: ignore[arg-type]
        vlm_client=FakeVLMClient(),  # type: ignore[arg-type]
        action_norm_stats=norm_stats,
        action_stride=3,
        sam_refresh_every=2,
    )
    obs = _dummy_obs()
    pol.reset("task/0", obs.instruction)
    for _ in range(6):
        pol.step(obs)
    assert pol_calls["n"] == 2  # steps 0 and 3 (3 steps per chunk!)
    assert sam_calls["n"] == 1  # policy query 0 only; query 1 reuses cached overlay
    assert vlm_calls["decompose"] == 1
    assert vlm_calls["detect"] == 1

    # Test 2: Selector lazy reset (planner chosen -> policy.reset NEVER called!)
    vlm_calls["decompose"] = 0
    vlm_calls["detect"] = 0
    pol_calls["n"] = 0
    sam_calls["n"] = 0

    class FakePlanner:
        def __init__(self, plan_ok: bool) -> None:
            self.plan_ok = plan_ok

        def reset(self, key, instr):
            pass

        def first_look(self, obs):
            return {
                "plans": [{"success": self.plan_ok, "ee_path_length": 0.2, "ee_straight_length": 0.2}],
                "features": {"grasp_turn_rad": 0.0, "grasp_reach_m": 0.2},
                "vlm_plan": {"feasible": True, "steps": [{"object": "spoon", "target": "towel"}]},
            }

        def step(self, obs):
            return SimpleNamespace(world_vector=np.zeros(3), rot_axangle=np.zeros(3), gripper=1.0, terminate=True)

        def finish_episode(self, s, info):
            return {"mode": "planner"}

    pm = SuccessModel(["plan_ok"], tasks=[])
    pm.model.mean, pm.model.std, pm.model.w, pm.model.b = np.array([0.5]), np.array([0.5]), np.array([5.0]), 0.0
    vm = SuccessModel(["grasp_reach_m"], tasks=[])
    vm.model.mean, vm.model.std, vm.model.w, vm.model.b = np.array([0.2]), np.array([1.0]), np.array([0.0]), 0.0
    asm = TwoModelASM(pm, vm)

    # Planner wins -> ZERO VLM decompose/detect calls on policy!
    sel_plan = SelectorController(FakePlanner(True), pol, asm, handoff_first_look=True)  # type: ignore[arg-type]
    sel_plan.reset("task/0", obs.instruction)
    sel_plan.step(obs)
    assert sel_plan.choice == "planner"
    assert vlm_calls["decompose"] == 0 and vlm_calls["detect"] == 0

    # VLA wins with handoff_first_look=True -> ZERO duplicate VLM decompose or frame-0 detect calls!
    sel_vla = SelectorController(FakePlanner(False), pol, asm, handoff_first_look=True)  # type: ignore[arg-type]
    sel_vla.reset("task/1", obs.instruction)
    sel_vla.step(obs)
    assert sel_vla.choice == "vla"
    assert vlm_calls["decompose"] == 0
    assert vlm_calls["detect"] == 0
    assert pol._handoff_used is True


def test_geometry_float32_voxel_downsample_and_shared_robot_spheres() -> None:
    pts = np.array(
        [[0.001, 0.001, 0.001], [0.004, 0.002, 0.003], [0.025, 0.015, 0.005], [0.026, 0.016, 0.006]],
        dtype=np.float32,
    )
    down = voxel_downsample(pts, 0.01)
    assert len(down) == 2

    obs = _dummy_obs()
    spheres = np.array([[0.0, 0.0, 0.5, 0.05]], dtype=np.float32)
    view = CameraView(obs.camera, robot_spheres=spheres)
    cloud = view.obstacle_cloud(voxel=0.01, workspace=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    assert cloud.dtype == np.float32
    assert len(cloud) > 0
    # Center pixel (0, 0, 0.5) was inside the robot sphere so it must be filtered out
    assert float(np.linalg.norm(cloud - np.array([0.0, 0.0, 0.5]), axis=1).min()) >= 0.049

    # Shared Pinocchio planner injection into RobotSpheres + MPlibPlanner screw pre-check
    fake_mplib = SimpleNamespace(
        user_link_names=["ee_gripper_link"],
        update_point_cloud=lambda c, resolution=0.01: None,
        plan_screw=lambda goal, q, time_step=0.1: {"status": "Success", "position": np.zeros((3, 8))},
        plan_pose=lambda *a, **kw: {"status": "Failed"},
    )
    rs = RobotSpheres(mplib_planner=fake_mplib)
    assert rs._planner is fake_mplib

    mp = object.__new__(MPlibPlanner)
    mp._mplib = SimpleNamespace(Pose=lambda p, q: (p, q))
    mp.planner = fake_mplib
    mp.planning_time = 0.5
    mp.cloud_voxel = 0.01
    mp.use_screw_precheck = True
    res = mp.plan(np.zeros(8), np.array([0.2, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]), view)
    assert res.success and res.status == "Screw"
    assert res.path is not None and res.path.shape == (3, 6)

    # MotionExecutor reuses MPlibPlanner's planner handle instead of creating a second one
    ex = MotionExecutor(planner=mp, robot_spheres=rs)
    assert ex.robot_spheres._planner is mp.planner


def test_mimic_prompt_cache_action_steps_batching_and_patcher(tmp_path: Path) -> None:
    # 1. T5 prompt cache hits on repeated prompt
    encode_calls = {"n": 0}

    class FakeV2W:
        def encode_prompt(self, prompts, max_length=None, return_mask=False):
            encode_calls["n"] += 1
            return np.ones((1, 4, 8), dtype=np.float32)

    class FakeW2A:
        def __init__(self) -> None:
            self.scheduler = SimpleNamespace(num_denoising_steps=10, dt=-0.1)

    loaded = SimpleNamespace(model=SimpleNamespace(video2world_pipeline=FakeV2W(), world2action_pipeline=FakeW2A()))
    stats = install_prompt_cache(loaded)
    assert stats["installed"] is True
    loaded.model.video2world_pipeline.encode_prompt("put spoon on towel")
    loaded.model.video2world_pipeline.encode_prompt("put spoon on towel")
    assert encode_calls["n"] == 1
    assert stats["hits"] == 1 and stats["misses"] == 1

    # 2. Action step override updates BOTH num_denoising_steps and dt
    configure_action_steps(loaded, 5)
    assert loaded.model.world2action_pipeline.scheduler.num_denoising_steps == 5
    assert loaded.model.world2action_pipeline.scheduler.dt == pytest.approx(-0.2)

    # 3. Reversible mimic-video patcher apply -> check -> idempotent apply -> revert
    v2w_file = tmp_path / VIDEO2WORLD_REL
    vam_file = tmp_path / VAM_REL
    v2w_file.parent.mkdir(parents=True, exist_ok=True)
    vam_file.parent.mkdir(parents=True, exist_ok=True)
    v2w_orig = f"header\n{V2W_BATCH_OLD}\nmid\n{V2W_GUIDANCE_OLD}\nfooter\n"
    vam_orig = f"class VAM:\n{VAM_PROC_OLD}\n"
    v2w_file.write_text(v2w_orig, encoding="utf-8")
    vam_file.write_text(vam_orig, encoding="utf-8")

    assert check_patches(tmp_path) is False
    apply_patches(tmp_path)
    assert check_patches(tmp_path) is True
    assert "ALREADY PATCHED" in apply_patches(tmp_path)[0]
    revert_patches(tmp_path)
    assert check_patches(tmp_path) is False
    assert v2w_file.read_text(encoding="utf-8") == v2w_orig
    assert vam_file.read_text(encoding="utf-8") == vam_orig

    # 4. MimicSessions handles batched requests cleanly (falls back safely on simple fakes)
    class FakeVAM:
        def __init__(self) -> None:
            self.action_buffer = None

        def reset(self, task):
            self.action_buffer = None

        def step(self, image, task, pose, gripper):
            self.action_buffer = [1]
            return {
                "world_vector": np.zeros(3, dtype=np.float32),
                "rot_axangle": np.zeros(3, dtype=np.float32),
                "gripper": np.array([1.0], dtype=np.float32),
                "terminate_episode": np.array([0.0], dtype=np.float32),
            }

    sessions = MimicSessions(FakeVAM, enable_batching=True)
    sessions.handle({"op": "reset", "session": "a", "task": "t1"})
    sessions.handle({"op": "reset", "session": "b", "task": "t2"})
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    out = sessions.handle_batch(
        [
            {
                "op": "step",
                "session": "a",
                "image": img,
                "task": "t1",
                "ee_p": np.zeros(3),
                "ee_q": np.array([1, 0, 0, 0]),
                "gripper": 1.0,
            },
            {
                "op": "step",
                "session": "b",
                "image": img,
                "task": "t2",
                "ee_p": np.zeros(3),
                "ee_q": np.array([1, 0, 0, 0]),
                "gripper": 1.0,
            },
        ]
    )
    assert len(out) == 2 and all(r["new_chunk"] is True for r in out)


def test_sweep_winner_selection_and_config_generation(tmp_path: Path) -> None:
    base = CandidateResult("base", {"stride": 1}, 64, 82.0, 20.0, 1280.0)
    c1 = CandidateResult("fast_ok", {"stride": 2}, 64, 81.2, 11.0, 704.0)
    c2 = CandidateResult("too_bad", {"stride": 4}, 64, 79.0, 6.0, 384.0)
    win = select_winner(base, [c1, c2], max_drop_pp=1.0)
    assert win.name == "fast_ok"

    profile = {
        "vlapl": {"winner": {"params": {"action_stride": 2, "sam_refresh_every": 4}}},
        "planner": {"winner": {"params": {"planning_time": 0.75, "use_screw_precheck": True}}},
        "handoff": {"winner": {"params": {"handoff_first_look": True}}},
        "mimic": {"winner": {"params": {"mimic_execute": 8, "mimic_action_steps": 5}}},
    }
    base_dir = Path("experiments/paper/configs")
    out_dir = tmp_path / "opt_cfgs"
    written = generate_optimized_configs(base_dir, out_dir, profile, models_dir=tmp_path / "models")
    assert len(written) >= 30
    # Verify every emitted JSON config passes strict EvalConfig validation!
    for cfg_path in written:
        cfg = EvalConfig.load(cfg_path)
        cfg.validate()
    # Verify Unix socket plan wiring
    ep, specs = build_server_plan(
        EvalConfig(
            name="socktest",
            controller="selector",
            selector_path="asm.json",
            planner=PlannerConfig(task_source="vlm"),
            policy=PolicyConfig(action_stride=2, sam_refresh_every=4),
            workers=4,
        ),
        MachineConfig(
            starvla_python="/py/s",
            sam31_python="/py/sam",
            vlm_python="/py/vlm",
            simpler_python="/py/sim",
            default_ckpt="/ckpt.pt",
        ),
        tmp_path,
        ports=[20001, 20002, 20003],
        socket_dir=tmp_path / "socks",
    )
    assert ep.policy_socket is not None and ep.planner_sam_socket == ep.vp_sam_socket
    assert any("--unix-socket" in s.cmd for s in specs)
    assert isinstance(RpcClient, type)


def test_t2_order_prompt_smart_retry_and_obstacle_cloud_cache() -> None:
    from vpvla.controllers.perception import LocatedObject
    from vpvla.controllers.planner import PickAndPlaceController
    from vpvla.controllers.task_planners import parse_vlm_plan, vlm_plan_prompt

    prompt = vlm_plan_prompt("the plate should get the carrot")
    assert "BEFORE" in prompt and '"summary"' in prompt
    parsed = parse_vlm_plan(
        '{"feasible": true, "summary": "carrot -> plate", '
        '"steps": [{"object": "carrot", "object_point": [200, 300], "target": "plate", "target_point": [700, 300]}]}',
        640,
        480,
    )
    assert parsed.feasible and len(parsed.steps) == 1
    assert parsed.steps[0].object_name == "carrot" and parsed.steps[0].target_name == "plate"

    # Obstacle cloud cache returns identical array instance on repeated calls and clears on fill_missing_depth
    obs = _dummy_obs()
    view = CameraView(obs.camera)
    c1 = view.obstacle_cloud(voxel=0.01, workspace=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    c2 = view.obstacle_cloud(voxel=0.01, workspace=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    assert c1 is c2
    view.fill_missing_depth(np.full_like(view.depth, 0.7))
    c3 = view.obstacle_cloud(voxel=0.01, workspace=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    assert c3 is not c1

    # Smart retry perturbs grasp center along major axis and flips sign across attempts
    pts_xy = np.column_stack([np.linspace(-0.04, 0.04, 40), np.linspace(-0.005, 0.005, 40)])
    loc = LocatedObject(center=np.array([0.2, 0.0]), top=0.05, bottom=0.01, points_xy=pts_xy)
    ctrl = PickAndPlaceController(
        motion=SimpleNamespace(reset_state=lambda: None, planner=SimpleNamespace(name="fake")),  # type: ignore[arg-type]
        localizer=SimpleNamespace(sam_model=None),  # type: ignore[arg-type]
        retry_perturb_m=0.015,
        retry_lower_z_m=0.005,
    )
    off1 = ctrl._retry_offset_xy(loc, 1)
    off2 = ctrl._retry_offset_xy(loc, 2)
    assert abs(off1[0]) > 0.01 and abs(off1[1]) < 0.003
    np.testing.assert_allclose(off1, -off2, atol=1e-9)


def test_monocular_depth_alignment_localizer_and_server_plan(tmp_path: Path) -> None:
    from vpvla.controllers.perception import ObjectLocalizer
    from vpvla.services.depth import align_monocular_depth

    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    true_depth = 0.6 + 0.005 * yy + 0.002 * xx
    sensor = true_depth.copy()
    mask = np.zeros((h, w), dtype=bool)
    mask[16:32, 20:40] = True
    sensor[mask] = 0.0  # missing target depth

    # Test with inverted disparity-like monocular prediction (higher = closer)
    mono_disp = 2.0 - 1.5 * true_depth
    completed = align_monocular_depth(sensor, mono_disp, fill_mask=mask)
    np.testing.assert_allclose(completed[mask], true_depth[mask], atol=1e-3)
    np.testing.assert_array_equal(completed[~mask], sensor[~mask])

    # Localizer triggers depth_client when valid_depth_frac < 0.3 and preserves raw valid_depth_frac=0.0
    class FakeSAM:
        def segment(self, image, name, threshold=0.5):
            return {"masks": mask[None].astype(np.uint8), "scores": np.array([0.92], dtype=np.float32)}

    depth_calls = {"n": 0}

    class FakeDepthClient:
        def predict(self, image):
            depth_calls["n"] += 1
            return mono_disp.astype(np.float32)

    cam = CameraObservation(
        rgb=np.zeros((h, w, 3), dtype=np.uint8),
        depth=sensor,
        intrinsic=np.array([[200.0, 0.0, w / 2.0], [0.0, 200.0, h / 2.0], [0.0, 0.0, 1.0]]),
        base_from_cam=np.eye(4),
    )
    obs = Observation(
        rgb=cam.rgb,
        camera=cam,
        robot=RobotState(
            qpos=np.zeros(8),
            ee_pose=np.array([0.2, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
            target_pose=np.array([0.2, 0.0, 0.2, 1.0, 0.0, 0.0, 0.0]),
            finger_mean=0.037,
        ),
        instruction="put spoon on towel",
    )
    view = CameraView(cam)
    loc = ObjectLocalizer(sam_client=FakeSAM(), depth_client=FakeDepthClient(), depth_completion_threshold=0.3)
    feats: dict[str, Any] = {}
    found = loc.locate(obs, view, "spoon", "grasp", features_out=feats)
    assert found is not None
    assert depth_calls["n"] == 1
    assert feats["grasp_valid_depth_frac"] == pytest.approx(0.0)
    assert feats["grasp_depth_completed"] is True
    assert feats["grasp_completed_points"] >= 100

    # Server plan launches depth server when depth_completion="monocular"
    machine = MachineConfig(
        starvla_python="/py/s",
        sam31_python="/py/sam",
        vlm_python="/py/vlm",
        simpler_python="/py/sim",
        mimic_python="/py/mimic",
        mimic_checkpoints="/ckpts/mimic",
        default_ckpt="/ckpt.pt",
    )
    ep, specs = build_server_plan(
        EvalConfig(
            name="md",
            controller="planner",
            planner=PlannerConfig(task_source="vlm", depth_completion="monocular"),
        ),
        machine,
        tmp_path,
        ports=[21001, 21002, 21003],
    )
    assert [s.name for s in specs] == ["planner_sam", "planner_vlm", "depth"]
    assert ep.depth_port == 21003


def test_mimic_vp_inference_and_export(tmp_path: Path) -> None:
    from vpvla.controllers.mimic_policy import MimicPolicyController
    from vpvla.training.demos import DemoEntry
    from vpvla.training.export_mimic import export_mimic

    # 1. Server plan starts VP SAM + VLM servers when mimic_visual_prompts=True
    machine = MachineConfig(
        sam31_python="/py/sam",
        vlm_python="/py/vlm",
        simpler_python="/py/sim",
        mimic_python="/py/mimic",
        mimic_checkpoints="/ckpts/mimic",
    )
    ep, specs = build_server_plan(
        EvalConfig(name="mvp", controller="vla", policy=PolicyConfig(kind="mimic", mimic_visual_prompts=True)),
        machine,
        tmp_path,
        ports=[22001, 22002, 22003],
    )
    assert [s.name for s in specs] == ["policy", "vp_sam", "vp_vlm"]
    assert ep.vp_sam_port == 22002 and ep.vp_vlm_port == 22003

    # 2. MimicPolicyController overlays visual prompts when sam_client is attached (and handles blank text)
    seen_frames: list[np.ndarray] = []

    class FakeMimicRpc:
        def reset_session(self, s, task):
            pass

        def end_session(self, s):
            pass

        def step_session(self, s, image, task, ee_p, ee_q, gripper):
            seen_frames.append(image.copy())
            return {
                "world_vector": np.zeros(3, dtype=np.float32),
                "rot_axangle": np.zeros(3, dtype=np.float32),
                "gripper": np.array([1.0], dtype=np.float32),
                "terminate_episode": np.array([0.0], dtype=np.float32),
                "new_chunk": True,
            }

    sam_calls = {"n": 0}

    class FakeSAM:
        def segment_many(self, image, prompts, threshold=0.5, mask_threshold=0.5):
            sam_calls["n"] += 1
            h, w = image.shape[:2]
            m = np.zeros((1, h, w), dtype=np.uint8)
            m[0, 10:20, 10:20] = 1
            box = np.array([[10, 10, 20, 20]], dtype=np.float32)
            sc = np.array([0.9], dtype=np.float32)
            return [{"masks": m, "boxes": box, "scores": sc} for _ in prompts]

    ctrl = MimicPolicyController(rpc_client=FakeMimicRpc(), sam_client=FakeSAM(), sam_refresh_every=2)  # type: ignore[arg-type]
    obs = _dummy_obs("put the spoon on the towel")
    ctrl.reset("ep/0", obs.instruction)
    ctrl.step(obs)
    ctrl.step(obs)
    assert sam_calls["n"] == 1  # step 1 reused cached overlay onto live RGB!
    assert seen_frames[0].sum() > 0  # crosshair + red box were drawn onto black RGB frame
    fin = ctrl.finish_episode(True, {})
    assert fin["policy"] == "mimic_vp" and fin["visual_prompts"] is True

    # Blank-text shortcut control runs cleanly without triggering SAM
    obs_blank = _dummy_obs("")
    ctrl.reset("ep/1", "")
    ctrl.step(obs_blank)
    assert seen_frames[-1].sum() == 0

    # 3. export_mimic(..., visual_prompts=True) burns crosshair + target box onto exported workspace_rgb
    demo_dir = tmp_path / "demos" / "ep0"
    demo_dir.mkdir(parents=True)
    steps = 4
    h, w = 480, 640
    actions = np.zeros((steps, 7), dtype=np.float64)
    actions[:, 6] = 1.0
    states = np.zeros((steps, 8), dtype=np.float64)
    states[:, 7] = 1.0
    obj_map = np.zeros((steps, h, w), dtype=np.uint8)
    obj_map[:, 100:140, 120:160] = 1  # spoon
    obj_map[:, 200:260, 300:380] = 2  # towel
    np.savez(demo_dir / "episode.npz", actions=actions, states=states, object_map=obj_map)
    entry = DemoEntry(
        folder=demo_dir,
        meta={
            "episode_key": "PutSpoonOnTableClothInScene-v0/e11/0",
            "env_name": "PutSpoonOnTableClothInScene-v0",
            "success": True,
            "steps": steps,
            "instructions": ["put the spoon on the towel"] * steps,
            "objects": ["bridge_spoon_generated_modified", "table_cloth_generated_shorter"],
            "goals": [[0, 1]],
        },
    )
    saved: dict[str, dict[str, np.ndarray]] = {}
    summary = export_mimic(
        [entry],
        tmp_path / "out_vp",
        tmp_path / "emb.npz",
        visual_prompts=True,
        make_encoder=lambda: lambda _t: np.zeros((1, 512, 1024), dtype=np.float32),
        frames_reader=lambda _p: np.zeros((steps, h, w, 3), dtype=np.uint8),
        saver=lambda data, path: saved.__setitem__(path, data),
    )
    assert summary["written"] == 1 and summary["visual_prompts"] is True
    rgb_out = next(iter(saved.values()))["workspace_rgb"]
    assert rgb_out.shape == (steps, h, w, 3) and rgb_out.sum() > 0


def test_lagrangian_energy_pareto_rich_asm_and_vla_confidence_probe() -> None:
    from vpvla.analysis import Run, offline_energy_pareto
    from vpvla.controllers.selector import RICH_PLANNER_CANDIDATES, fit_two_model
    from vpvla.schema import EpisodeRecord

    # 1. Rich depth-roughness candidates distinguish noisy harsh_x2 episodes (high roughness, valid_depth=1.0)
    rng = np.random.default_rng(0)
    recs: list[EpisodeRecord] = []
    y_vla: list[float] = []
    for i in range(40):
        noisy = i >= 20
        rough = float(0.18 + rng.uniform(0.0, 0.04)) if noisy else float(0.005 + rng.uniform(0.0, 0.004))
        recs.append(
            EpisodeRecord(
                episode_key=f"PutSpoonOnTableClothInScene-v0/e11/{i}",
                task="PutSpoonOnTableClothInScene-v0",
                episode_id=i,
                layout_seed=11,
                layout_per_episode=True,
                instruction="put spoon on towel",
                success=not noisy,
                steps=20,
                wall_seconds=3.0,
                controller={
                    "plans": [{"success": True, "ee_path_length": 0.25, "ee_straight_length": 0.22}],
                    "features": {
                        "grasp_valid_depth_frac": 1.0,
                        "place_valid_depth_frac": 1.0,
                        "grasp_depth_roughness_rel": rough,
                        "place_depth_roughness_rel": rough,
                        "grasp_depth_roughness": rough * 0.05,
                        "place_depth_roughness": rough * 0.05,
                        "grasp_depth_spread": rough * 0.2,
                        "grasp_grip_margin": 0.5,
                        "pregrasp_corridor_points": 0,
                        "grasp_sam3_score": 0.9,
                        "place_sam3_score": 0.9,
                        "grasp_turn_rad": 0.1,
                        "grasp_reach_m": 0.2,
                    },
                },
            )
        )
        y_vla.append(0.8)

    asm = fit_two_model(
        recs,
        np.array(y_vla, dtype=np.float64),
        planner_candidates=list(RICH_PLANNER_CANDIDATES),
        task_columns=[],
    )
    assert any("roughness" in f or "spread" in f for f in asm.planner.features)
    assert asm.decide(recs[0].controller, recs[0].task)["choice"] == "planner"
    assert asm.decide(recs[-1].controller, recs[-1].task)["choice"] == "vla"

    # 2. Lagrangian energy_lambda shifts borderline choices toward planner & builds monotonic Pareto frontier
    d0 = asm.decide(recs[-1].controller, recs[-1].task, energy_lambda=0.0)
    d_hi = asm.decide(recs[-1].controller, recs[-1].task, energy_lambda=0.15, energy_planner_kj=0.58, energy_vla_kj=9.5)
    assert d0["choice"] == "vla" and d_hi["choice"] == "planner"
    assert "utility_planner" in d_hi and "utility_vla" in d_hi

    vla_recs = [
        EpisodeRecord(
            episode_key=r.episode_key,
            task=r.task,
            episode_id=r.episode_id,
            layout_seed=11,
            layout_per_episode=True,
            instruction=r.instruction,
            success=True,
            steps=50,
            wall_seconds=25.0,
        )
        for r in recs
    ]
    curve = offline_energy_pareto(
        Run(Path("p"), None, recs),
        Run(Path("v"), None, vla_recs),
        asm,
        lambdas=(0.0, 0.05, 0.15),
    )
    assert curve[0]["planner_share"] <= curve[-1]["planner_share"]
    assert curve[0]["estimated_kj"] >= curve[-1]["estimated_kj"]

    # 3. Frame-0 VLA confidence & counterfactual VP sensitivity probe
    calls = {"n": 0}

    class FakePolicyRpc:
        def call(self, payload):
            calls["n"] += 1
            lang = payload["examples"][0]["lang"]
            chunk = np.zeros((1, 7, 7), dtype=np.float32)
            if "spoon" in lang:
                chunk[0, :, 0] = 0.2  # moves +x directly toward grasp target
            else:
                chunk[0, :, 1] = -0.2  # counterfactual null prompt moves sideways
            return {"data": {"normalized_actions": chunk}}

    class FakeSAM:
        def segment_many(self, image, prompts, threshold=0.5, mask_threshold=0.5):
            h, w = image.shape[:2]
            m = np.zeros((1, h, w), dtype=np.uint8)
            m[0, 5:10, 5:10] = 1
            res = {"masks": m, "boxes": np.array([[5, 5, 10, 10]], dtype=np.float32), "scores": np.array([0.9])}
            return [res for _ in prompts]

    norm_stats = {"q01": np.full(7, -1.0), "q99": np.full(7, 1.0), "mask": np.ones(7, dtype=bool)}
    pol = VpvlaPolicyController(
        "unused.pt",
        policy_rpc=FakePolicyRpc(),  # type: ignore[arg-type]
        sam_client=FakeSAM(),  # type: ignore[arg-type]
        action_norm_stats=norm_stats,
    )
    obs = _dummy_obs("put spoon on towel")
    probe = pol.probe_frame0_confidence(obs, "spoon", "towel", np.array([0.4, 0.0, 0.2]), counterfactual=True)
    assert calls["n"] == 2
    assert probe["vla_target_align"] == pytest.approx(1.0, abs=1e-5)
    assert probe["vla_vp_sensitivity"] > 0.1


def test_online_planner_to_vla_escalation_and_per_subtask_mixed_execution() -> None:
    from vpvla.controllers.base import StepAction
    from vpvla.controllers.task_planners import MoveStep

    pm = SuccessModel(["plan_ok"], tasks=[])
    pm.model.mean, pm.model.std, pm.model.w, pm.model.b = np.array([0.5]), np.array([0.5]), np.array([4.0]), -0.2
    vm = SuccessModel(["grasp_reach_m"], tasks=[])
    vm.model.mean, vm.model.std, vm.model.w, vm.model.b = np.array([0.2]), np.array([1.0]), np.array([0.0]), 0.1
    asm = TwoModelASM(pm, vm)

    # 1. Online Planner -> VLA escalation: planner tries first, fails with 'grasp missed', escalates cleanly to VLA!
    class FailingPlanner:
        def __init__(self) -> None:
            self.pause_between_steps = False
            self.steps = [MoveStep("spoon", "towel")]
            self.step_index = 0
            self.phase = "transit_pregrasp"
            self.stats: dict[str, Any] = {"mode": "planner", "plans": [{"success": True}], "features": {}}
            self.min_grip = 0.0165
            self.ticks = 0

        @property
        def runtime_failure(self) -> str | None:
            return str(self.stats["failure"]) if self.phase == "done" and self.stats.get("failure") else None

        def is_holding(self, obs: Observation) -> bool:
            return False

        def reset(self, key: str, instr: str) -> None:
            self.ticks = 0
            self.phase = "transit_pregrasp"
            self.stats = {"mode": "planner", "plans": [{"success": True}], "features": {}}

        def first_look(self, obs: Observation) -> dict[str, Any]:
            return self.stats

        def step(self, obs: Observation) -> StepAction:
            self.ticks += 1
            if self.ticks >= 2:
                self.phase = "done"
                self.stats["failure"] = "grasp missed"
                return StepAction(np.zeros(3), np.zeros(3), 1.0, terminate=True)
            return StepAction(np.array([0.01, 0.0, 0.0]), np.zeros(3), 1.0, terminate=False)

        def finish_episode(self, s: bool, info: dict[str, Any]) -> dict[str, Any]:
            return dict(self.stats)

    class RecordingPolicy:
        def __init__(self) -> None:
            self.subtask_resets: list[tuple[str, str, str | None, bool]] = []
            self.steps = 0

        def reset(self, key: str, instr: str) -> None:
            pass

        def reset_for_subtask(self, key, atomic, obj, tgt, frame, *, holding=False):
            self.subtask_resets.append((atomic, obj, tgt, holding))

        def step(self, obs: Observation) -> StepAction:
            self.steps += 1
            # Grasp on step 1 (gripper=-1), release on steps 2..4 (gripper=+1)
            grip = -1.0 if self.steps == 1 else 1.0
            return StepAction(np.array([0.0, 0.02, 0.0]), np.zeros(3), grip, terminate=False)

        def finish_episode(self, s: bool, info: dict[str, Any]) -> dict[str, Any]:
            return {"mode": "vla", "steps": self.steps}

    obs = _dummy_obs("put spoon on towel")
    pol = RecordingPolicy()
    sel = SelectorController(FailingPlanner(), pol, asm, escalate_on_failure=True, escalate_margin=0.4)  # type: ignore[arg-type]
    sel.reset("task/0", obs.instruction)
    a1 = sel.step(obs)
    assert sel.choice == "planner" and not a1.terminate
    a2 = sel.step(obs)  # planner hits 'grasp missed' -> immediately escalates to VLA instead of terminating!
    assert sel.escalated is True and sel.choice == "vla" and not a2.terminate
    assert pol.steps == 1 and len(sel.escalation_events) == 1
    fin = sel.finish_episode(True, {})
    assert fin["escalated"] is True and fin["escalation_events"][0]["reason"] == "grasp missed"

    # 2. Per-subtask mixed execution: MoveStep 0 goes to VLA (plan_ok=False), completes grasp->release,
    #    then MoveStep 1 inspects live frame (plan_ok=True) and hands off back to Planner!
    class TwoStepPlanner:
        def __init__(self) -> None:
            self.pause_between_steps = False
            self.steps = [MoveStep("spoon", "towel"), MoveStep("carrot", "plate")]
            self.step_index = 0
            self.phase = "start"
            self.min_grip = 0.0165
            self.stats: dict[str, Any] = {}
            self.planner_steps = 0

        @property
        def runtime_failure(self) -> str | None:
            return None

        def reset(self, key: str, instr: str) -> None:
            self.step_index = 0
            self.phase = "start"

        def first_look(self, obs: Observation) -> dict[str, Any]:
            # Step 0 has bad depth (plan_ok=False) -> routes to VLA!
            self.stats = {"plans": [{"success": False}], "features": {"grasp_reach_m": 0.2}}
            return self.stats

        def inspect_step(self, obs: Observation, step_index: int) -> dict[str, Any]:
            assert obs.instruction == "post-release observation"
            self.step_index = step_index
            self.phase = "transit_pregrasp"
            # Step 1 has clean depth (plan_ok=True) -> routes back to Planner!
            return {"plans": [{"success": True}], "features": {"grasp_reach_m": 0.2}}

        def step(self, obs: Observation) -> StepAction:
            self.planner_steps += 1
            return StepAction(np.array([0.01, 0.0, 0.0]), np.zeros(3), 1.0, terminate=False)

        def finish_episode(self, s: bool, info: dict[str, Any]) -> dict[str, Any]:
            return {"mode": "planner"}

    p2 = TwoStepPlanner()
    pol2 = RecordingPolicy()
    sel2 = SelectorController(p2, pol2, asm, per_subtask_routing=True)  # type: ignore[arg-type]
    assert p2.pause_between_steps is True
    sel2.reset("novel/0", "put spoon on towel and put carrot on plate")
    # 4 VLA steps: 1 closed grasp (finger_mean >= min_grip) + 3 open ticks -> hands off to Step 1!
    for _ in range(4):
        sel2.step(obs)
    assert sel2.choice == "vla"
    sel2.step(_dummy_obs("post-release observation"))
    assert sel2.choice == "planner"
    assert [d["choice"] for d in sel2.subtask_decisions] == ["vla", "planner"]
    assert pol2.subtask_resets[0][:3] == ("put the spoon on the towel", "spoon", "towel")
    assert p2.planner_steps == 1


@pytest.mark.parametrize("mode", ["atomic", "episode"])
def test_selector_preserves_handoff_through_real_policy_rpc(mode: str) -> None:
    from vpvla.controllers.task_planners import MoveStep

    instruction = "put the yellow cube on the plate, then stack the green cube on it"
    obs = _dummy_obs(instruction)
    messages = []

    def predict(payload):
        messages.append(payload["examples"][0]["lang"])
        return {"data": {"normalized_actions": np.ones((1, 7, 7), dtype=np.float32)}}

    policy = VpvlaPolicyController(
        "unused.pt",
        policy_rpc=SimpleNamespace(call=predict),
        action_norm_stats={"q01": -np.ones(7), "q99": np.ones(7)},
    )
    planner = SimpleNamespace(
        steps=[MoveStep("yellow cube", "plate"), MoveStep("green cube", "yellow cube")],
        step_index=0,
        reset=lambda *_: None,
        first_look=lambda *_: {"plans": [{"success": False}]},
        finish_episode=lambda *_: {},
    )
    selector = SelectorController(
        planner,
        policy,
        SimpleNamespace(decide=lambda *_, **kw: {"choice": "vla"}),
        per_subtask_routing=True,
        subtask_prompt=mode,
    )
    selector.reset("task/e27/0", instruction)
    for _ in range(3):
        selector.step(obs)
    expected = "put the yellow cube on the plate" if mode == "atomic" else instruction
    assert len(messages) == 3 and all(text.endswith(expected) for text in messages)
    stats = selector.finish_episode(False, {})
    assert stats["policy_data"]["handoff_used"]
    assert stats["policy_segments"][0]["instruction"] == expected
    assert stats["policy_segments"][0]["steps"] == 3
    assert obs.instruction == instruction
    # Whole-episode selectors must not turn a multi-move command into just its first move.
    whole = SelectorController(planner, policy, selector.asm, handoff_first_look=False)
    whole.reset("task/e27/1", instruction)
    whole.step(obs)
    assert messages[-1].endswith(instruction) and not policy._handoff_used


def test_complete_optimization_sweep_can_be_rescored_without_a_gpu(tmp_path, monkeypatch) -> None:
    import json

    from experiments.paper import sweep_optimizations as sweep
    from vpvla.schema import EpisodeRecord, RunManifest, append_episode, write_manifest

    launched = []

    def simulate(cfg, machine):
        cfg.validate()
        launched.append(cfg.name)
        root = machine.run_dir(cfg.name)
        write_manifest(
            root,
            RunManifest(
                cfg.name,
                cfg.to_dict(),
                git_commit="abc1234",
                provenance={
                    "source_sha256": "fixed",
                    "dirty": False,
                    "commit": "abc1234",
                    "simulator": {"dirty": False, "source_sha256": "same"},
                },
            ),
        )
        if cfg.policy.kind == "mimic":
            assert cfg.workers == 1
        for task in cfg.resolved_tasks():
            for i in range(16):
                append_episode(
                    root,
                    EpisodeRecord(
                        f"{task}/e16/{i}",
                        task,
                        i,
                        16,
                        True,
                        "lift",
                        i < 10,
                        120,
                        wall_seconds=5.0 / cfg.policy.action_stride,
                        layout_truth={"source_xy": [0, i]},
                    ),
                )
        return root

    args = [
        "--out-profile",
        str(tmp_path / "profile.json"),
        "--out-configs-dir",
        str(tmp_path / "configs"),
        "--runs-dir",
        str(tmp_path / "runs"),
    ]
    monkeypatch.setattr(sweep, "run_eval", simulate)
    sweep.main(args)
    assert len(set(launched)) == 22
    expected = (tmp_path / "profile.json").read_bytes()
    assert json.loads(expected)["vlapl"]["winner"]["params"]["action_stride"] == 4
    monkeypatch.setattr(sweep, "run_eval", lambda *args: pytest.fail("launched a worker while rescoring"))
    sweep.main([*args, "--score-only"])
    assert (tmp_path / "profile.json").read_bytes() == expected
    trial = tmp_path / "runs" / launched[0]
    with pytest.raises(ValueError, match="policy"):
        sweep.main([*args, "--score-only", "--vlapl-ckpt", "different.pt"])
    records = trial / "episodes.jsonl"
    records.write_text("\n".join(records.read_text().splitlines()[:-1]))
    with pytest.raises(ValueError, match="64 timed"):
        sweep.main([*args, "--score-only"])
