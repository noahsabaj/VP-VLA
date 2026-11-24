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
from vpvla.services.rpc import RpcClient, RpcServer, ShmRecvCache, ShmSendPool, packb, unpackb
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
