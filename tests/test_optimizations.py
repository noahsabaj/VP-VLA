"""Unit tests for the full optimization stack:
- Shared-memory (SHM) NumPy IPC encode/decode + leak-free cleanup
- Dynamic micro-batching RpcServer (policy, VLM) + error isolation
- VLM deterministic `decompose_task` LRU cache & batched greedy `generate`
- `RobotSpheres`, `MPlibPlanner` screw pre-check, fast float32 `CameraView` & `voxel_downsample`
- Reversible patcher of the mimic-video checkout
- Automated 64-ep Pareto sweep winner selection
"""

from __future__ import annotations

import asyncio
import collections
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import make_frame

from scripts.apply_mimic_video_fast_patch import (
    V2W_BATCH_OLD,
    V2W_GUIDANCE_OLD,
    VAM_PROC_NEW,
    VAM_PROC_OLD,
    VAM_REL,
    VIDEO2WORLD_REL,
    apply_patches,
    check_patches,
    revert_patches,
)
from vpvla.config import EvalConfig, PlannerConfig
from vpvla.controllers.base import DepthImage, Frame, Ref
from vpvla.controllers.geometry import CameraView, _points_in_spheres, voxel_downsample
from vpvla.controllers.motion import SPHERES_JSON, MPlibPlanner, RobotSpheres, widowx_asset_dir
from vpvla.controllers.perception import ObjectLocalizer
from vpvla.controllers.selector import first_look, fit_two_model
from vpvla.controllers.task_planners import parse_vlm_plan, vlm_plan_prompt
from vpvla.schema import EpisodeRecord
from vpvla.services.depth import align_monocular_depth
from vpvla.services.policy import make_policy_handlers
from vpvla.services.rpc import SHM_NAME_MAX, RpcServer, ShmRecvCache, ShmSendPool, packb, unpackb
from vpvla.services.vlm import VLMModel, make_vlm_batch_handler, make_vlm_handler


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

        # A received array stays the same when the next message reuses its slot
        kept = unpackb(packb(large1, shm_pool=pool), shm_cache=recv)
        unpackb(packb(large1 + 1, shm_pool=pool), shm_cache=recv)
        np.testing.assert_array_equal(kept, large1)

        # The transport does not change a 0-d shape or the order of a transposed array
        for arr in (np.array(5.0), large1.T):
            for sender, receiver in ((None, None), (pool, recv)):
                got = unpackb(packb(arr, shm_pool=sender), shm_cache=receiver)
                assert got.shape == arr.shape
                np.testing.assert_array_equal(got, arr)
    finally:
        recv.close()
        pool.close()
        assert len(pool._slots) == 0


def test_dropped_shm_pool_frees_its_segments() -> None:
    pool = ShmSendPool(threshold_bytes=16)
    descriptor = pool.encode_array(np.arange(1000, dtype=np.int32))
    del pool
    gc.collect()
    with pytest.raises(FileNotFoundError):
        ShmRecvCache().decode_descriptor(descriptor)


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

    srv = RpcServer(single_handler, Path("unused"), batch_handler=batch_handler, max_batch_size=4)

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


def test_policy_and_vlm_batch_handlers() -> None:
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
    pol_one, pol_batch = make_policy_handlers(pol)
    replies = pol_batch(
        [
            {"examples": [{"image": [], "lang": "a"}], "do_sample": False},
            {"examples": [{"image": [], "lang": "b"}], "do_sample": False, "type": "infer", "request_id": "r1"},
        ]
    )
    assert pol.batch_sizes == [2]
    assert replies[0]["data"]["normalized_actions"].shape == (1, 7, 7)
    assert replies[1]["data"]["normalized_actions"].shape == (1, 7, 7)
    assert replies[0]["data"]["normalized_actions"][0, 0, 0] == 0.0
    assert replies[1]["data"]["normalized_actions"][0, 0, 0] == 49.0

    # A single request takes the same path, and one without examples is refused either way
    assert replies[0] == {**pol_one({"examples": [{}], "do_sample": False}), "data": replies[0]["data"]}
    np.testing.assert_array_equal(
        pol_one({"examples": [{}]})["data"]["normalized_actions"], replies[0]["data"]["normalized_actions"]
    )
    for handler in (pol_one, lambda req: pol_batch([req, req])):
        with pytest.raises(ValueError, match="examples"):
            handler({"type": "infer"})
        with pytest.raises(ValueError, match="Unsupported policy RPC type"):
            handler({"type": "ping", "examples": [{}]})

    # 2. VLM batch handler batches greedy generate() calls together
    img = np.zeros((16, 16, 3), dtype=np.uint8)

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


def test_vlm_batch_failures_stay_with_their_own_request() -> None:
    detected: list[str] = []

    class FakeVLM:
        def detect_subtask(self, **kwargs):
            detected.append(kwargs["current_subtask"])
            return {"decision": "continue"}

        def decompose_task(self, task_description, max_new_tokens=256):
            raise RuntimeError("CUDA out of memory")

        def generate_batch(self, items):
            raise RuntimeError("batch too large")

        def generate(self, images, prompt, max_new_tokens=384):
            if prompt == "bad":
                raise RuntimeError("bad prompt")
            return {"text": f"single:{prompt}"}

    model = FakeVLM()
    server = RpcServer(
        make_vlm_handler(model), Path("unused"), batch_handler=make_vlm_batch_handler(model), max_batch_size=8
    )
    outcomes = server._dispatch_batch(
        [
            {"action": "detect_subtask", "current_image": None, "current_subtask": "pick"},
            {"action": "generate", "prompt": "p1"},
            {"action": "decompose_task"},
            {"action": "generate", "prompt": "p2"},
            {"action": "generate", "images": 5},
            {"action": "generate", "prompt": "bad"},
        ]
    )
    assert detected == ["pick"]
    assert [ok for ok, _ in outcomes] == [True, True, False, True, False, False]
    assert "CUDA out of memory" in str(outcomes[2][1][0])
    assert outcomes[1][1] == {"text": "single:p1"} and outcomes[3][1] == {"text": "single:p2"}


def test_vlm_decompose_task_lru_cache() -> None:
    vlm = object.__new__(VLMModel)
    vlm._decompose_cache_size = 4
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


def _center_view(**options: Any) -> CameraView:
    """A camera at the robot's base that looks straight at the scene."""
    return CameraView(make_frame(focal=100.0, camera_x=0.0).look(), **options)


def test_geometry_float32_voxel_downsample_and_robot_spheres() -> None:
    pts = np.array(
        [[0.001, 0.001, 0.001], [0.004, 0.002, 0.003], [0.025, 0.015, 0.005], [0.026, 0.016, 0.006]],
        dtype=np.float32,
    )
    down = voxel_downsample(pts, 0.01)
    assert len(down) == 2

    view = _center_view(robot_spheres=np.array([[0.0, 0.0, 0.5, 0.05]], dtype=np.float32))
    cloud = view.obstacle_cloud(voxel=0.01, workspace=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    assert cloud.dtype == np.float32
    assert len(cloud) > 0
    # Center pixel (0, 0, 0.5) was inside the robot sphere so it must be filtered out
    assert float(np.linalg.norm(cloud - np.array([0.0, 0.0, 0.5]), axis=1).min()) >= 0.049


@pytest.mark.parametrize(("precheck", "straight"), [(True, True), (True, False), (False, True)])
def test_mplib_searches_for_a_way_only_without_a_straight_one(tmp_path, monkeypatch, precheck, straight) -> None:
    searched = []

    class Planner:
        def __init__(self, urdf: str, move_group: str) -> None:
            assert Path(urdf).name == "wx250s.urdf"
            self.user_link_names = [move_group, "wrist_link"]
            self.pinocchio_model = SimpleNamespace(
                compute_forward_kinematics=lambda q: None, get_link_pose=lambda i: SimpleNamespace(p=q3, q=q4)
            )

        def update_point_cloud(self, cloud: np.ndarray, resolution: float) -> None:
            self.cloud = cloud

        def plan_screw(self, goal: Any, q: np.ndarray, time_step: float) -> dict[str, Any]:
            return {"status": "Success", "position": np.zeros((3, 8))} if straight else {"status": "screw plan failed"}

        def plan_pose(self, goal: Any, q: np.ndarray, time_step: float, planning_time: float) -> dict[str, Any]:
            searched.append(planning_time)
            return {"status": "Success", "position": np.zeros((5, 8))}

    q3, q4 = np.array([0.1, 0.0, 0.2]), np.array([1.0, 0.0, 0.0, 0.0])
    mplib = SimpleNamespace(Planner=Planner, Pose=lambda p, q: (p, q), set_global_seed=lambda seed: None)
    monkeypatch.setitem(sys.modules, "mplib", mplib)
    monkeypatch.setenv("SIMPLERENV_PATH", str(_fake_simulator(tmp_path / "sim", 1)))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    planner = MPlibPlanner(PlannerConfig(planning_time=0.5, use_screw_precheck=precheck))
    found = planner.plan(np.zeros(8), np.r_[0.2, 0.0, 0.2, q4], _center_view())
    assert found.success and (found.status, len(found.path)) == (
        ("Screw", 3) if precheck and straight else ("Success", 5)
    )
    assert searched == ([] if precheck and straight else [0.5]) and found.path.shape[1] == 6
    # The spheres of the arm are placed by the same model, and each is 2 cm larger than the link that it covers.
    links = json.loads(SPHERES_JSON.read_text())["wrist_link"]
    expected = [[*(np.array(s["center"]) + q3), s["radius"] + 0.02] for s in links]
    np.testing.assert_allclose(RobotSpheres(planner.planner)(np.zeros(8)), expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("shape", [(0, 3), (2000, 3), (40, 50, 3)])
def test_sphere_masking_equals_the_all_pairs_formula(dtype, shape) -> None:
    rng = np.random.default_rng(3)
    pts = rng.uniform(-0.5, 0.5, shape).astype(dtype)
    spheres = np.c_[rng.uniform(-0.4, 0.4, (67, 3)), rng.uniform(0.02, 0.08, 67)]
    spheres[0] = [0.25, 0.0, 0.0, 0.125]
    if pts.size:
        flat = pts.reshape(-1, 3)
        flat[:3] = [[np.nan, 0.0, 0.0], [np.inf, 0.0, 0.0], [0.375, 0.0, 0.0]]  # the last is on the first sphere
    sph = spheres.astype(np.float32)
    with np.errstate(invalid="ignore"):
        d2 = ((pts[..., None, :] - sph[:, :3]) ** 2).sum(-1)
    inside = _points_in_spheres(pts, spheres)
    assert inside.dtype == np.bool_
    np.testing.assert_array_equal(inside, (d2 < sph[:, 3] ** 2).any(axis=-1))
    assert inside.any() == bool(pts.size)
    assert not _points_in_spheres(pts, np.zeros((0, 4))).any()


def _fake_simulator(root: Path, files: int) -> Path:
    urdf_dir = root / "ManiSkill2_real2sim" / "mani_skill2_real2sim" / "assets" / "descriptions" / "widowx_description"
    urdf_dir.mkdir(parents=True)
    for i in range(files):
        (urdf_dir / f"{i}.stl").write_text(str(i))
    return root


def test_parallel_workers_share_one_complete_robot_description(tmp_path: Path) -> None:
    env = {
        **os.environ,
        "SIMPLERENV_PATH": str(_fake_simulator(tmp_path / "sim", 300)),
        "XDG_CACHE_HOME": str(tmp_path / "cache"),
    }
    code = (
        "import sys, time\nfrom pathlib import Path\nfrom vpvla.controllers.motion import widowx_asset_dir\n"
        "Path(sys.argv[1], f'ready{sys.argv[2]}').touch()\n"
        "while not Path(sys.argv[1], 'go').exists(): time.sleep(0.001)\n"
        "print(len(list(widowx_asset_dir().iterdir())))"
    )
    root = Path(__file__).resolve().parents[1]
    workers = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(tmp_path), str(i)],
            cwd=root,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for i in range(4)
    ]
    try:
        while len(list(tmp_path.glob("ready*"))) < 4 and all(w.poll() is None for w in workers):
            time.sleep(0.01)
        (tmp_path / "go").touch()
        results = [w.communicate(timeout=60) for w in workers]
    finally:
        for w in workers:
            w.kill()
    assert [out.strip() for out, _ in results] == ["300"] * 4, [err for _, err in results]
    assert len(list((tmp_path / "cache" / "vpvla_planner").iterdir())) == 1


def test_interrupted_robot_description_copy_is_repaired(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SIMPLERENV_PATH", str(_fake_simulator(tmp_path / "a", 3)))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    copytree = shutil.copytree

    def interrupted(src, dst):
        Path(dst).mkdir()
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copytree", interrupted)
    with pytest.raises(OSError, match="disk full"):
        widowx_asset_dir()
    assert not list((tmp_path / "cache" / "vpvla_planner").iterdir())
    monkeypatch.setattr(shutil, "copytree", copytree)
    first = widowx_asset_dir()
    assert len(list(first.iterdir())) == 3
    monkeypatch.setenv("SIMPLERENV_PATH", str(_fake_simulator(tmp_path / "b", 5)))
    assert widowx_asset_dir() != first and len(list(widowx_asset_dir().iterdir())) == 5


def test_mimic_video_patcher(tmp_path: Path) -> None:
    # apply -> check -> idempotent apply -> revert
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
    assert "NOT PATCHED" in revert_patches(tmp_path)[0]

    # An upstream update between two applies survives the revert, also beside a backup from the earlier script.
    apply_patches(tmp_path)
    backup = v2w_file.with_name(v2w_file.name + ".vpvla_orig")
    backup.write_text(v2w_orig, encoding="utf-8")
    v2w_updated = v2w_orig.replace("header", "header v2")
    v2w_file.write_text(v2w_updated, encoding="utf-8")
    apply_patches(tmp_path)
    assert any("KEPT" in message for message in revert_patches(tmp_path))
    assert v2w_file.read_text(encoding="utf-8") == v2w_updated and backup.is_file()
    backup.write_text(v2w_updated, encoding="utf-8")
    revert_patches(tmp_path)
    assert not backup.exists()

    # One changed upstream file stops the command before either file is written.
    vam_changed = vam_orig.replace("Resize((480, 640))", "Resize((224, 224))")
    vam_file.write_text(vam_changed, encoding="utf-8")
    with pytest.raises(RuntimeError, match="upstream code may have changed"):
        apply_patches(tmp_path)
    assert v2w_file.read_text(encoding="utf-8") == v2w_updated
    assert vam_file.read_text(encoding="utf-8") == vam_changed
    assert not list(tmp_path.rglob("*.vpvla_orig"))

    # The fast image branch is within one float32 rounding step of the original scaling.
    namespace = {"np": np}
    exec(f"class VAM:\n{VAM_PROC_NEW}", namespace)
    pixels = np.resize(np.arange(256, dtype=np.uint8), (480, 640, 3))
    scaled = namespace["VAM"]()._process_image(pixels)
    original = 2.0 * (pixels.transpose(2, 0, 1)[:, None].astype(np.float32) / 255.0 - 0.5)
    assert scaled.dtype == original.dtype == np.float32
    assert np.abs(scaled - original).max() < 2e-7


def test_t2_order_prompt_and_obstacle_cloud_cache() -> None:
    prompt = vlm_plan_prompt("the plate should get the carrot")
    assert "BEFORE" in prompt and '"summary"' in prompt
    (move,), error = parse_vlm_plan(
        '{"feasible": true, "summary": "carrot -> plate", '
        '"steps": [{"object": "carrot", "object_point": [200, 300], "target": "plate", "target_point": [700, 300]}]}',
        640,
        480,
    )
    assert error is None and (move.object.phrase, move.target.phrase) == ("carrot", "plate")

    # Obstacle cloud cache returns identical array instance on repeated calls and clears on fill_missing_depth
    view = _center_view()
    c1 = view.obstacle_cloud(voxel=0.01, workspace=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    c2 = view.obstacle_cloud(voxel=0.01, workspace=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    assert c1 is c2
    view.fill_missing_depth(np.full_like(view.depth, 0.7))
    c3 = view.obstacle_cloud(voxel=0.01, workspace=((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)))
    assert c3 is not c1


def test_monocular_depth_alignment_and_localizer() -> None:
    h, w = 48, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    true_depth = 0.6 + 0.005 * yy + 0.002 * xx
    sensor = true_depth.copy()
    mask = np.zeros((h, w), dtype=bool)
    mask[16:32, 20:40] = True
    sensor[mask] = 0.0  # missing target depth

    # An inverted, depth-linear prediction (higher = closer) is recovered exactly
    mono_disp = 2.0 - 1.5 * true_depth
    completed = align_monocular_depth(sensor, mono_disp, fill_mask=mask)
    np.testing.assert_allclose(completed[mask], true_depth[mask], atol=1e-3)
    np.testing.assert_array_equal(completed[~mask], sensor[~mask])
    # True disparity is not linear in depth, so the local fit is only close
    from_disparity = align_monocular_depth(sensor, 3.0 / true_depth - 1.0, fill_mask=mask)
    np.testing.assert_allclose(from_disparity[mask], true_depth[mask], atol=1e-2)

    # Localizer triggers depth_client when valid_depth_frac < 0.3 and preserves raw valid_depth_frac=0.0
    class FakeSAM:
        def segment(self, image, name, threshold=0.5):
            return {"masks": mask[None].astype(np.uint8), "scores": np.array([0.92], dtype=np.float32)}

    depth_calls = {"n": 0}

    class FakeDepthClient:
        def predict(self, image):
            depth_calls["n"] += 1
            return mono_disp.astype(np.float32)

    intrinsic = np.array([[200.0, 0.0, w / 2.0], [0.0, 200.0, h / 2.0], [0.0, 0.0, 1.0]])
    picture = DepthImage(sensor, intrinsic, np.eye(4))
    frame: Frame = replace(make_frame(), rgb=np.zeros((h, w, 3), dtype=np.uint8), look=lambda: picture)
    localizer = ObjectLocalizer(FakeSAM(), FakeDepthClient(), EvalConfig("x"))  # type: ignore[arg-type]
    feats: dict[str, Any] = {}
    found = localizer.locate(
        frame, CameraView(frame.look()), Ref("spoon"), "grasp", truth=None, features=feats, sam_log=[]
    )
    assert found is not None
    assert depth_calls["n"] == 1
    assert feats["grasp_valid_depth_frac"] == pytest.approx(0.0)
    assert feats["grasp_depth_completed"] is True
    assert feats["grasp_completed_points"] >= 100


def test_selector_picks_the_candidate_features_that_separate_noisy_depth() -> None:
    rng = np.random.default_rng(0)
    recs: list[EpisodeRecord] = []
    y_vla: list[float] = []
    for i in range(40):
        noisy = i >= 20
        rough = float(0.18 + rng.uniform(0.0, 0.04)) if noisy else float(0.005 + rng.uniform(0.0, 0.004))
        look = {
            "plans": [{"success": True, "ee_path_length": 0.25, "ee_straight_length": 0.22}],
            "features": {
                "grasp_valid_depth_frac": 1.0,
                "place_valid_depth_frac": 1.0,
                "grasp_depth_roughness_rel": rough,
                "place_depth_roughness_rel": rough,
                "grasp_turn_rad": 0.1,
                "grasp_reach_m": 0.2,
            },
        }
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
                controller={"task_source": "rule", "vlm_plan_feasible": True, "sessions": [look]},
            )
        )
        y_vla.append(0.8)

    plain = ["plan_ok", "plan_path_ratio", "grasp_valid_depth_frac"]
    asm = fit_two_model(
        recs,
        np.array(y_vla, dtype=np.float64),
        planner_candidates=[plain, [*plain, "grasp_depth_roughness_rel", "place_depth_roughness_rel"]],
        task_columns=[],
    )
    assert "grasp_depth_roughness_rel" in asm.planner.features
    assert asm.decide(first_look(recs[0].controller), recs[0].task, "")["choice"] == "planner"
    assert asm.decide(first_look(recs[-1].controller), recs[-1].task, "")["choice"] == "vla"
