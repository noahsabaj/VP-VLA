"""Tests for MissingDepth, NVML GPUEnergy, NullController, and Mimic+VLM selector validation."""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from helpers import make_obs

from vpvla.config import EvalConfig, MachineConfig, NoiseConfig, PlannerConfig, PolicyConfig
from vpvla.controllers import (
    CameraView,
    MotionExecutor,
    ObjectLocalizer,
    PickAndPlaceController,
    PlanResult,
    SimTruth,
)
from vpvla.runner import ServerEndpoints, build_server_plan, worker
from vpvla.scenes import DepthNoise, MissingDepth, RGBNoise
from vpvla.schema import EpisodeRecord, load_episodes
from vpvla.sim.energy import GPUEnergy, NullController, measure_idle_power
from vpvla.sim.evaluator import evaluate_episode


class _FakeNvmlLib:
    def __init__(self, values_mj: list[int], fail_code: int = 0) -> None:
        self._values = list(values_mj)
        self._fail_code = fail_code

    def nvmlInit_v2(self) -> int:
        return self._fail_code

    def nvmlDeviceGetHandleByIndex_v2(self, index, handle_ref) -> int:
        handle_ref._obj.value = index.value + 1
        return self._fail_code

    def nvmlDeviceGetTotalEnergyConsumption(self, handle, val_ref) -> int:
        val_ref._obj.value = self._values.pop(0)
        return self._fail_code


class _FakePlanner:
    name = "fake"

    def seed(self, value: int) -> None:
        pass

    def fk(self, q_arm: np.ndarray) -> np.ndarray:
        return np.array([q_arm[0], q_arm[1], q_arm[2], 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def plan(self, qpos: np.ndarray, goal_pose: np.ndarray, view: CameraView) -> PlanResult:
        start = np.r_[qpos[:3], 0.0, 0.0, 0.0]
        end = np.r_[goal_pose[:3], 0.0, 0.0, 0.0]
        return PlanResult(True, np.stack([start, end]), 0.01, "Success")


class _FakeSAM:
    model_name = "SAM31Model"

    def segment(self, image: np.ndarray, prompt: str, threshold: float = 0.5):
        mask = np.zeros(image.shape[:2], dtype=bool)
        if "towel" in prompt or "plate" in prompt:
            mask[16:28, 16:28] = True
        else:
            mask[4:12, 4:12] = True
        return {"masks": [mask], "scores": np.array([0.92])}


_make_obs = partial(make_obs, gray=128)


def test_missing_depth_determinism_and_stream_isolation() -> None:
    md_a = MissingDepth("target", seed=7)
    md_b = MissingDepth("target", seed=7)
    draws_a = [md_a.new_episode(f"PutCarrotOnPlateInScene-v0/e16/{i}") for i in range(20)]
    draws_b = [md_b.new_episode(f"PutCarrotOnPlateInScene-v0/e16/{i}") for i in range(20)]
    assert draws_a == draws_b
    assert any(draws_a) and not all(draws_a)

    # Sink basket scenes are never dropped
    assert all(not md_a.new_episode(f"PutEggplantInBasketScene-v0/e16/{i}") for i in range(30))
    assert all(not md_a.new_episode(f"NovelCarrotInBasket-v0/e18/{i}") for i in range(30))
    assert MissingDepth.SCENE_TARGETS == ("PutEggplantInBasketScene-v0", "NovelCarrotInBasket-v0")
    always = MissingDepth("target", seed=7, p=1.0)
    assert always.new_episode("PutCarrotOnPlateInScene-v0/e16/0")
    assert not any(always.new_episode(f"{task}/e16/0") for task in MissingDepth.SCENE_TARGETS)
    assert not MissingDepth("none", seed=7).new_episode("PutCarrotOnPlateInScene-v0/e16/0")

    # DepthNoise + RGBNoise RNG streams stay unchanged regardless of MissingDepth
    dn1, dn2 = DepthNoise("harsh", seed=7), DepthNoise("harsh", seed=7)
    rn1, rn2 = RGBNoise("harsh", seed=7), RGBNoise("harsh", seed=7)
    dn1.new_episode("PutCarrotOnPlateInScene-v0/e16/3")
    rn1.new_episode("PutCarrotOnPlateInScene-v0/e16/3")
    MissingDepth("target", seed=7).new_episode("PutCarrotOnPlateInScene-v0/e16/3")
    dn2.new_episode("PutCarrotOnPlateInScene-v0/e16/3")
    rn2.new_episode("PutCarrotOnPlateInScene-v0/e16/3")

    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    dep = np.full((16, 16), 0.5, dtype=np.float64)
    np.testing.assert_array_equal(dn1.apply(dep), dn2.apply(dep))
    np.testing.assert_array_equal(rn1.apply(img), rn2.apply(img))


def test_camera_view_and_planner_mask_target_depth() -> None:
    seg = np.zeros((32, 32), dtype=np.int32)
    seg[16:28, 16:28] = 42  # target actor pixels
    obs = _make_obs(actor_seg=seg, sim_truth=SimTruth(target_actor_ids=(42,)))

    dn1 = DepthNoise("harsh", seed=3)
    dn2 = DepthNoise("harsh", seed=3)
    dn1.new_episode("PutSpoonOnTableClothInScene-v0/e16/1")
    dn2.new_episode("PutSpoonOnTableClothInScene-v0/e16/1")
    view_clean = CameraView(obs.camera, noise=dn1, no_depth_ids=())
    view_masked = CameraView(obs.camera, noise=dn2, no_depth_ids=(42,))

    # Non-target pixels match identically after DepthNoise
    np.testing.assert_array_equal(view_clean.depth[seg != 42], view_masked.depth[seg != 42])
    assert np.all(view_masked.depth[seg == 42] == 0.0)

    # Pick with a key whose CRC32 MissingDepth("target", seed=0) draws True
    md = MissingDepth("target", seed=0)
    chosen_key = next(
        f"PutSpoonOnTableClothInScene-v0/e16/{i}"
        for i in range(50)
        if md.new_episode(f"PutSpoonOnTableClothInScene-v0/e16/{i}")
    )
    ctrl = PickAndPlaceController(
        MotionExecutor(_FakePlanner(), robot_spheres=lambda _q: np.zeros((0, 4)), planner_seed=0),
        ObjectLocalizer(_FakeSAM(), target_source="camera"),
        missing_depth=MissingDepth("target", seed=0),
    )
    ctrl.reset(chosen_key, obs.instruction)
    stats = ctrl.first_look(obs)
    assert stats["missing_depth"] == "target"
    assert stats["target_depth_missing"] is True
    assert stats["features"]["place_valid_depth_frac"] == pytest.approx(0.0)

    # Without segmentation the fault cannot be injected. Only an episode that needs it is refused.
    obs.camera.actor_seg = None
    ctrl.reset(chosen_key, obs.instruction)
    with pytest.raises(ValueError, match="requires target segmentation"):
        ctrl._view(obs)
    ctrl.reset("NovelCarrotInBasket-v0/e18/0", obs.instruction)
    np.testing.assert_array_equal(ctrl._view(obs).depth, obs.camera.depth)


def test_valid_fraction_counts_mask_pixels_inside_the_depth_range() -> None:
    obs = _make_obs()
    obs.camera.depth[0, :6] = [0.0, 1e-3, 0.0011, 1.0, 1.9999, 2.0]
    view = CameraView(obs.camera)
    mask = np.zeros((32, 32), dtype=np.uint8)
    assert view.valid_fraction(mask) == 0.0
    mask[0, :6] = 1
    assert view.valid_fraction(mask) == 0.5
    assert len(view.points(mask)) == 3


def test_paired_depth_perturbs_destination_without_changing_source_or_original_frame(tmp_path, monkeypatch):
    key = "NovelEggplantOnPlate-v0/e34/0"
    path = tmp_path / "patterns.npz"
    np.savez(path, episodes=[key], frames=["left"], rows0=[2], state0=[0, 2], error0=[0, 0.12])
    monkeypatch.setenv("VPVLA_DEPTH_BANK", str(path))
    seg = np.zeros((32, 32), dtype=np.int32)
    seg[16:28, 16:28] = 42
    obs = _make_obs(actor_seg=seg, sim_truth=SimTruth(target_actor_ids=(42,)))
    for mode, returned in (("paired_gaps", 0.5), ("paired_signed", 0.62)):
        ctrl = PickAndPlaceController(
            MotionExecutor(_FakePlanner(), robot_spheres=lambda _q: np.zeros((0, 4)), planner_seed=0),
            ObjectLocalizer(_FakeSAM(), target_source="camera"),
            missing_depth=MissingDepth(mode, seed=0),
        )
        ctrl.reset(key, obs.instruction)
        observed = ctrl._view(obs)
        assert np.all(observed.depth[seg != 42] == 0.5)
        assert np.all(observed.depth[16:28, 16:22] == 0.0)
        np.testing.assert_allclose(observed.depth[16:28, 22:28], returned)
        assert ctrl.stats["first_target_dropout"]["removed"] == 72
        assert np.all(obs.camera.depth == 0.5)


def test_gpu_energy_null_controller_and_evaluator_recording(tmp_path) -> None:
    lib = _FakeNvmlLib([10_000, 12_500, 20_000, 25_000])
    meter = GPUEnergy(0, lib=lib)
    assert meter.joules() == pytest.approx(10.0)
    assert meter.joules() == pytest.approx(12.5)

    t_calls = iter([100.0, 110.0])
    slept: list[float] = []
    idle = measure_idle_power(meter, 10.0, settle=2.0, clock=lambda: next(t_calls), sleep=slept.append)
    assert slept == [2.0, 10.0]
    assert idle["joules"] == pytest.approx(5.0)
    assert idle["watts"] == pytest.approx(0.5)

    with pytest.raises(RuntimeError, match="nvmlInit_v2"):
        GPUEnergy(0, lib=_FakeNvmlLib([], fail_code=3))

    class _FakeAdapter:
        def reset(self, *args, **kwargs):
            return _make_obs()

        def step(self, action, **kwargs):
            return _make_obs(), True, True, {"episode_stats": {"moved": True}}

        def layout_truth(self, ep_id: int):
            return None

    eval_meter = GPUEnergy(0, lib=_FakeNvmlLib([50_000, 53_250]))
    run_dir = tmp_path / "energy_run"
    rec = evaluate_episode(
        _FakeAdapter(),
        NullController(),
        "PutSpoonOnTableClothInScene-v0",
        0,
        run_dir,
        save_video=False,
        gpu_energy=eval_meter,
    )
    assert rec.gpu_energy_joules == pytest.approx(3.25)
    assert rec.controller["mode"] == "null"
    reloaded = load_episodes(run_dir)
    assert reloaded[0].gpu_energy_joules == pytest.approx(3.25)

    # Backward compatibility when gpu_energy_joules is absent in legacy JSON
    legacy_rec = EpisodeRecord.from_dict(
        {
            "episode_key": "k",
            "task": "PutSpoonOnTableClothInScene-v0",
            "episode_id": 1,
            "layout_seed": 16,
            "layout_per_episode": True,
            "instruction": "put spoon on towel",
            "success": False,
            "steps": 10,
            "wall_seconds": 1.0,
        }
    )
    assert legacy_rec.gpu_energy_joules is None


def test_worker_meters_the_configured_gpu(tmp_path, monkeypatch) -> None:
    meters = []
    monkeypatch.delenv("ENERGY_GPU", raising=False)
    monkeypatch.setattr(worker, "GPUEnergy", lambda index: ("meter", index))
    monkeypatch.setattr(worker, "SimplerAdapter", lambda *args, **kwargs: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(worker, "build_controller", lambda *args: NullController())

    def episode(**kwargs):
        meters.append(kwargs["gpu_energy"])
        return SimpleNamespace(success=True, steps=1, wall_seconds=0.0)

    monkeypatch.setattr(worker, "evaluate_episode", episode)
    for measure in (True, False):
        cfg = EvalConfig(name="energy", controller="null", gpu=2, workers=1, measure_energy=measure)
        job = {
            "config": cfg.to_dict(),
            "endpoints": ServerEndpoints().to_dict(),
            "machine": asdict(MachineConfig()),
            "run_dir": str(tmp_path),
            "items": [["PutSpoonOnTableClothInScene-v0", 0]],
        }
        assert worker.run_worker_job(json.loads(json.dumps(job))) == [True]
    assert meters == [("meter", 2), None]


def test_config_validation_for_missing_depth_energy_and_mimic_vlm_selector(tmp_path) -> None:
    cfg = EvalConfig(
        name="mimic_vlm_sel",
        controller="selector",
        selector_path="asm.json",
        noise=NoiseConfig(depth="harsh", missing_depth="target", seed=0),
        planner=PlannerConfig(task_source="vlm"),
        policy=PolicyConfig(kind="mimic"),
        measure_energy=True,
        workers=1,
    )
    cfg.validate()
    roundtrip = EvalConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert roundtrip.noise.missing_depth == "target"
    assert roundtrip.measure_energy is True

    machine = MachineConfig(
        sam31_python="/envs/sam31/bin/python",
        vlm_python="/envs/sam3/bin/python",
        mimic_python="/envs/mimic/bin/python",
        mimic_checkpoints="/ckpts/mimic",
    )
    ep, specs = build_server_plan(cfg, machine, tmp_path, ports=[21001, 21002, 21003])
    assert [s.name for s in specs] == ["policy", "planner_sam", "planner_vlm"]
    assert ep.planner_vlm_port == 21003 and ep.vp_vlm_port is None

    with pytest.raises(ValueError, match="task_source='rule' or 'vlm'"):
        EvalConfig(
            name="bad_mimic_vp",
            controller="selector",
            selector_path="asm.json",
            planner=PlannerConfig(task_source="vp"),
            policy=PolicyConfig(kind="mimic"),
        ).validate()

    with pytest.raises(ValueError, match="workers=1"):
        EvalConfig(name="bad_energy", controller="vla", measure_energy=True, workers=4).validate()

    with pytest.raises(ValueError, match="missing_depth"):
        NoiseConfig(missing_depth="bogus").validate()

    # Task-agnostic ASM (--no-task-columns -> task_columns=[]) scores unseen novel tasks
    from vpvla.controllers.selector import fit_two_model

    rec_train = EpisodeRecord(
        episode_key="PutSpoonOnTableClothInScene-v0/e11/0",
        task="PutSpoonOnTableClothInScene-v0",
        episode_id=0,
        layout_seed=11,
        layout_per_episode=True,
        instruction="put spoon on towel",
        success=True,
        steps=20,
        wall_seconds=1.0,
        controller={"plans": [{"success": True, "ee_path_length": 0.2, "ee_straight_length": 0.2}], "features": {}},
    )
    asm_agnostic = fit_two_model([rec_train, rec_train], np.array([0.0, 1.0]), task_columns=[])
    dec = asm_agnostic.decide(rec_train.controller, "NovelThreeStep-v0")
    assert dec["choice"] == "planner"
    assert dec["p_planner"] > 0.99 and dec["p_vla"] == pytest.approx(0.5)


def test_services_import_without_circular_import_and_gpu_guard_strips_delimiter(monkeypatch) -> None:
    import subprocess
    import sys

    for mod in ("vpvla.services.sam31", "vpvla.services.vlm", "vpvla.services.mimic_video"):
        res = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Importing {mod} failed: {res.stderr}"

    from vpvla.runner import gpu_guard

    called: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(gpu_guard, "nodes", lambda: (("/dev/nvidia1",), ("/dev/nvidia0",)))
    monkeypatch.setattr(gpu_guard, "restrict", lambda *_a, **_kw: None)
    monkeypatch.setattr(gpu_guard.os, "execvp", lambda file, args: called.append((file, list(args))))

    gpu_guard.main(["--", "true"])
    assert called == [("true", ["true"])]


def test_simpler_adapter_apply_layout_does_not_drift_across_episodes() -> None:
    from types import SimpleNamespace

    from vpvla.scenes import draw_bridge_layouts, get_task
    from vpvla.sim.adapter import SimplerAdapter

    orig_xy = [
        np.array([[-0.16, 0.0], [-0.16, 0.15]], dtype=np.float64),
        np.array([[-0.08, -0.05], [-0.20, 0.05]], dtype=np.float64),
    ]
    orig_quat = [
        np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    ]
    fake_unwrapped = SimpleNamespace(
        _xy_configs=[np.array(c, copy=True) for c in orig_xy],
        _quat_configs=[np.array(c, copy=True) for c in orig_quat],
    )
    adapter = object.__new__(SimplerAdapter)
    adapter.spec = get_task("PutSpoonOnTableClothInScene-v0")
    adapter.env = SimpleNamespace(unwrapped=fake_unwrapped)
    adapter._orig_xy_configs = [np.array(c, copy=True) for c in orig_xy]
    adapter._orig_quat_configs = [np.array(c, copy=True) for c in orig_quat]

    for ep in (0, 1, 2, 7, 50):
        adapter.apply_layout(layout_seed=16, layout_per_episode=True, episode_id=ep)
        exp_xy, exp_quat = draw_bridge_layouts(orig_xy, orig_quat, np.random.default_rng([16, ep]), 1, 1)
        np.testing.assert_allclose(fake_unwrapped._xy_configs[0], exp_xy[0], atol=1e-12)
        np.testing.assert_allclose(fake_unwrapped._quat_configs[0], exp_quat[0], atol=1e-12)

    adapter.apply_layout(layout_seed=None, layout_per_episode=False, episode_id=0)
    assert len(fake_unwrapped._xy_configs) == 2
    np.testing.assert_allclose(fake_unwrapped._xy_configs[1], orig_xy[1], atol=1e-12)


def test_fixed_count_partial_depth_and_exempt_static_basket():
    from experiments.transfer.partial_config import partial_runs

    configs = partial_runs()
    assert len({c.name for c in configs}) == 8
    assert all(c.layouts.seed == 27 and c.layouts.episodes == 32 and not c.needs_depth_server() for c in configs)
    target = np.zeros((30, 40), bool)
    target[8:20, 7:32] = True
    key = "NovelSpongeOnPlate-v0/e27/6"
    dropped = {}
    for cfg in configs:
        assert cfg.controller == "planner"
        mode = cfg.noise.missing_depth
        pattern, fraction = MissingDepth.PARTIAL[mode]
        fault = MissingDepth(mode, seed=0)
        assert not fault.new_episode("NovelCarrotInBasket-v0/e27/6")
        assert fault.new_episode(key)
        mask, side = fault.partial_mask(target)
        np.testing.assert_array_equal(mask, fault.partial_mask(target)[0])
        assert not (mask & ~target).any()
        assert mask.sum() == round(fraction * target.sum())
        if pattern == "side":
            x = np.nonzero(mask)[1]
            keep = np.nonzero(target & ~mask)[1]
            assert (x.max() <= keep.min()) if side == "left" else (x.min() >= keep.max())
        dropped[pattern, fraction] = mask
    for pattern in ("scatter", "side"):
        assert not (dropped[pattern, 0.5] & ~dropped[pattern, 0.8]).any()
    assert np.any(dropped["scatter", 0.8] != dropped["side", 0.8])


def test_destination_plane_preserves_obstacles_and_partial_pixels():
    seg = np.zeros((32, 32), dtype=np.int32)
    seg[16:28, 16:28] = 42
    # Deliberately wrong truth verifies that the correction only uses the detected mask and calibration.
    obs = _make_obs(
        actor_seg=seg, sim_truth=SimTruth(target_actor_ids=(42,), place_target={"center": [8, 9], "center3": [8, 9, 10]})
    )
    ctrl = PickAndPlaceController(
        MotionExecutor(_FakePlanner(), robot_spheres=lambda _q: np.zeros((0, 4)), planner_seed=0),
        ObjectLocalizer(_FakeSAM(), target_plane=True),
        missing_depth=MissingDepth("target_side_50", seed=0),
    )
    ctrl.reset("PutSpoonOnTableClothInScene-v0/e27/7", obs.instruction)
    stats = ctrl.first_look(obs)
    assert stats["first_target_dropout"]["removed"] == 72 and stats["initial_place_error_xy"] > 1
    assert stats["features"]["place_plane_used"] and stats["features"]["place_valid_depth_frac"] == 0.5
    assert stats["features"]["place_plane_shift_m"] == pytest.approx(0.02, abs=1e-6)
    assert "grasp_plane_used" not in stats["features"]
    np.testing.assert_allclose(ctrl.place.center, [0.255, 0.055], atol=1e-6)
    view = ctrl._view(obs)
    assert (view.depth == 0).sum() == 72
    np.testing.assert_equal(obs.camera.depth, 0.5)
    before = view.obstacle_cloud().copy()
    original = ObjectLocalizer(_FakeSAM()).locate(obs, view, "towel", "place")
    assert original is not None and abs(original.center[0] - 0.255) == pytest.approx(0.02, abs=1e-6)
    corrected = ctrl.localizer.locate(obs, view, "towel", "place")
    np.testing.assert_array_equal(view.obstacle_cloud(), before)
    np.testing.assert_array_equal(original.points_xy, corrected.points_xy)
    assert original.top == corrected.top and original.bottom == corrected.bottom
    assert CameraView(obs.camera).horizontal_center(seg > 0, view.object_points(seg > 0)) is None
    assert view.horizontal_center(seg > 0, np.zeros((4, 3))) is None


def test_oblique_plane_uses_world_height_and_rejects_impossible_depth():
    obs = _make_obs()
    angle = 0.3
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    obs.camera.base_from_cam[:3, :3] = rotation
    obs.camera.base_from_cam[:3, 3] = [0.2, 0, -0.25]
    v, u = np.mgrid[0:32, 0:32]
    depth = 0.5 / (c - (u - 16) / 50 * s)
    mask = (u >= 6) & (u < 27) & (v >= 6) & (v < 27)
    obs.camera.depth = depth
    view = CameraView(obs.camera)
    view.depth[mask & (u < 17)] = 0
    points = view.object_points(mask)
    assert np.ptp(points[:, 2]) < 1e-6
    expected = [0.2 + 0.5 * np.tan(angle), 0]
    np.testing.assert_allclose(view.horizontal_center(mask, points), expected, atol=1e-6)
    assert view.horizontal_center(mask, points - 10) is None


def test_one_extra_view_is_calibrated_and_depth_only():
    from experiments.transfer.view_config import view_runs
    from vpvla.controllers.geometry import pose_to_mat
    from vpvla.sim.adapter import side_pose

    cams = view_runs()
    assert len(cams) == 4 and all(not c.needs_depth_server() for c in cams)
    assert {c.planner.depth_completion for c in cams} == {"none", "second_view", "second_shared", "target_plane"}
    first = _make_obs()
    second = _make_obs()
    transform = np.eye(4)
    transform[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    cv, pose = side_pose(transform)
    # Optical forward maps to SAPIEN +x. SAPIEN +y is the opposite of CV right.
    body = pose_to_mat(pose)
    np.testing.assert_allclose(cv[:3, 3], [0, 0.07, 0])
    np.testing.assert_allclose(body[:3, 0], cv[:3, 2], atol=1e-7)
    np.testing.assert_allclose(body[:3, 1], -cv[:3, 0], atol=1e-7)
    first.camera.depth[10:20, :] = 0
    second.camera.base_from_cam[0, 3] += 0.07
    primary = CameraView(first.camera)
    original = primary.obstacle_cloud()
    fused = primary.supplement(CameraView(second.camera))
    np.testing.assert_equal(fused.depth[10:20, :7], 0)
    np.testing.assert_allclose(fused.depth[10:20, 7:], 0.5)
    np.testing.assert_equal(fused.depth[:10, :], 0.5)
    assert primary.obstacle_cloud() is original
    np.testing.assert_equal(primary.depth[10:20, :], 0)
    # Two projected rays land on the same pixel, with a nearer point at half depth.
    second.camera.depth[:] = 0
    second.camera.depth[14, 5] = 0.5
    second.camera.depth[14, 1] = 0.5 * 7 / 11
    fused = primary.supplement(CameraView(second.camera))
    assert fused.depth[14, 12] == pytest.approx(0.5 * 7 / 11, abs=1e-6)
    assert np.count_nonzero(fused.depth[10:20, :]) == 1


def test_spend_one_observation_only_during_the_first_move():
    seg = np.zeros((32, 32), dtype=np.int32)
    seg[16:28, 16:28] = 42
    obs = _make_obs(actor_seg=seg, sim_truth=SimTruth(target_actor_ids=(42,)))
    calls = []
    obs.acquire_side_view = lambda: calls.append(1) or obs.camera
    for mode in ("none", "second_view", "second_shared"):
        ctrl = PickAndPlaceController(
            MotionExecutor(_FakePlanner(), robot_spheres=lambda _q: np.zeros((0, 4)), planner_seed=0),
            ObjectLocalizer(_FakeSAM(), measure_shift=True),
            missing_depth=MissingDepth("target_mixed_80", seed=0),
            second_view=mode,
        )
        for i in (0, 1):
            calls.clear()
            ctrl.reset(f"PutSpoonOnTableClothInScene-v0/e27/{i}", obs.instruction)
            ctrl.first_look(obs)
            assert not calls
            pattern = ctrl.stats["first_target_dropout"]["pattern"]
            assert (pattern == "scatter") == (i % 2 == 0)
            view = ctrl._view(obs)
            new = ctrl._destination_view(obs, view)
            assert len(calls) == int(mode != "none")
            if mode == "second_view":
                assert (new.depth == 0).sum() == 0
            else:
                np.testing.assert_allclose(new.depth, view.depth)
            assert ctrl._destination_view(obs, view) is view
            ctrl.step_index = 1
            assert ctrl._destination_view(obs, view) is view
            assert len(calls) == int(mode != "none")
