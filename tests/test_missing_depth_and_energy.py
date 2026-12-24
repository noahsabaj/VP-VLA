"""Tests for simulated depth errors and their completion, NVML GPUEnergy, NullController and selector validation."""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from helpers import FixedSam, Robot, make_frame, make_planner, play

from vpvla.config import EvalConfig, MachineConfig, NoiseConfig, PlannerConfig, PolicyConfig
from vpvla.controllers.base import DepthImage, Episode, Frame, Move, Ref, SimTruth, StepAction
from vpvla.controllers.geometry import CameraView, pose_to_mat
from vpvla.controllers.perception import ObjectLocalizer
from vpvla.controllers.selector import first_look, fit_two_model
from vpvla.runner import worker
from vpvla.scenes import DepthNoise, MissingDepth, RGBNoise, draw_bridge_layouts, get_task
from vpvla.schema import EpisodeRecord, load_episodes
from vpvla.sim.adapter import EpisodeCameras, SimplerAdapter, side_pose
from vpvla.sim.energy import GPUEnergy, NullController, measure_idle_power
from vpvla.sim.evaluator import evaluate_episode

SPOON_TASK = "PutSpoonOnTableClothInScene-v0"
MOVES = (Move(0, Ref("spoon"), Ref("towel")), Move(1, Ref("carrot"), Ref("plate")))
TARGET = np.zeros((32, 32), dtype=bool)  # where the simulator sees the place target
TARGET[16:28, 16:28] = True
SAM = FixedSam(spoon=(4, 12), carrot=(4, 12), towel=(16, 28), plate=(16, 28))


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


def test_missing_depth_determinism_and_stream_isolation() -> None:
    def missing(task: str, mode: str = "target") -> list[bool]:
        return [MissingDepth(mode, f"{task}/e16/{i}", None).missing for i in range(40)]

    draws = missing("PutCarrotOnPlateInScene-v0")
    assert draws == missing("PutCarrotOnPlateInScene-v0") and 10 < sum(draws) < 30
    assert draws[:8] == [True, False, True, False, True, True, True, True]  # as in the recorded runs
    assert not any(missing("PutCarrotOnPlateInScene-v0", "none"))
    assert all(missing("PutCarrotOnPlateInScene-v0", "target_side_50"))
    # Sink basket scenes are never dropped
    assert MissingDepth.SCENE_TARGETS == ("PutEggplantInBasketScene-v0", "NovelCarrotInBasket-v0")
    assert not any(
        any(missing(task, mode)) for task in MissingDepth.SCENE_TARGETS for mode in ("target", "target_side_50")
    )

    # The streams of the color and depth noise do not depend on MissingDepth
    key = "PutCarrotOnPlateInScene-v0/e16/3"
    rgb, depth = np.full((32, 32, 3), 120, dtype=np.uint8), DepthImage(np.full((32, 32), 0.5), np.eye(3), np.eye(4))
    for mode in ("none", "target", "target_scatter_50"):
        cameras = EpisodeCameras(NoiseConfig(depth="harsh", rgb="harsh", missing_depth=mode), None, key)
        expected, colors = DepthNoise("harsh", key), RGBNoise("harsh", key)
        for _ in range(2):  # every look draws new pixel noise from the same stream
            seen = cameras.look(depth, TARGET)
            np.testing.assert_array_equal(seen.depth[~TARGET], expected.apply(depth.depth)[~TARGET])
            np.testing.assert_array_equal(seen.base_from_cam, expected.pose_error)
            np.testing.assert_array_equal(cameras.rgb.apply(rgb), colors.apply(rgb))
        assert np.all(depth.depth == 0.5)  # the simulator's own picture stays as it is


def _first_look(cameras: EpisodeCameras, truth: SimTruth | None = None, **settings: Any) -> dict[str, Any]:
    """What a planner sees on a first frame whose depth has these errors."""
    options = {"truth": truth} if truth else {}
    frame = make_frame(cameras=cameras, target=TARGET, **options)
    planner = make_planner(*MOVES[:1], localizer=SAM, **settings)
    return first_look(planner.start(Episode("k", "put the spoon on the towel", frame)).result())


def test_the_planner_loses_the_depth_of_the_target() -> None:
    dropped = EpisodeCameras(NoiseConfig(depth="harsh", missing_depth="target"), None, f"{SPOON_TASK}/e16/1")
    kept = EpisodeCameras(NoiseConfig(depth="harsh"), None, f"{SPOON_TASK}/e16/1")
    assert dropped.record == {"target_depth_missing": True} and kept.record == {"target_depth_missing": False}
    without, whole = _first_look(dropped)["features"], _first_look(kept)["features"]
    assert without["place_valid_depth_frac"] == 0.0 and whole["place_valid_depth_frac"] > 0.8
    assert without["grasp_valid_depth_frac"] == whole["grasp_valid_depth_frac"]
    assert dropped.record == {"target_depth_missing": True}  # all of it, so there is no pattern to describe


def test_valid_fraction_counts_mask_pixels_inside_the_depth_range() -> None:
    picture = make_frame().look()
    picture.depth[0, :6] = [0.0, 1e-3, 0.0011, 1.0, 1.9999, 2.0]
    view = CameraView(picture)
    mask = np.zeros((32, 32), dtype=np.uint8)
    assert view.valid_fraction(mask) == 0.0
    mask[0, :6] = 1
    assert view.valid_fraction(mask) == 0.5
    assert len(view.points(mask)) == 3


def test_paired_depth_perturbs_destination_without_changing_source_or_original_frame(tmp_path):
    key, bank = "NovelEggplantOnPlate-v0/e34/0", tmp_path / "patterns.npz"
    np.savez(bank, episodes=[key], frames=["left"], rows0=[2], state0=[0, 2], error0=[0, 0.12])
    for mode, returned in (("paired_gaps", 0.5), ("paired_signed", 0.62)):
        cameras, original = EpisodeCameras(NoiseConfig(missing_depth=mode), bank, key), make_frame().look()
        observed = cameras.look(original, TARGET)
        assert np.all(observed.depth[~TARGET] == 0.5)
        assert np.all(observed.depth[16:28, 16:22] == 0.0)
        np.testing.assert_allclose(observed.depth[16:28, 22:28], returned)
        assert cameras.record["target_depth_missing"] and cameras.record["first_target_dropout"]["removed"] == 72
        assert np.all(original.depth == 0.5)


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

    class Adapter:
        spec = get_task(SPOON_TASK)

        def reset(self, episode_id: int, key: str, *_args: Any) -> Episode:
            return Episode(key, "put the spoon on the towel", make_frame())

        def step(self, action: StepAction) -> tuple[Frame, bool, bool, dict[str, Any]]:
            assert not action.to_env_vector()[:6].any() and action.gripper == 1.0
            return make_frame(1, last=action), True, True, {"episode_stats": {"moved": True}}

        def layout_truth(self, episode_id: int) -> None:
            return None

    spec = EvalConfig("x", controller="null", save_videos=False)
    eval_meter = GPUEnergy(0, lib=_FakeNvmlLib([50_000, 53_250]))
    run_dir = tmp_path / "energy_run"
    rec = evaluate_episode(Adapter(), NullController(), spec, 0, run_dir, bank=None, recorder=None, energy=eval_meter)
    assert rec.gpu_energy_joules == pytest.approx(3.25)
    assert rec.controller == {"sessions": []}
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
    assert legacy_rec.gpu_energy_joules is None and legacy_rec.depth_faults == {}


def test_worker_meters_the_configured_gpu(tmp_path, monkeypatch) -> None:
    meters = []
    monkeypatch.delenv("ENERGY_GPU", raising=False)
    monkeypatch.setattr(worker, "GPUEnergy", lambda index: ("meter", index))
    monkeypatch.setattr(worker, "SimplerAdapter", lambda *args, **kwargs: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(worker, "build_controller", lambda *args: NullController())

    def episode(*args, energy, **kwargs):
        meters.append(energy)
        return SimpleNamespace(success=True, steps=1, wall_seconds=0.0)

    monkeypatch.setattr(worker, "evaluate_episode", episode)
    for measure in (True, False):
        cfg = EvalConfig(name="energy", controller="null", gpu=2, workers=1, measure_energy=measure)
        job = {
            "config": cfg.to_dict(),
            "sockets": str(tmp_path),
            "machine": asdict(MachineConfig()),
            "run_dir": str(tmp_path),
            "items": [["PutSpoonOnTableClothInScene-v0", 0]],
        }
        assert worker.run_worker_job(json.loads(json.dumps(job))) == [True]
    assert meters == [("meter", 2), None]


def test_config_validation_for_missing_depth_energy_and_mimic_vlm_selector() -> None:
    cfg = EvalConfig(
        name="mimic_vlm_sel",
        controller="selector",
        selector_path="asm.json",
        noise=NoiseConfig(depth="harsh", missing_depth="target"),
        planner=PlannerConfig(task_source="vlm"),
        policy=PolicyConfig(kind="mimic"),
        measure_energy=True,
        workers=1,
    )
    cfg.validate()
    roundtrip = EvalConfig.from_dict(json.loads(json.dumps(cfg.to_dict())))
    assert roundtrip.noise.missing_depth == "target"
    assert roundtrip.measure_energy is True

    with pytest.raises(ValueError, match="workers=1"):
        EvalConfig(name="bad_energy", controller="vla", measure_energy=True, workers=4).validate()

    with pytest.raises(ValueError, match="missing_depth"):
        NoiseConfig(missing_depth="bogus").validate()

    # Task-agnostic ASM (--no-task-columns -> task_columns=[]) scores unseen novel tasks
    look = {"plans": [{"success": True, "ee_path_length": 0.2, "ee_straight_length": 0.2}], "features": {}}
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
        controller={"task_source": "rule", "vlm_plan_feasible": True, "sessions": [look]},
    )
    asm_agnostic = fit_two_model([rec_train, rec_train], np.array([0.0, 1.0]), task_columns=[])
    dec = asm_agnostic.decide(first_look(rec_train.controller), "NovelThreeStep-v0", "")
    assert dec["choice"] == "planner"
    assert dec["p_planner"] > 0.99 and dec["p_vla"] == pytest.approx(0.5)


def test_services_import_without_circular_import() -> None:
    for mod in ("vpvla.services.sam31", "vpvla.services.vlm", "vpvla.services.mimic_video"):
        res = subprocess.run([sys.executable, "-c", f"import {mod}"], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"Importing {mod} failed: {res.stderr}"


def test_simpler_adapter_apply_layout_does_not_drift_across_episodes() -> None:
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
        adapter.apply_layout(layout_seed=16, episode_id=ep)
        exp_xy, exp_quat = draw_bridge_layouts(orig_xy, orig_quat, np.random.default_rng([16, ep]), 1, 1)
        np.testing.assert_allclose(fake_unwrapped._xy_configs[0], exp_xy[0], atol=1e-12)
        np.testing.assert_allclose(fake_unwrapped._quat_configs[0], exp_quat[0], atol=1e-12)

    adapter.apply_layout(layout_seed=None, episode_id=0)
    assert len(fake_unwrapped._xy_configs) == 2
    np.testing.assert_allclose(fake_unwrapped._xy_configs[1], orig_xy[1], atol=1e-12)


def test_fixed_count_partial_depth_and_exempt_static_basket():
    target = np.zeros((30, 40), bool)
    target[8:20, 7:32] = True
    key = "NovelSpongeOnPlate-v0/e27/6"
    dropped = {}
    for mode in ("target_scatter_80", "target_side_80", "target_scatter_50", "target_side_50"):
        pattern, fraction = MissingDepth.PARTIAL[mode]
        fault = MissingDepth(mode, key, None)
        assert fault.missing and not MissingDepth(mode, "NovelCarrotInBasket-v0/e27/6", None).missing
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
    # Deliberately wrong truth verifies that the correction only uses the detected mask and calibration.
    far = {"center": np.array([8.0, 9.0]), "center3": np.array([8.0, 9.0, 10.0])}
    cameras = EpisodeCameras(NoiseConfig(missing_depth="target_side_50"), None, f"{SPOON_TASK}/e27/7")
    look = _first_look(cameras, SimTruth(None, far, lambda carrying: False), depth_completion="target_plane")
    assert cameras.record["first_target_dropout"]["removed"] == 72 and look["initial_place_error_xy"] > 1
    assert look["features"]["place_plane_used"] and look["features"]["place_valid_depth_frac"] == 0.5
    assert look["features"]["place_plane_shift_m"] == pytest.approx(0.02, abs=1e-6)
    assert "grasp_plane_used" not in look["features"]

    frame = make_frame(cameras=cameras, target=TARGET)
    view = CameraView(frame.look())
    assert (view.depth == 0).sum() == 72
    before = view.obstacle_cloud().copy()

    def locate(completion: str) -> Any:
        settings = EvalConfig("x", planner=PlannerConfig(depth_completion=completion))
        localizer = ObjectLocalizer(SAM, None, settings)
        return localizer.locate(frame, view, Ref("towel"), "place", truth=None, features=None, sam_log=[])

    original, corrected = locate("none"), locate("target_plane")
    np.testing.assert_allclose(corrected.center, [0.255, 0.055], atol=1e-6)
    assert abs(original.center[0] - 0.255) == pytest.approx(0.02, abs=1e-6)
    np.testing.assert_array_equal(view.obstacle_cloud(), before)
    np.testing.assert_array_equal(original.points_xy, corrected.points_xy)
    assert original.top == corrected.top and original.bottom == corrected.bottom
    assert CameraView(make_frame().look()).horizontal_center(TARGET, view.object_points(TARGET)) is None
    assert view.horizontal_center(TARGET, np.zeros((4, 3))) is None


def test_oblique_plane_uses_world_height_and_rejects_impossible_depth():
    angle = 0.3
    c, s = np.cos(angle), np.sin(angle)
    v, u = np.mgrid[0:32, 0:32]
    mask = (u >= 6) & (u < 27) & (v >= 6) & (v < 27)
    picture = make_frame().look()
    picture.base_from_cam[:3, :3] = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    picture.base_from_cam[:3, 3] = [0.2, 0, -0.25]
    picture.depth[:] = 0.5 / (c - (u - 16) / 50 * s)
    view = CameraView(picture)
    view.depth[mask & (u < 17)] = 0
    points = view.object_points(mask)
    assert np.ptp(points[:, 2]) < 1e-6
    expected = [0.2 + 0.5 * np.tan(angle), 0]
    np.testing.assert_allclose(view.horizontal_center(mask, points), expected, atol=1e-6)
    assert view.horizontal_center(mask, points - 10) is None


def test_one_extra_view_is_calibrated_and_depth_only():
    transform = np.eye(4)
    transform[:3, :3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    cv, pose = side_pose(transform)
    # Optical forward maps to SAPIEN +x. SAPIEN +y is the opposite of CV right.
    body = pose_to_mat(pose)
    np.testing.assert_allclose(cv[:3, 3], [0, 0.07, 0])
    np.testing.assert_allclose(body[:3, 0], cv[:3, 2], atol=1e-7)
    np.testing.assert_allclose(body[:3, 1], -cv[:3, 0], atol=1e-7)
    first, second = make_frame().look(), make_frame().look()
    first.depth[10:20, :] = 0
    second.base_from_cam[0, 3] += 0.07
    primary = CameraView(first)
    original = primary.obstacle_cloud()
    fused = primary.supplement(CameraView(second))
    np.testing.assert_equal(fused.depth[10:20, :7], 0)
    np.testing.assert_allclose(fused.depth[10:20, 7:], 0.5)
    np.testing.assert_equal(fused.depth[:10, :], 0.5)
    assert primary.obstacle_cloud() is original
    np.testing.assert_equal(primary.depth[10:20, :], 0)
    # Two projected rays land on the same pixel, with a nearer point at half depth.
    second.depth[:] = 0
    second.depth[14, 5] = 0.5
    second.depth[14, 1] = 0.5 * 7 / 11
    fused = primary.supplement(CameraView(second))
    assert fused.depth[14, 12] == pytest.approx(0.5 * 7 / 11, abs=1e-6)
    assert np.count_nonzero(fused.depth[10:20, :]) == 1


@pytest.mark.parametrize("episode_id", [0, 1])
@pytest.mark.parametrize("completion", ["none", "second_view", "second_shared"])
def test_spend_one_observation_only_during_the_first_move(completion, episode_id):
    key, noise = f"{SPOON_TASK}/e27/{episode_id}", NoiseConfig(missing_depth="target_mixed_80")
    cameras, aside = EpisodeCameras(noise, None, key), []
    planner = make_planner(*MOVES, localizer=SAM, noise=noise, depth_completion=completion)
    robot = Robot(0.002, 0.025, cameras=cameras, target=TARGET)  # the first grasp misses and is repeated
    look_aside = cameras.look_aside
    cameras.look_aside = lambda *args, **kw: aside.append(robot.frame) or look_aside(*args, **kw)
    _, record = play(planner, robot, key=key)
    first = record["sessions"][0]
    assert first["grasp_retries"] == 1 and all("side_view" not in later for later in record["sessions"][1:])
    # Every other episode loses one side of the target, and then only a view of its own finds the target.
    assert (cameras.record["first_target_dropout"]["pattern"] == "scatter") == (episode_id == 0)
    assert first["placed"] == (episode_id == 0 or completion == "second_view") == (len(record["sessions"]) == 2)
    if completion == "none":
        assert not aside and "side_view" not in first and "side_view_dropout" not in cameras.record
        return
    (frame,) = aside
    assert frame.holding  # it is taken with the object in the hand
    shared = completion == "second_shared"
    assert ("side_view_dropout" in cameras.record) == shared
    if shared:  # the same pixels are lost from beside
        assert cameras.record["side_view_dropout"] == cameras.record["first_target_dropout"]
    assert first["side_view"]["filled"] == (0 if shared else cameras.record["first_target_dropout"]["removed"])
