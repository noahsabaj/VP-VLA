"""StarVLA training data: files, sampling, prompts and the text and pixels that inference must repeat.

Tests that use the `dataset` fixture read a real parquet and h264 export. They need pandas, pyarrow, pydantic,
numpydantic and PyAV from the `test` extra. Without them they are skipped, or fail in CI.
"""

from __future__ import annotations

import datetime
import hashlib
import importlib
import json
import multiprocessing
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf
from PIL import Image

from starVLA.dataloader import action_indices, build_dataloader
from starVLA.dataloader import visual_prompt_utils as training_prompts
from vpvla.controllers.vpvla_policy import VP_INSTRUCTION_PREFIX, VpvlaPolicyController
from vpvla.services.mimic_video import GRIPPER_CLOSED, scale_gripper_opening
from vpvla.services.visual_prompts import VisualPromptOverlay, apply_visual_prompt_overlay
from vpvla.training.export_mimic import gripper_state_series

EPISODES, STEPS = 3, 40
ENV = "PutCarrotOnPlateInScene-v0"


def _require(*packages: str) -> None:
    for package in packages:
        if os.environ.get("CI"):
            importlib.import_module(package)
        else:
            pytest.importorskip(package)


def _write_video(path: Path, frames: np.ndarray, fps: int = 5) -> None:
    import av

    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=fps)
        codec = stream.codec_context
        codec.height, codec.width, codec.pix_fmt = *frames.shape[1:3], "yuv420p"
        for frame in frames:
            container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        container.mux(stream.encode())


def _record(root: Path, seed: str, episode: int) -> None:
    """Record a demonstration whose gray level and x motion both tell the step."""
    folder = root / ENV / seed / str(episode)
    folder.mkdir(parents=True)
    steps = np.arange(STEPS)
    frames = np.broadcast_to((20 + 5 * steps)[:, None, None, None], (STEPS, 64, 96, 3)).astype(np.uint8)
    _write_video(folder / "frames.mp4", frames)
    actions = np.zeros((STEPS, 7), np.float32)
    actions[:, 0] = 0.001 * (steps + 1)
    actions[:, 6] = (steps < 10) | (steps >= STEPS - 5)
    states = np.random.default_rng(episode).uniform(-1, 1, (STEPS, 8)).astype(np.float32)
    objects = np.zeros((STEPS, 64, 96), np.uint8)
    objects[:, 10:20, 10:20], objects[:, 30:50, 40:80] = 1, 2
    np.savez(
        folder / "episode.npz",
        actions=actions,
        states=states,
        object_map=objects,
        object_xyz=np.zeros((STEPS, 2, 3), np.float32),
    )
    meta = {
        "env_name": ENV,
        "episode_key": f"{ENV}/{seed}/{episode}",
        "success": True,
        "steps": STEPS,
        "first_step": 0,
        "episode_steps": STEPS,
        "height": 64,
        "width": 96,
        "instructions": ["put carrot on plate"] * STEPS,
        "objects": ["bridge_carrot_generated_modified", "bridge_plate_objaverse_larger"],
        "goals": [[0, 1]],
    }
    (folder / "meta.json").write_text(json.dumps(meta))


def _export(root: Path, seed: str = "None", episodes: int = EPISODES) -> None:
    from vpvla.training.export_lerobot import export_lerobot_from_roots

    for episode in range(episodes):
        _record(root / "recorded", seed, episode)
    export_lerobot_from_roots([root / "recorded"], root / "data" / "planner_demos", visual_prompts_dir=root / "prompts")


def _config(root: Path, **data) -> OmegaConf:
    return OmegaConf.create(
        {
            "output_dir": str(root / "out"),
            "framework": {"action_model": {"past_action_window_size": 0, "future_action_window_size": 15}},
            "trainer": {},
            "datasets": {
                "vla_data": {
                    "data_root_dir": str(root / "data"),
                    "visual_prompt_dir": str(root / "prompts"),
                    "data_mix": "vla_p",
                    "per_device_batch_size": 4,
                    "num_workers": 0,
                    "video_backend": "pyav",
                    "feed_both_images": True,
                    **data,
                }
            },
        }
    )


def _build(root: Path, **data):
    return build_dataloader(_config(root, **data)).dataset


def _steps(dataset, count: int = 8) -> list[tuple[int, int]]:
    return [(int(tid), int(step)) for _, tid, step in map(dataset.sample_step, range(count))]


@pytest.fixture
def dataset(tmp_path):
    _require("av", "numpydantic", "pandas", "pyarrow", "pydantic")
    _export(tmp_path)
    return tmp_path


def _prompt_file(root: Path, episode: int) -> Path:
    return root / f"prompts/planner_demos/chunk-000/episode_{episode:06d}.npz"


def _edit_prompts(path: Path, **changes) -> None:
    with np.load(path) as npz:
        np.savez(path, **{**npz, **changes})


def test_prompt_text_and_known_differences_from_inference():
    text = (
        "You are given two images: the first is the original robot observation, and the second has "
        "visual prompts overlaid highlighting the target object and target location. "
    )
    assert VP_INSTRUCTION_PREFIX == text

    image = np.full((48, 64, 3), 100, np.uint8)
    mask = np.zeros((48, 64), np.uint8)
    mask[18:23, 20:25] = 1
    marked = training_prompts.apply_visual_prompts(image, mask, np.array([40, 30, 60, 44], np.float32))
    assert hashlib.sha256(marked.tobytes()).hexdigest() == (
        "21f81c5f33f18f09996dc60592f8268e1f8a45f58c8080e581658a0d8ab1de7f"
    )
    # Inference draws a box without area, and training skips it.
    line = np.array([40, 30, 40, 44], np.float32)
    drawn = apply_visual_prompt_overlay(image, VisualPromptOverlay(mask[None], line[None], mask[None], line[None]))
    skipped = training_prompts.apply_visual_prompts(image, mask, line)
    assert not np.array_equal(drawn, skipped)
    np.testing.assert_array_equal(skipped, training_prompts.apply_visual_prompts(image, mask))
    # Training resizes with PIL's bicubic filter and inference with cv2.INTER_AREA.
    policy = VpvlaPolicyController("unused.pt", policy_rpc=object(), action_norm_stats={})
    large = np.kron(marked, np.ones((8, 8, 1), np.uint8))
    difference = np.abs(np.asarray(Image.fromarray(large).resize((224, 224))).astype(int) - policy._resize(large))
    assert 0 < difference.mean() < 5
    # The mimic-video export clips the finger opening that inference leaves unclipped.
    fingers = {"fingers": np.full((1, 2), GRIPPER_CLOSED / 2)}
    assert scale_gripper_opening(GRIPPER_CLOSED / 2) < 0 == gripper_state_series(fingers)[0][0]


def test_sample_order_is_reproducible_and_follows_the_seed(dataset):
    data = _build(dataset)
    first = [(0, 13), (1, 28), (0, 22), (1, 25), (2, 26), (2, 9), (1, 39), (1, 30)]
    assert _steps(data) == first
    data.set_epoch(1)
    assert _steps(data) == [(2, 19), (2, 17), (2, 17), (1, 6), (1, 11), (1, 28), (2, 7), (2, 39)]
    data.mode = "validation"
    assert _steps(data) == [(1, 21), (2, 10), (0, 13), (0, 21), (2, 25), (0, 2), (1, 22), (2, 2)]

    config = _config(dataset)
    config.seed = 42
    assert _steps(build_dataloader(config).dataset) == first
    config.seed = 1
    other = _steps(build_dataloader(config).dataset)
    config.seed = 2
    assert len({tuple(first), tuple(other), tuple(_steps(build_dataloader(config).dataset))}) == 3


def test_each_epoch_draws_new_samples_in_the_workers(dataset):
    from accelerate.data_loader import prepare_data_loader

    from starVLA.training.action_probe import probe_digest

    def epochs(workers: int) -> list[list[str]]:
        loader = build_dataloader(_config(dataset, num_workers=workers))
        loader = prepare_data_loader(loader, put_on_device=False, num_processes=1, process_index=0)
        return [[probe_digest([example]) for batch in loader for example in batch] for _ in range(3)]

    in_workers = epochs(2)
    assert len({tuple(epoch) for epoch in in_workers}) == 3
    assert in_workers == epochs(0)


def test_frames_actions_and_prompts_describe_the_same_step(dataset):
    data = _build(dataset)
    single = data.datasets[0]
    for tid, step in ((0, 0), (1, 17), (2, STEPS - 1)):
        raw = single.get_step_data(tid, step)
        assert raw["video.image_0"].mean() == pytest.approx(20 + 5 * step, abs=2)
        assert raw["action.x"][0, 0] == pytest.approx(0.001 * (step + 1))
    example = data[0]
    assert example["action"].shape == (16, 7)
    assert np.abs(example["action"]).max() <= 1
    assert (example["action"][:, 6] == 0).all()  # closed, on the scale from 0 to 1 that the policy server expects
    assert example["lang"] == VP_INSTRUCTION_PREFIX + "put carrot on plate"
    assert example["has_vp"]
    marks = json.loads(example["vp_answer"])
    assert marks[0] == {"point_2d": [151, 226], "label": "target_object"}
    assert example["vp_image_overlayed"] is example["image"][1]


def test_pictures_show_the_frame_with_the_marks_of_its_step(dataset, monkeypatch):
    """A frame with one sharp edge tells the resize filter, and whether both pictures show it the same way round."""
    single, tid, step = _build(dataset).sample_step(0)
    with np.load(_prompt_file(dataset, int(tid))) as prompts:
        masks, subtasks = prompts["target_masks"].copy(), json.loads(str(prompts["vlm_results"]))
    masks[step] = 0
    masks[step, 4:14, 70:80] = 1
    [current] = [entry for entry in subtasks if entry["frame"] == 10]  # where the gripper closes
    current["subtask"] = "lower the carrot"
    _edit_prompts(_prompt_file(dataset, int(tid)), target_masks=masks, vlm_results=json.dumps(subtasks))
    frame = np.full((64, 96, 3), 60, np.uint8)
    frame[:, 48:] = 180
    data, read = _build(dataset), type(single).get_step_data
    monkeypatch.setattr(type(single), "get_step_data", lambda *args: {**read(*args), "video.image_0": frame[None]})
    example = data[0]
    original, marked = (np.asarray(picture).astype(int) for picture in example["image"])
    assert original.shape == marked.shape == (224, 224, 3)
    assert (original[:, 60] == 60).all() and (original[:, 160] == 180).all()
    for picture in (original, marked[195:]):  # nothing is drawn in the lowest rows
        # Only a bicubic filter passes the gray levels on both sides of the edge.
        assert picture.min() < 57 and picture.max() > 183

    assert example["vp_instruction"].startswith("Your task is: lower the carrot. ")
    marks = {mark["label"]: mark for mark in json.loads(example["vp_answer"])}
    red, green, _ = np.moveaxis(marked - original > 40, 2, 0)  # the box is red, and the crosshair has a red middle
    rows, columns = np.nonzero(red[60:])
    drawn = [columns.min(), rows.min() + 60, columns.max(), rows.max() + 60]
    lines = 8  # a line is 2 of the 64 rows wide
    assert drawn == pytest.approx(np.array(marks["target_location"]["bbox_2d"]) * 224 / 1000, abs=lines)
    rows, columns = np.nonzero(red[:60])
    x, y = np.array(marks["target_object"]["point_2d"]) * 224 / 1000
    assert (x, y) == pytest.approx((74.5 * 224 / 96, 8.5 * 224 / 64), abs=1)
    assert (columns.mean(), rows.mean()) == pytest.approx((x, y), abs=3) and green.any()


@pytest.mark.parametrize("absolute", [True, False])
def test_padding_past_the_end_follows_the_absolute_flag(dataset, absolute):
    path = dataset / "data/planner_demos/meta/modality.json"
    modality = json.loads(path.read_text())
    for name, field in modality["action"].items():
        field["absolute"] = absolute or name == "gripper"
    path.write_text(json.dumps(modality))
    raw = _build(dataset).datasets[0].get_step_data(0, STEPS - 2)
    assert raw["action.x"][:2, 0] == pytest.approx([0.001 * (STEPS - 1), 0.001 * STEPS])
    assert raw["action.x"][2:, 0] == pytest.approx(0.001 * STEPS if absolute else 0.0)
    assert (raw["action.gripper"] == 1).all()


def test_a_mixture_rejects_different_padding(dataset):
    from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset

    metadata = _build(dataset).datasets[0].metadata
    other = metadata.model_copy(deep=True)
    other.modalities.action["x"].absolute = not other.modalities.action["x"].absolute
    assert LeRobotMixtureDataset.merge_metadata([metadata, metadata], [1.0, 1.0]).modalities == metadata.modalities
    with pytest.raises(ValueError, match="'absolute' flag"):
        LeRobotMixtureDataset.merge_metadata([metadata, other], [1.0, 1.0])


@pytest.mark.parametrize(("past", "future"), [(0, 7), (4, 15)])
def test_action_chunk_follows_the_model_config(dataset, past, future):
    config = _config(dataset)
    config.framework.action_model = {"past_action_window_size": past, "future_action_window_size": future}
    assert list(action_indices(config)) == list(range(-past, future + 1))
    data = build_dataloader(config).dataset
    assert data[0]["action"].shape == (past + 1 + future, 7)
    raw = data.datasets[0].get_step_data(0, 10)["action.x"][:, 0]
    assert raw == pytest.approx(0.001 * (np.arange(10 - past, 11 + future) + 1))


def test_unusable_prompt_files_raise(dataset):
    data = _build(dataset)
    path = _prompt_file(dataset, 1)
    index = next(i for i, (tid, _) in enumerate(_steps(data)) if tid == 1)
    good = path.read_bytes()
    for corrupt in (good[: len(good) // 2], b"garbage"):
        path.write_bytes(corrupt)
        for allow in (False, True):
            with pytest.raises(ValueError, match="Cannot read visual prompts"):
                _build(dataset, allow_missing_visual_prompts=allow)[index]
    path.write_bytes(good)
    _edit_prompts(path, episode_index=np.array(2))
    with pytest.raises(ValueError, match="belong to episode 2, not 1"):
        data[index]


def test_missing_episode_files_raise_before_training(dataset):
    path = _prompt_file(dataset, 1)
    good = path.read_bytes()
    path.unlink()
    with pytest.raises(FileNotFoundError, match=r"1 of 3 visual prompts missing.*episode 1"):
        _build(dataset)
    data = _build(dataset, allow_missing_visual_prompts=True)
    assert [data[i]["has_vp"] for i in range(8)] == [tid != 1 for tid, _ in _steps(data)]
    path.write_bytes(good)

    video = dataset / "data/planner_demos/videos/chunk-000/observation.images.image_0/episode_000000.mp4"
    video.unlink()
    with pytest.raises(FileNotFoundError, match=r"1 of 3 videos missing.*episode_000000\.mp4"):
        _build(dataset, allow_missing_visual_prompts=True)


def test_empty_masks_give_no_prompt_target(dataset):
    for episode in range(EPISODES):
        empty = np.zeros((STEPS, 64, 96), np.uint8)
        _edit_prompts(_prompt_file(dataset, episode), target_masks=empty, location_masks=empty)
    example = _build(dataset)[0]
    assert not example["has_vp"]
    np.testing.assert_array_equal(example["image"][0], example["image"][1])


def test_step_index_survives_an_outage_and_follows_its_metadata(dataset):
    meta = dataset / "data/planner_demos/meta"
    cache = meta / "steps_data_index.pkl"
    episode = dataset / "data/planner_demos/data/chunk-000/episode_000001.parquet"
    hidden = episode.with_suffix(".hidden")
    episode.rename(hidden)
    with pytest.raises(RuntimeError, match=r"Cannot read 1 of 3 episodes.*\[1\]"):
        _build(dataset)
    assert not cache.exists()
    hidden.rename(episode)
    steps = _build(dataset).datasets[0].all_steps
    assert steps == [(tid, step) for tid in range(EPISODES) for step in range(STEPS)]

    written = cache.stat().st_mtime_ns
    _build(dataset)
    assert cache.stat().st_mtime_ns == written
    # Caches written before the digest was added may lack episodes.
    cache.write_bytes(pickle.dumps({"steps": steps[:STEPS], "total_steps": STEPS}))
    assert _build(dataset).datasets[0].all_steps == steps
    rows = [json.loads(line) for line in (meta / "episodes.jsonl").read_text().splitlines()]
    (meta / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows[:2]))
    assert len(_build(dataset)) == 2 * STEPS


def test_only_a_known_bad_episode_may_be_unreadable(dataset, monkeypatch, capsys):
    from starVLA.dataloader.gr00t_lerobot import datasets

    (dataset / "data/planner_demos/data/chunk-000/episode_000001.parquet").unlink()
    monkeypatch.setattr(datasets, "KNOWN_BAD_EPISODES", (1,))
    assert {int(tid) for tid, _ in _build(dataset).datasets[0].all_steps} == {0, 2}
    assert "Skipping known bad episode 1" in capsys.readouterr().out


def _build_as_rank(rank: int, root: Path, results) -> None:
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{root / 'rendezvous'}",
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=15),
    )
    from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset

    index_steps = LeRobotSingleDataset._get_all_steps

    def late(self):
        time.sleep(2 * rank)
        return index_steps(self)

    LeRobotSingleDataset._get_all_steps = late
    try:
        results.put((rank, len(_build(root))))
    except Exception as exc:
        results.put((rank, f"{type(exc).__name__}: {exc}"))
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("readable", [True, False])
def test_ranks_share_the_step_index_and_its_failure(dataset, readable):
    if not readable:
        (dataset / "data/planner_demos/data/chunk-000/episode_000001.parquet").unlink()
    context = multiprocessing.get_context("spawn")
    results = context.Queue()
    ranks = [context.Process(target=_build_as_rank, args=(rank, dataset, results)) for rank in range(2)]
    for process in ranks:
        process.start()
    try:
        built = dict(results.get(timeout=90) for _ in ranks)
    finally:
        for process in ranks:
            process.join(20)
            process.kill()
    if readable:
        assert built == {0: EPISODES * STEPS, 1: EPISODES * STEPS}
    else:
        assert built[0].startswith("RuntimeError: Cannot read 1 of 3 episodes")
        assert built[1].startswith("RuntimeError: Rank 0 failed with RuntimeError: Cannot read 1 of 3")


def test_unknown_and_ineffective_options_are_reported(dataset):
    data = _build(dataset)
    with pytest.raises(TypeError, match="balance_trajectory_weights"):
        type(data)([(data.datasets[0], 1.0)], "train", balance_trajectory_weights=True)
    with pytest.raises(TypeError, match="delete_pause_frame"):
        type(data.datasets[0])(dataset, {}, "oxe_bridge", delete_pause_frame=True)
    with pytest.warns(UserWarning, match="delete_pause_frame has no effect"):
        assert _steps(_build(dataset, delete_pause_frame=True)) == _steps(data)


@pytest.mark.parametrize("backend", ["pyav", "decord"])
def test_video_frames_are_rgb(tmp_path, backend):
    _require("av", *(["decord"] if backend == "decord" else []))
    from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_timestamps

    frames = np.zeros((5, 64, 96, 3), np.uint8)
    frames[:3, ..., 0] = frames[3:, ..., 2] = 255
    _write_video(tmp_path / "video.mp4", frames)
    red, blue = get_frames_by_timestamps(str(tmp_path / "video.mp4"), np.array([0.2, 0.8]), backend)
    assert red[32, 48] == pytest.approx([255, 0, 0], abs=5)
    assert blue[32, 48] == pytest.approx([0, 0, 255], abs=5)


def test_removed_video_backends_are_rejected_before_training(dataset):
    with pytest.raises(ValueError, match=r"Unsupported video backend 'opencv'.*decord.*pyav"):
        _build(dataset, video_backend="opencv")


def test_validation_batch_uses_the_model_horizon_and_training_statistics(dataset, tmp_path_factory):
    from starVLA.training.action_probe import validation_batch

    held_out = tmp_path_factory.mktemp("held_out")
    _export(held_out, seed="17", episodes=1)
    config = _config(dataset)
    config.framework.action_model.future_action_window_size = 7
    config.trainer.validation_root = str(held_out / "data")
    config.trainer.validation_vp_dir = str(held_out / "prompts")
    train = build_dataloader(config).dataset
    batch = validation_batch(config, train)
    assert [example["action"].shape for example in batch] == [(8, 7)] * 4
    _prompt_file(held_out, 0).unlink()
    config.datasets.vla_data.allow_missing_visual_prompts = True
    with pytest.raises(FileNotFoundError, match="1 of 1 visual prompts missing"):
        validation_batch(config, train)
