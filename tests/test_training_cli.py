"""Tests for vpvla.training (demos, rewordings, LeRobot & mimic exporters, finetune) and vpvla CLI."""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from accelerate.utils.deepspeed import HfDeepSpeedConfig
from helpers import make_frame, policy_config, write_checkpoint
from omegaconf import OmegaConf

from starVLA.training.trainer_utils.trainer_tools import normalize_dotlist_args
from vpvla.__main__ import main as cli_main
from vpvla.config import EvalConfig, LayoutConfig, MachineConfig
from vpvla.controllers.base import GRIPPER_CLOSED, GRIPPER_OPEN, Episode, Frame, StepAction
from vpvla.scenes import get_task
from vpvla.schema import EpisodeRecord, RunManifest, append_episode, load_episodes, write_manifest
from vpvla.services.visual_prompts import split_subtasks
from vpvla.sim.adapter import CAMERA_NAME
from vpvla.sim.evaluator import evaluate_episode
from vpvla.store import REPO_ROOT
from vpvla.training.demos import DemoRecorder, discover_demos, filter_demos, summarize_demos
from vpvla.training.export_lerobot import CLAUSE_SPLIT, _prompt_masks, episode_visual_prompts, export_lerobot
from vpvla.training.export_mimic import (
    HEIGHT,
    WIDTH,
    episode_tensors,
    export_mimic,
    gripper_state_series,
    t5_embeddings,
)
from vpvla.training.finetune import (
    FinetuneConfig,
    build_finetune_command,
    check_accelerate_config,
    launch_finetune,
)
from vpvla.training.rewordings import FAMILIES, REWORDINGS, TEST_INSTRUCTIONS, exclusions


def _record_sample_demo(
    root: Path, key: str, *, success: bool = True, steps: int = 5, with_fingers: bool = True
) -> Path:
    rec = DemoRecorder(root, write_video=lambda path, frames, fps: Path(path).write_bytes(b"mp4"))
    rec.start(
        key,
        env_name="PutSpoonOnTableClothInScene-v0",
        objects=["bridge_spoon_generated_modified", "table_cloth_generated_shorter"],
        goals=[[0, 1]],
    )
    act = None
    for t in range(steps):
        frame = make_frame(t, last=act, size=16, gray=t * 20, ee_xyz=(0.2, 0.0, 0.1), fingers=0.025)
        grip = GRIPPER_CLOSED if 1 <= t <= 3 else GRIPPER_OPEN
        act = StepAction(world_vector=np.array([0.01, 0.0, 0.0]), rot_axangle=np.zeros(3), gripper=grip)
        omap = np.zeros((16, 16), dtype=np.uint8)
        omap[2:6, 2:6] = 1
        omap[8:12, 8:12] = 2
        oxyz = np.array([[0.2 + 0.01 * t, 0.0, 0.02], [0.2, 0.1, 0.0]], dtype=np.float32)
        rec.add(frame, act, "put the spoon on the towel", object_map=omap, object_xyz=oxyz)
    folder = rec.finish(success)
    if not with_fingers:  # as in recordings from before the fingers were measured
        with np.load(folder / "episode.npz") as recorded:
            arrays = {name: recorded[name] for name in recorded.files if name != "fingers"}
        np.savez_compressed(folder / "episode.npz", **arrays)
    return folder


def test_demo_discovery(tmp_path) -> None:
    _record_sample_demo(tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/0", success=True)
    _record_sample_demo(tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/1", success=False)
    entries = discover_demos([tmp_path / "demos"])
    assert len(entries) == 2
    kept, skipped = filter_demos(entries, whole_only=True)
    assert len(kept) == 1 and skipped == {"not successful": 1}
    assert "PutSpoonOnTableClothInScene-v0" in "\n".join(summarize_demos(entries))


class _TabletopAdapter:
    """Two objects under a camera with segmentation, as SimplerAdapter always records. The hand rises with each step."""

    spec = get_task("PutSpoonOnTableClothInScene-v0")

    def __init__(self) -> None:
        spoon, towel = (
            SimpleNamespace(id=i, name=name, pose=SimpleNamespace(p=np.zeros(3)))
            for i, name in ((5, "bridge_spoon_generated_modified"), (6, "table_cloth_generated_shorter"))
        )
        self.env = SimpleNamespace(
            unwrapped=SimpleNamespace(episode_objs=[spoon, towel], episode_source_obj=spoon, episode_target_obj=towel)
        )

    def _look(self, step: int, last: StepAction | None = None) -> Frame:
        segmentation = np.zeros((32, 32, 4), dtype=np.uint32)
        segmentation[step, :, 1] = 5  # the spoon is in the row of the step
        self.raw_obs = {"image": {CAMERA_NAME: {"Segmentation": segmentation}}}
        self.step_index = step
        return make_frame(step, last=last, ee_xyz=(0.2, 0.0, 0.1 * step), fingers=0.02 + 0.001 * step)

    def reset(self, episode_id: int, key: str, *_args) -> Episode:
        return Episode(key, "put the spoon on the towel", self._look(0))

    def step(self, action: StepAction):
        return self._look(self.step_index + 1, action), action.terminate, False, {}

    def layout_truth(self, episode_id: int) -> None:
        return None


def test_evaluated_episode_is_recorded_as_a_whole_demonstration(tmp_path) -> None:
    class Controller:
        def start(self, episode: Episode):
            return self

        def step(self, frame: Frame) -> StepAction:
            closes = frame.step != 1
            return StepAction(np.zeros(3), np.zeros(3), -1.0 if closes else 1.0, terminate=frame.step == 3)

        def result(self) -> dict:
            return {"driver": "test"}

    filmed: list[int] = []
    recorder = DemoRecorder(tmp_path / "demos", write_video=lambda path, frames, fps: filmed.append(len(frames)))
    spec = EvalConfig("x", layouts=LayoutConfig.parse("iid11"), save_videos=False, record_demos=True)
    record = evaluate_episode(
        _TabletopAdapter(), Controller(), spec, 0, tmp_path / "run", bank=None, recorder=recorder, energy=None
    )
    assert record.success and [e.episode_key for e in load_episodes(tmp_path / "run")] == [record.episode_key]
    (demo,) = discover_demos([tmp_path / "demos"])
    assert filmed == [4] and demo.steps == demo.meta["episode_steps"] == 4 and demo.is_whole
    assert demo.episode_key == record.episode_key == "PutSpoonOnTableClothInScene-v0/e11/0"
    assert (demo.meta["layout_seed"], demo.meta["layout_per_episode"]) == (11, True)
    assert demo.meta["instructions"] == ["put the spoon on the towel"] * 4
    # Each step has the frame before its action, and the gripper state is what was commanded before that frame.
    with np.load(demo.folder / "episode.npz") as saved:
        np.testing.assert_array_equal(saved["actions"][:, 6], [0, 1, 0, 0])
        np.testing.assert_array_equal(saved["states"][:, 7], [1, 0, 1, 0])
        np.testing.assert_allclose(saved["states"][:, 2], [0.0, 0.1, 0.2, 0.3], atol=1e-6)
        np.testing.assert_allclose(saved["fingers"][:, 0], [0.02, 0.021, 0.022, 0.023], atol=1e-6)
        assert [np.flatnonzero(m.any(axis=1)).tolist() for m in saved["object_map"]] == [[0], [1], [2], [3]]
    assert demo.meta["objects"] == ["bridge_spoon_generated_modified", "table_cloth_generated_shorter"]
    assert filter_demos([demo], whole_only=True) == ([demo], {})
    assert filter_demos([demo], min_steps=5) == ([], {"fewer than 5 steps": 1})


def test_rewordings_pass_exclusion_check() -> None:
    for task, by_family in REWORDINGS.items():
        assert set(by_family) == set(FAMILIES)
        for family, phrases in by_family.items():
            assert len(phrases) == 8
            for phrase in phrases:
                assert exclusions(phrase) == [], f"{task}/{family}: {phrase!r} violated exclusions"
    for test_inst in TEST_INSTRUCTIONS:
        assert exclusions(test_inst), f"test instruction {test_inst!r} should be excluded"


def test_export_lerobot_with_visual_prompts_and_rewording(tmp_path) -> None:
    _record_sample_demo(tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/0", success=True)
    entries = discover_demos([tmp_path / "demos"])
    written_pq: list[Path] = []

    def fake_pq(path: Path, states, actions, episode, first_index, task_index) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"parquet")
        written_pq.append(path)

    out_dir = tmp_path / "lerobot_ds"
    vp_dir = tmp_path / "vp_root"
    summary = export_lerobot(
        entries, out_dir, stats="data", visual_prompts_dir=vp_dir, reword=True, parquet_writer=fake_pq
    )
    assert summary["episodes"] == 1 + len(FAMILIES)
    assert len(written_pq) == 1 + len(FAMILIES)
    assert (out_dir / "meta" / "info.json").is_file()
    assert (out_dir / "meta" / "stats_gr00t.json").is_file()
    assert (vp_dir / "lerobot_ds" / "chunk-000" / "episode_000000.npz").is_file()


def _prompt_parts(env_name: str, instruction: str, goals: list[list[int]]) -> list[str]:
    """Visual-prompt subtasks of a two-transfer episode, one row for each part."""
    actions = np.zeros((40, 7), dtype=np.float32)
    actions[:, 6] = [0.0 if t % 20 in range(5, 15) else 1.0 for t in range(40)]
    xyz = np.zeros((40, 4, 3), dtype=np.float32)
    for transfer, (moved, _) in enumerate(goals):
        xyz[: 15 + 20 * transfer, moved] = 1.0
    meta = {"objects": ["a", "b", "c", "d"], "goals": goals}
    prompts = episode_visual_prompts(
        Path(env_name), meta, actions, np.zeros((40, 2, 2), dtype=np.uint8), xyz, instruction, 0
    )
    return list(dict.fromkeys(e["subtask"] for e in json.loads(str(prompts["vlm_results"]))))


def test_rewordings_split_only_between_clauses() -> None:
    kept_whole = set()
    for env_name, by_family in REWORDINGS.items():
        two_goals = env_name.startswith("TwoStep")
        for phrase in (p for phrases in by_family.values() for p in phrases):
            parts = _prompt_parts(env_name, phrase, [[0, 1], [2, 3]] if two_goals else [[0, 1]])
            if two_goals:
                assert len(parts) == 2, phrase
            elif len(split_subtasks(phrase.lower())) > 1 and parts == [phrase.lower()]:
                kept_whole.add(phrase)
            else:
                assert re.split(CLAUSE_SPLIT, phrase.lower()) == split_subtasks(phrase.lower()), phrase
    assert kept_whole == {
        "put what is sliced and fried for parmigiana into the yellow basket",
        "put what ratatouille and moussaka have in common into the yellow basket",
        "put what is layered with cheese and tomato in parmigiana into the yellow basket",
        "put the one a cook would peel and dice for a stir-fry on the plate",
        "stack the block whose color comes from mixing blue and yellow on the yellow block",
    }


def test_prompt_masks_match_the_per_pixel_definition() -> None:
    rng = np.random.default_rng(0)
    for case in range(60):
        steps = int(rng.integers(1, 12))
        numbers = [0, 1, 2, 3, 255] if case % 2 else [0, 1, 2, 300]
        object_map = rng.choice(numbers, size=(steps, 5, 6)).astype(np.uint8 if case % 2 else np.int32)
        goals = [[int(n) - 1 for n in rng.choice(numbers[1:], 2)] for _ in range(2)]
        starts = [0, *sorted(rng.choice(np.arange(1, steps), min(steps - 1, 2), replace=False).tolist())]
        entries = [
            {
                "frame": t,
                "subtask_idx": int(rng.integers(2)),
                "target_object": "a" if rng.random() < 0.7 else None,
                "target_location": "b" if rng.random() < 0.7 else None,
            }
            for t in starts
        ]
        got = _prompt_masks(object_map, entries, goals)
        for slot, (prefix, key) in enumerate((("target", "target_object"), ("location", "target_location"))):
            masks, boxes = np.zeros((steps, 5, 6), dtype=np.uint8), np.zeros((steps, 4), dtype=np.float32)
            for t in range(steps):
                entry = [e for e in entries if e["frame"] <= t][-1]
                if entry[key] is not None:
                    masks[t] = object_map[t] == goals[entry["subtask_idx"]][slot] + 1
                if masks[t].any():
                    y, x = np.nonzero(masks[t])
                    boxes[t] = [x.min(), y.min(), x.max() + 1, y.max() + 1]
            scores = masks.any((1, 2)).astype(np.float32)
            for name, expected in (("masks", masks), ("boxes", boxes), ("scores", scores)):
                np.testing.assert_array_equal(got[f"{prefix}_{name}"], expected)
                assert got[f"{prefix}_{name}"].dtype == expected.dtype


def _write_fake_parquet(path: Path, states, actions, episode, first_index, task_index) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([episode, first_index, task_index]))


def test_lerobot_export_does_not_depend_on_the_number_of_threads(tmp_path, monkeypatch) -> None:
    for i in range(3):
        _record_sample_demo(tmp_path / "demos", f"PutSpoonOnTableClothInScene-v0/e11/{i}", steps=5 + i)
    entries = discover_demos([tmp_path / "demos"])

    def export(root: Path, workers: int) -> dict:
        return export_lerobot(
            entries,
            root / "set",
            visual_prompts_dir=root / "vp",
            reword=True,
            parquet_writer=_write_fake_parquet,
            workers=workers,
        )

    def contents(root: Path) -> dict[str, bytes]:
        return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    assert export(tmp_path / "one", 1) == export(tmp_path / "four", 4)
    assert contents(tmp_path / "one") == contents(tmp_path / "four")
    assert len(list((tmp_path / "one" / "vp").rglob("*.npz"))) == 3 * (1 + len(FAMILIES))

    def full_disk(path: Path, **arrays) -> None:
        if path.name == "episode_000014.npz":
            raise OSError("No space left on device")

    monkeypatch.setattr(np, "savez_compressed", full_disk)
    with pytest.raises(OSError, match="No space"):
        export(tmp_path / "failed", 4)
    assert contents(tmp_path / "failed") == {} and not (tmp_path / "failed/set").exists()


def test_a_dataset_appears_only_after_its_visual_prompts(tmp_path, monkeypatch) -> None:
    _record_sample_demo(tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/0")
    named, rename = [], os.rename
    monkeypatch.setattr("vpvla.store.os.rename", lambda src, dst: (named.append(dst), rename(src, dst)))
    entries = discover_demos([tmp_path / "demos"])
    export_lerobot(entries, tmp_path / "set", visual_prompts_dir=tmp_path / "vp", parquet_writer=_write_fake_parquet)
    assert named == [tmp_path / "vp/set", tmp_path / "set"]


def test_export_mimic_refuses_used_folders_and_repeated_episodes(tmp_path) -> None:
    key = "PutSpoonOnTableClothInScene-v0/e11/0"
    for root in ("a", "b"):
        _record_sample_demo(tmp_path / root, key)
    out = tmp_path / "out"

    def export(roots: list[str]) -> None:
        export_mimic(
            discover_demos([tmp_path / r for r in roots]),
            out,
            lambda text: pytest.fail("Encoded a prompt of a refused export"),
            saver=lambda data, path: pytest.fail("Wrote an episode of a refused export"),
        )

    with pytest.raises(ValueError, match="share an episode_key: PutSpoonOnTableClothInScene-v0__e11__0"):
        export(["a", "b"])
    out.mkdir(exist_ok=True)
    (out / "old.safetensors").write_bytes(b"")
    with pytest.raises(FileExistsError, match="not empty"):
        export(["a"])


def test_export_mimic_measured_fingers_and_interrupted_export(tmp_path) -> None:
    _record_sample_demo(
        tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/0", success=True, steps=4, with_fingers=True
    )
    _record_sample_demo(
        tmp_path / "demos", "PutSpoonOnTableClothInScene-v0/e11/1", success=True, steps=4, with_fingers=False
    )
    entries = discover_demos([tmp_path / "demos"])

    with np.load(entries[0].folder / "episode.npz") as f:
        arr0 = {k: f[k] for k in f.files}
    opening, source = gripper_state_series(arr0)
    assert source == "measured" and np.all((opening >= 0.0) & (opening <= 1.0))

    frames = np.zeros((4, HEIGHT, WIDTH, 3), dtype=np.uint8)
    emb = np.ones((1, 512, 1024), dtype=np.float32)
    tensors, _ = episode_tensors(frames, arr0, "put the spoon on the towel", emb)
    assert tensors["eef_pose_lowdim"].shape == (4, 4, 4)
    assert tensors["language_embedding"].shape == (1, 512, 1024)

    saved: list[str] = []
    report = export_mimic(
        entries,
        tmp_path / "mimic_out",
        lambda text: np.zeros((1, 512, 1024), dtype=np.float32),
        frames_reader=lambda _: frames,
        saver=lambda data, path: saved.append(Path(path).name),
    )
    assert report["written"] == 2 and saved == report["files"]
    assert report["gripper_state"] == {"measured": 1, "command": 1}

    def full_disk(data: dict, path: str) -> None:
        Path(path).touch()
        raise OSError("No space left on device")

    # Training reads every file of the folder, so a part of an export must not look like a whole one.
    with pytest.raises(OSError, match="No space"):
        export_mimic(entries, tmp_path / "failed", lambda text: emb, frames_reader=lambda _: frames, saver=full_disk)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["demos", "mimic_out"]


def test_prompts_are_encoded_once_for_each_encoder(tmp_path, monkeypatch) -> None:
    """The stand-in for the vendor's package finds T5 below the folder that COSMOS_PREDICT2_ARGS names, as it does."""
    encoded: list[str] = []

    class Encoder:
        def __init__(self, config, device: str) -> None:
            encoded.append(f"load on {device}")

        def encode_prompts(self, text: str, max_length: int, return_mask: bool) -> torch.Tensor:
            encoded.append(text)
            return torch.full((1, max_length, 1024), len(text), dtype=torch.float64)

    monkeypatch.setenv("COSMOS_PREDICT2_ARGS", "--checkpoints /elsewhere")
    models = tmp_path / "released models"

    def embed(texts: list[str], device: str = "cpu") -> list[float]:
        encoder = SimpleNamespace(CosmosT5TextEncoder=Encoder, CosmosT5TextEncoderConfig=dict)
        monkeypatch.setitem(sys.modules, "imaginaire.auxiliary.text_encoder", encoder)
        constants = SimpleNamespace(T5_MODEL_DIR=str(models / "t5"))
        monkeypatch.setitem(sys.modules, "imaginaire.constants", constants)
        encoded.clear()
        lookup = t5_embeddings(tmp_path / "store", models, device)
        assert shlex.split(os.environ["COSMOS_PREDICT2_ARGS"]) == ["--checkpoints", str(models)]
        found = [lookup(text) for text in texts]
        assert all(e.shape == (1, 512, 1024) and e.dtype == np.float32 for e in found)
        return [float(e.max()) for e in found]

    with pytest.raises(FileNotFoundError, match="No T5 encoder in"):
        embed(["a"])
    (models / "t5").mkdir(parents=True)
    (models / "t5/model.bin").write_bytes(b"1")
    assert embed(["a", "bb", "a"]) == [1, 2, 1] and encoded == ["load on cpu", "a", "bb"]
    assert embed(["bb", "ccc"]) == [2, 3] and encoded == ["load on cpu", "ccc"]
    assert embed(["bb"]) == [2] and encoded == []
    assert embed(["bb"], "cuda") == [2] and encoded == ["load on cuda", "bb"]
    (models / "t5/model.bin").write_bytes(b"other weights")
    assert embed(["bb"]) == [2] and encoded == ["load on cpu", "bb"]


def _argument(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


def test_finetune_command_names_files_that_exist(tmp_path, monkeypatch) -> None:
    machine = MachineConfig(starvla_python=str(tmp_path / "python"))
    cfg = FinetuneConfig("run", "vla_p", "data", "vp", run_root=str(tmp_path / "runs"))
    cmd, run_dir, _ = build_finetune_command(cfg, machine)
    assert (REPO_ROOT / "starVLA/training/train_starvla_visual_prompt.py").is_file()
    assert "starVLA/training/train_starvla_visual_prompt.py" in cmd
    accelerate_config = REPO_ROOT / _argument(cmd, "--config_file")
    check_accelerate_config(accelerate_config)
    referenced = yaml.safe_load(accelerate_config.read_text())["deepspeed_config"]["deepspeed_config_file"]
    deepspeed = HfDeepSpeedConfig(str(REPO_ROOT / referenced))
    assert deepspeed.is_zero2() and deepspeed.is_true("bf16.enabled")
    assert deepspeed.get_value("gradient_clipping") == 1.0
    assert deepspeed.get_value("gradient_accumulation_steps") == 1

    # A missing file is reported before the run folder is made, so the same run_id can be used again.
    broken = tmp_path / "broken.yaml"
    broken.write_text("deepspeed_config: {deepspeed_config_file: missing.json}")
    (tmp_path / "accelerate").touch()
    monkeypatch.setattr("vpvla.training.finetune.ACCELERATE_CONFIG", str(broken))
    with pytest.raises(FileNotFoundError, match=r"DeepSpeed config not found: .*missing\.json"):
        launch_finetune(cfg, machine)
    assert not run_dir.exists()


def test_finetune_paths_are_relative_to_the_caller(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "blobs").mkdir()
    (tmp_path / "blobs" / "abc").touch()
    (tmp_path / "run" / "checkpoints").mkdir(parents=True)
    (tmp_path / "run" / "checkpoints" / "a.pt").symlink_to(tmp_path / "blobs" / "abc")
    cfg = FinetuneConfig(
        "ft",
        "vla_p",
        "data",
        "vp",
        ckpt="run/checkpoints/a.pt",
        run_root="out",
        base_vlm="Qwen/Qwen3-VL-4B-Instruct",
        validation_root="val",
        validation_vp_dir="val_vp",
    )
    cmd, run_dir, _ = build_finetune_command(cfg, MachineConfig(store="derived"))
    assert _argument(cmd, "--datasets.vla_data.store") == str(REPO_ROOT / "derived")  # a path of the machine
    here = Path.cwd()
    assert run_dir == here / "out" / "ft"
    for name, expected in {
        "--trainer.pretrained_checkpoint": "run/checkpoints/a.pt",
        "--config_yaml": "run/config.yaml",
        "--run_root_dir": "out",
        "--datasets.vla_data.data_root_dir": "data",
        "--datasets.vla_data.visual_prompt_dir": "vp",
        "--trainer.validation_root": "val",
        "--trainer.validation_vp_dir": "val_vp",
    }.items():
        assert _argument(cmd, name) == str(here / expected)
    assert _argument(cmd, "--framework.qwenvl.base_vlm") == cfg.base_vlm

    cfg.max_steps, cfg.warmup_steps, cfg.save_interval, cfg.eval_interval = 400, 30, 200, 50
    cfg.batch_size, cfg.workers, cfg.frozen_layers, cfg.lr_action, cfg.lr_vlm = 3, 5, 2, 2e-5, 3e-6
    cmd, _, _ = build_finetune_command(cfg, MachineConfig())
    model = "qwen_vl_interface.model.model"
    frozen = ["visual", "language_model.embed_tokens", "language_model.layers.0", "language_model.layers.1"]
    for name, expected in {
        "--trainer.max_train_steps": "400",
        "--trainer.num_warmup_steps": "30",
        "--trainer.save_interval": "200",
        "--trainer.eval_interval": "50",
        "--datasets.vla_data.per_device_batch_size": "3",
        "--datasets.vla_data.num_workers": "5",
        "--trainer.freeze_modules": ",".join(f"{model}.{part}" for part in frozen),
        "--trainer.reload_modules": "qwen_vl_interface,action_model",
        "--trainer.learning_rate.action_model": "2e-05",
        "--trainer.learning_rate.qwen_vl_interface": "3e-06",
    }.items():
        assert _argument(cmd, name) == expected

    # The machine's own checkpoint starts at the repository, as in an evaluation.
    cfg.ckpt = ""
    cmd, _, _ = build_finetune_command(cfg, MachineConfig(default_ckpt="weights/run/checkpoints/a.pt"))
    assert _argument(cmd, "--trainer.pretrained_checkpoint") == str(REPO_ROOT / "weights/run/checkpoints/a.pt")
    assert _argument(cmd, "--config_yaml") == str(REPO_ROOT / "weights/run/config.yaml")


def test_finetune_launches_from_any_folder(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    accelerate = tmp_path / "accelerate"
    accelerate.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        "keys = ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'WANDB_MODE')\n"
        "print(json.dumps([os.getcwd(), *map(os.environ.get, keys), *sys.argv[1:]]))\n"
    )
    accelerate.chmod(0o755)
    ckpt = write_checkpoint(Path("run"))
    info = tmp_path / "data/planner_demos/meta/info.json"
    info.parent.mkdir(parents=True)
    info.touch()
    machine = MachineConfig(starvla_python=str(tmp_path / "python"))
    cfg = FinetuneConfig("001", "vla_p", "data", "vp", ckpt=str(ckpt), run_root="out", gpu=2)
    cfg.allow_busy_gpu = True
    settings = Path("run/config.yaml")
    agreed = settings.read_text()
    for name, value in (
        ("datasets.vla_data.feed_both_images", False),
        ("framework.action_model.past_action_window_size", 4),  # chunks that start in the past
    ):
        settings.write_text(json.dumps(policy_config({name: value})))
        with pytest.raises(ValueError, match=rf"{re.escape(name)} to .*, not {value}"):
            launch_finetune(cfg, machine)
        assert not Path("out").exists()
    settings.write_text(agreed)
    with pytest.raises(FileNotFoundError, match="Missing visual prompts dir"):
        launch_finetune(cfg, machine)
    (tmp_path / "vp" / "planner_demos").mkdir(parents=True)
    run_dir = launch_finetune(cfg, machine)
    assert run_dir == Path.cwd() / "out" / "001"
    contract, training = (json.loads((run_dir / log).read_text()) for log in ("contract.log", "train.log"))
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [contract, training]
    assert contract == [*training, "--contract"]
    cwd, gpu, order, wandb, *args = training
    assert (Path(cwd), gpu, order, wandb) == (REPO_ROOT, "2", "PCI_BUS_ID", "offline")
    command = f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 {shlex.join([str(accelerate), *args])}"
    launched = ["off-limits GPUs: none", f"{command} --contract", command]
    assert (run_dir / "launch.txt").read_text().splitlines()[2:] == launched
    with pytest.raises(FileExistsError, match="choose a new run_id"):
        launch_finetune(cfg, machine)


def test_both_stages_of_a_fine_tune_are_guarded(tmp_path, monkeypatch) -> None:
    accelerate = tmp_path / "accelerate"
    accelerate.write_text('#!/bin/sh\necho "guarded: $GUARDED"\n')
    # Stands in for this interpreter, which starts the guard: python -m vpvla.gpu_guard LIST COMMAND ...
    guard = tmp_path / "guard"
    guard.write_text('#!/bin/sh\n[ "$2" = vpvla.gpu_guard ] || exit 9\nexport GUARDED="$3"\nshift 3\nexec "$@"\n')
    for script in (accelerate, guard):
        script.chmod(0o755)
    cfg, machine = _finetune(tmp_path)
    machine.off_limits_gpus = [1, 3]
    monkeypatch.setattr(sys, "executable", str(guard))
    run_dir = launch_finetune(cfg, machine)
    assert [(run_dir / log).read_text() for log in ("contract.log", "train.log")] == ["guarded: 1,3\n"] * 2
    assert "off-limits GPUs: 1, 3" in (run_dir / "launch.txt").read_text()

    cfg.run_id, cfg.gpu = "forbidden", 3
    with pytest.raises(ValueError, match="GPU 3 is invalid or off limits"):
        launch_finetune(cfg, machine)


def _finetune(folder: Path) -> tuple[FinetuneConfig, MachineConfig]:
    """A fine-tune whose files exist, with the `accelerate` beside `folder`/python."""
    for path in ("data/planner_demos/meta/info.json", "vp/planner_demos/x"):
        (folder / path).parent.mkdir(parents=True)
        (folder / path).touch()
    ckpt = str(write_checkpoint(folder / "run"))
    cfg = FinetuneConfig("ft", "vla_p", str(folder / "data"), str(folder / "vp"), ckpt, run_root=str(folder / "runs"))
    cfg.allow_busy_gpu = True
    return cfg, MachineConfig(starvla_python=str(folder / "python"))


# The trainer waits here for the other ranks, with a loader worker beside it.
WAITING_DEEPSPEED = """
import os, time
from pathlib import Path
def is_initialized():
    return False
def init_distributed(dist_backend, auto_mpi_discovery):
    if os.fork():
        Path(os.environ["REACHED"]).write_text(f"{os.getsid(0) == os.getpid()}")
    time.sleep(60)
"""
LAUNCH = """
import json, sys
from vpvla.config import MachineConfig
from vpvla.training.finetune import FinetuneConfig, launch_finetune
cfg, machine = json.loads(sys.argv[1])
launch_finetune(FinetuneConfig(**cfg), MachineConfig(**machine))
"""


@pytest.mark.parametrize("phase", ["starting", "training"])
def test_a_killed_launcher_leaves_no_trainer_behind(phase, tmp_path) -> None:
    """The real accelerate, torchrun and trainer. torchrun starts the trainer in a session of its own."""
    cfg, machine = _finetune(tmp_path)
    (tmp_path / "accelerate").symlink_to(Path(sys.executable).parent / "accelerate")
    packages = tmp_path / "packages"
    for name, text in {
        "deepspeed/__init__.py": "",
        "deepspeed/comm.py": WAITING_DEEPSPEED,
        "deepspeed/launcher/runner.py": "DEEPSPEED_ENVIRONMENT_NAME = '.deepspeed_env'\n",
        "deepspeed-0.16.9.dist-info/METADATA": "Metadata-Version: 2.1\nName: deepspeed\nVersion: 0.16.9\n",
    }.items():
        (packages / name).parent.mkdir(parents=True, exist_ok=True)
        (packages / name).write_text(text)
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        cfg.port = free.getsockname()[1]
    reached = tmp_path / "reached"
    env = {**os.environ, "PYTHONPATH": str(packages), "REACHED": str(reached)}
    job = json.dumps([vars(cfg), vars(machine)])
    launcher = subprocess.Popen([sys.executable, "-c", LAUNCH, job], cwd=REPO_ROOT, env=env)

    def running() -> list[str]:
        """accelerate and the trainer get the folder of the run as an argument."""
        listed = subprocess.check_output(["ps", "-Awwo", "pid=,stat=,args="], text=True).splitlines()
        marked = [line for line in listed if f"--run_root_dir {tmp_path}/runs" in line]
        return [line for line in marked if "Z" not in line.split()[1]]

    def wait_until(condition) -> None:
        deadline = time.monotonic() + 120
        while not condition():
            log = tmp_path / "runs/ft/contract.log"
            assert time.monotonic() < deadline, log.read_text() if log.exists() else "not started"
            time.sleep(0.05)

    try:
        wait_until(lambda: (running() if phase == "starting" else reached.exists()) or launcher.poll() is not None)
        assert launcher.poll() is None, (tmp_path / "runs/ft/contract.log").read_text()
        assert phase == "starting" or reached.read_text() == "True"
    finally:
        launcher.kill()
        launcher.wait()
    wait_until(lambda: not running())


@pytest.mark.parametrize("run_id", ["001", "20261223", "1e3", "null", "true", "1_000", "0x10", "~", "[x]", "über"])
def test_finetune_run_id_reaches_the_trainer_unchanged(run_id: str, tmp_path) -> None:
    cfg = FinetuneConfig(run_id, "vla_p", "data", "vp", run_root=str(tmp_path))
    cmd, run_dir, _ = build_finetune_command(cfg, MachineConfig())
    trainer_args = cmd[cmd.index("--config_yaml") :]
    assert OmegaConf.from_dotlist(normalize_dotlist_args(trainer_args)).run_id == run_id == run_dir.name


@pytest.mark.parametrize("run_id", ["", ".", "..", "a/b", "/abs", "${seed}"])
def test_finetune_rejects_a_run_id_that_is_not_a_folder_name(run_id: str, tmp_path) -> None:
    with pytest.raises(ValueError, match="plain folder name"):
        build_finetune_command(FinetuneConfig(run_id, "vla_p", "d", "v", run_root=str(tmp_path)), MachineConfig())


def test_finetune_command_and_cli_subcommands(tmp_path, capsys, monkeypatch) -> None:
    machine = MachineConfig(starvla_python="/envs/starVLA/bin/python", runs_dir=str(tmp_path))
    ft_cfg = FinetuneConfig(
        run_id="ft_test",
        data_mix="vla_p",
        data_root=str(tmp_path / "data"),
        vp_dir=str(tmp_path / "vp"),
        ckpt=str(tmp_path / "run" / "checkpoints" / "step.pt"),
        run_root=str(tmp_path / "out_runs"),
    )
    cmd, run_dir, datasets = build_finetune_command(ft_cfg, machine)
    assert datasets == ["planner_demos"]
    assert _argument(cmd, "--datasets.vla_data.data_mix") == "vla_p"
    defaults = ("trainer.max_train_steps", "trainer.num_warmup_steps", "datasets.vla_data.per_device_batch_size")
    assert [_argument(cmd, f"--{name}") for name in defaults] == ["20000", "1000", "16"]
    assert _argument(cmd, "--trainer.freeze_modules").endswith("language_model.layers.23")
    assert launch_finetune(ft_cfg, machine, dry_run=True) == run_dir

    with pytest.raises(ValueError, match="multiple of save_interval"):
        build_finetune_command(FinetuneConfig("x", "vla_p", "/d", "/v", max_steps=100, save_interval=30), machine)

    # CLI smoke tests: eval --dry-run, summarize, compare
    cli_main(
        ["eval", "--name", "smoke", "--controller", "planner", "--layouts", "iid16", "--episodes", "2", "--dry-run"]
    )
    assert "DRY RUN: smoke" in capsys.readouterr().out

    r1, r2 = tmp_path / "r1", tmp_path / "r2"
    for rdir, ok in ((r1, True), (r2, False)):
        write_manifest(rdir, RunManifest(run_name=rdir.name, config={"controller": "planner"}))
        for i in range(4):
            append_episode(
                rdir,
                EpisodeRecord(
                    episode_key=f"PutSpoonOnTableClothInScene-v0/e16/{i}",
                    task="PutSpoonOnTableClothInScene-v0",
                    episode_id=i,
                    layout_seed=16,
                    layout_per_episode=True,
                    instruction="put spoon on towel",
                    success=ok,
                    steps=10,
                    wall_seconds=1.0,
                ),
            )
    cli_main(["summarize", str(r1)])
    assert "4/4 (100.0%)" in capsys.readouterr().out
    cli_main(["compare", str(r1), str(r2), "--exploratory"])
    assert "+100.0 pp" in capsys.readouterr().out

    _record_sample_demo(tmp_path / "cli_demos", "PutSpoonOnTableClothInScene-v0/e11/0", success=True)
    cli_main(["demos", "inspect", str(tmp_path / "cli_demos")])
    assert "1 recorded demonstrations" in capsys.readouterr().out

    asked = []
    monkeypatch.setattr("vpvla.__main__.export_mimic_from_roots", lambda *args, **kw: asked.append((args, kw)) or {})
    monkeypatch.setenv("VPVLA_STORE", str(tmp_path / "store"))
    cli_main(["demos", "export-mimic", "demos", "--out", "out", "--checkpoints", "released", "--t5-device", "cuda"])
    assert asked == [((["demos"], "out", tmp_path / "store", Path("released")), {"t5_device": "cuda"})]
