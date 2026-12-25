"""Tests for vpvla.training (demos, rewordings, LeRobot & mimic exporters, finetune) and vpvla CLI."""

from __future__ import annotations

import copy
import json
import os
import re
import shlex
import socket
import subprocess
import sys
import time
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from accelerate.utils.deepspeed import HfDeepSpeedConfig
from helpers import make_frame, make_spec, make_trial, policy_config, write_checkpoint, write_run
from omegaconf import OmegaConf

from vpvla.__main__ import main as cli_main
from vpvla.codec import SpecError, differences, dump, encode, flat
from vpvla.controllers.base import GRIPPER_CLOSED, GRIPPER_OPEN, Episode, Frame, StepAction
from vpvla.machine import Machine
from vpvla.resolve import read_file
from vpvla.scenes import get_task
from vpvla.schema import load_episodes
from vpvla.services.visual_prompts import split_subtasks
from vpvla.sim.adapter import CAMERA_NAME
from vpvla.sim.evaluator import evaluate_episode
from vpvla.spec import IidLayouts, TrainSpec, Validation
from vpvla.store import REPO_ROOT
from vpvla.training import finetune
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
from vpvla.training.finetune import launch_finetune, training_config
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


@pytest.mark.parametrize(("options", "kept"), [([], 3), (["--per-task-limit", "1"], 1), (["--per-task-limit", "2"], 2)])
def test_a_limit_keeps_the_first_demonstrations_of_each_task(tmp_path, monkeypatch, options, kept) -> None:
    """In the order of the folders given, and with 2 before 10, as in the published training sets."""
    for task in ("Carrot-v0", "Spoon-v0"):
        for number in (10, 1, 2):
            folder = _record_sample_demo(tmp_path / task, f"{task}/e11/{number}")
            meta = json.loads((folder / "meta.json").read_text()) | {"env_name": task}
            (folder / "meta.json").write_text(json.dumps(meta))
    exported = []
    monkeypatch.setattr(
        "vpvla.training.export_lerobot.export_lerobot",
        lambda entries, *_args, **_kw: exported.extend(entry.episode_key for entry in entries) or {},
    )
    roots = [str(tmp_path / task) for task in ("Spoon-v0", "Carrot-v0", "Spoon-v0")]
    cli_main(["demos", "export-lerobot", *roots, "--out", str(tmp_path / "set"), *options])
    assert exported == [f"{task}/e11/{i}" for task in ("Spoon-v0", "Carrot-v0") for i in (1, 2, 10)[:kept]]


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
    spec = make_spec(layouts=IidLayouts(seed=11, episodes=1), save_videos=False, record_demos=True)
    record = evaluate_episode(
        _TabletopAdapter(), Controller(), spec, 0, tmp_path, bank=None, recorder=recorder, energy=None
    )
    assert record.success and [e.episode_key for e in load_episodes(tmp_path)] == [record.episode_key]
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

    def embed(texts: list[str]) -> list[float]:
        encoder = SimpleNamespace(CosmosT5TextEncoder=Encoder, CosmosT5TextEncoderConfig=dict)
        monkeypatch.setitem(sys.modules, "imaginaire.auxiliary.text_encoder", encoder)
        constants = SimpleNamespace(T5_MODEL_DIR=str(models / "t5"))
        monkeypatch.setitem(sys.modules, "imaginaire.constants", constants)
        encoded.clear()
        lookup = t5_embeddings(tmp_path / "store", models)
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
    (models / "t5/model.bin").write_bytes(b"other weights")
    assert embed(["bb"]) == [2] and encoded == ["load on cpu", "bb"]


def _finetune(folder: Path, **settings) -> tuple[TrainSpec, Machine]:
    """A fine-tune whose files exist, with the `accelerate` beside `folder`/python."""
    for path in ("data/planner_demos/meta/info.json", "vp/planner_demos/x", "accelerate"):
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).touch()
    data = {"data_mix": "vla_p", "data_root": folder / "data", "vp_dir": folder / "vp"}
    spec = TrainSpec(**{"name": "ft", "ckpt": write_checkpoint(folder / "parent"), **data, **settings})
    return spec, Machine(starvla_python=folder / "python", runs_dir=folder / "runs", store=folder / "store")


def test_a_fine_tune_uses_files_that_exist() -> None:
    assert (REPO_ROOT / finetune.TRAINER).is_file()
    accelerate = OmegaConf.load(REPO_ROOT / finetune.ACCELERATE_CONFIG)  # it names a file from the repository's root
    deepspeed = HfDeepSpeedConfig(str(REPO_ROOT / accelerate.deepspeed_config.deepspeed_config_file))
    assert deepspeed.is_zero2() and deepspeed.is_true("bf16.enabled")
    assert deepspeed.get_value("gradient_clipping") == 1.0
    assert deepspeed.get_value("gradient_accumulation_steps") == 1


def test_the_trainer_gets_the_config_of_the_checkpoint_with_the_settings_of_the_run_file(tmp_path) -> None:
    spec, machine = _finetune(tmp_path)
    parent = tmp_path / "parent/config.yaml"
    published = policy_config({"framework.qwenvl.base_vlm": str(tmp_path / "parent/Qwen3-VL-base")})
    published |= {"seed": 7, "run_root_dir": "/old/runs", "output_dir": "/old/runs/parent", "run_id": "parent"}
    # PyYAML reads 1e-05 as text, and the optimizer needs the order of the rates.
    rates = "learning_rate: {base: 3e-05, qwen_vl_interface: 1e-05, action_model: 0.0001}, eval_interval: 100"
    trainer = "{save_interval: 10000, validation_root: /old, " + rates + "}"
    parent.write_text(
        "".join(f"{key}: {json.dumps(value)}\n" for key, value in published.items()) + f"trainer: {trainer}"
    )

    def config(**settings) -> dict:
        made = training_config(replace(spec, **settings), tmp_path / "runs/ft", machine)
        return OmegaConf.to_container(OmegaConf.create(OmegaConf.to_yaml(made)))

    usual, model = config(), "qwen_vl_interface.model.model"
    layers = [f"{model}.{part}" for part in ("visual", "language_model.embed_tokens")]
    layers += [f"{model}.language_model.layers.{i}" for i in range(24)]
    expected = copy.deepcopy(published) | {"run_id": "ft", "output_dir": str(tmp_path / "runs/ft")}
    del expected["run_root_dir"]
    expected |= {"use_inline_vp": True, "wandb_entity": None}
    expected["datasets"]["vla_data"] |= {
        "dataset_py": "visual_prompt_datasets_inline_vp",
        "data_root_dir": str(tmp_path / "data"),
        "visual_prompt_dir": str(tmp_path / "vp"),
        "data_mix": "vla_p",
        "per_device_batch_size": 16,
        "num_workers": 4,
        "store": str(tmp_path / "store"),
    }
    expected["trainer"] = {
        "learning_rate": {"base": 3e-05, "qwen_vl_interface": 1e-05, "action_model": 1e-4},
        "eval_interval": 100,
        "pretrained_checkpoint": str(spec.ckpt),
        "freeze_modules": ",".join(layers),
        "max_train_steps": 20000,
        "num_warmup_steps": 1000,
        "save_interval": 20000,
        "validation_root": None,
        "validation_vp_dir": None,
    }
    assert usual == expected and list(usual["trainer"]["learning_rate"]) == list(expected["trainer"]["learning_rate"])

    # Every setting changes what the trainer reads, and nothing else.
    (tmp_path / "other").mkdir()
    changes = {
        "name": ("new", {"run_id": "new"}),
        "data_mix": ("vla_pl", {"datasets.vla_data.data_mix": "vla_pl"}),
        "data_root": (Path("/d"), {"datasets.vla_data.data_root_dir": "/d"}),
        "vp_dir": (Path("/v"), {"datasets.vla_data.visual_prompt_dir": "/v"}),
        "ckpt": (
            parent.parent / "checkpoints/b.pt",
            {"trainer.pretrained_checkpoint": f"{parent.parent}/checkpoints/b.pt"},
        ),
        "base_vlm": (str(tmp_path / "other"), {"framework.qwenvl.base_vlm": str(tmp_path / "other")}),
        "validation": (
            Validation(data_root=Path("/a"), vp_dir=Path("/b")),
            {"trainer.validation_root": "/a", "trainer.validation_vp_dir": "/b"},
        ),
        "max_steps": (400, {"trainer.max_train_steps": 400, "trainer.save_interval": 400}),
        "warmup_steps": (0, {"trainer.num_warmup_steps": 0}),
        "batch_size": (30, {"datasets.vla_data.per_device_batch_size": 30}),
        "frozen_layers": (0, {"trainer.freeze_modules": ",".join(layers[:2])}),
        "loader_workers": (0, {"datasets.vla_data.num_workers": 0}),
    }
    assert changes.keys() == {field.name for field in fields(TrainSpec)}
    (parent.parent / "checkpoints/b.pt").touch()
    for name, (value, changed) in changes.items():
        want, got = flat(expected) | changed, flat(config(**{name: value}))
        assert differences(want, got) == [], name


@pytest.mark.parametrize("name", ["001", "20261223", "1e3", "null", "true", "1_000", "0x10", "~", "[x]", "über", "a/b"])
def test_the_name_of_a_run_reaches_the_trainer_unchanged(name: str, tmp_path) -> None:
    spec, machine = _finetune(tmp_path)
    file = tmp_path / "train.json"
    file.write_text(dump(TrainSpec, spec))
    named = read_file(TrainSpec, file, [f"name={name}"])
    made = OmegaConf.create(OmegaConf.to_yaml(training_config(named, machine.run_dir(name), machine)))
    assert (made.run_id, made.output_dir) == (name, str(tmp_path / "runs" / name))


def test_a_base_model_becomes_a_folder(tmp_path) -> None:
    """A hub id would let the trainer download, and could mean other files on another day."""
    spec, machine = _finetune(tmp_path)
    parent = tmp_path / "parent/config.yaml"
    parent.write_text(json.dumps(policy_config({"framework.qwenvl.base_vlm": "Qwen/Qwen3-VL-4B-Instruct"})))
    machine = replace(machine, hf_home=tmp_path / "hf")
    cached = tmp_path / "hf/hub/models--Qwen--Qwen3-VL-4B-Instruct"
    with pytest.raises(
        SpecError, match=r"base_vlm: .* is not in .*hf/hub\. Fetch it with: hf download Qwen/Qwen3-VL-4B"
    ):
        training_config(spec, tmp_path / "runs/ft", machine)
    (cached / "snapshots/abc").mkdir(parents=True)
    (cached / "refs").mkdir()
    (cached / "refs/main").write_text("abc\n")
    for setting in (None, "Qwen/Qwen3-VL-4B-Instruct"):
        config = training_config(replace(spec, base_vlm=setting), tmp_path / "runs/ft", machine)
        assert config.framework.qwenvl.base_vlm == str(cached / "snapshots/abc")
    # A folder keeps its name, so a relative one stays right in another checkout.
    config = training_config(replace(spec, base_vlm="./vpvla"), tmp_path / "runs/ft", machine)
    assert config.framework.qwenvl.base_vlm == "./vpvla"


def test_paths_of_a_fine_tune_and_a_linked_checkpoint(tmp_path, monkeypatch) -> None:
    """A checkpoint that is linked into another folder uses the config.yaml of that folder, maybe an edited one."""
    spec, machine = _finetune(tmp_path)
    monkeypatch.chdir(tmp_path)
    linked = tmp_path / "edited/checkpoints/a.pt"
    linked.parent.mkdir(parents=True)
    linked.symlink_to(spec.ckpt)
    edited = policy_config({"framework.qwenvl.base_vlm": str(tmp_path / "parent/Qwen3-VL-base"), "seed": 1})
    (tmp_path / "edited/config.yaml").write_text(json.dumps(edited))
    file = tmp_path / "train.json"
    file.write_text(json.dumps({**json.loads(dump(TrainSpec, spec)), "data_root": "data", "vp_dir": "~/vp"}))
    held_out = 'validation={"data_root": "val", "vp_dir": "/val_vp"}'
    read = read_file(TrainSpec, file, ["ckpt=edited/checkpoints/a.pt", held_out])
    here = Path.cwd()
    assert (read.data_root, read.vp_dir) == (REPO_ROOT / "data", Path.home() / "vp")
    assert read.validation == Validation(data_root=here / "val", vp_dir=Path("/val_vp"))
    config = training_config(read, tmp_path / "runs/ft", machine)
    assert (config.seed, config.trainer.pretrained_checkpoint) == (1, str(here / "edited/checkpoints/a.pt"))


def test_a_fine_tune_that_cannot_work_is_refused_before_it_leaves_anything(tmp_path, monkeypatch) -> None:
    spec, machine = _finetune(tmp_path)
    config = (tmp_path / "parent/config.yaml").read_text()

    def refused(message: str, *changes: str, machine: Machine = machine, **options) -> None:
        (tmp_path / "train.json").write_text(dump(TrainSpec, spec))
        with pytest.raises(SpecError, match=message):
            launch_finetune(read_file(TrainSpec, tmp_path / "train.json", changes), machine, **options)
        assert not (tmp_path / "runs").exists()

    for name in ("", ".", "..", "a/../b", "/abs"):
        refused("name must be a folder below the runs folder", f"name={name}")
    refused(r"No setting may have \$\{", "name=${seed}")
    refused(r"No setting may have \$\{", "data_root=/${seed}")
    refused("data_mix has no 'vla'. Known: bridge, vla_p, ", "data_mix=vla")
    refused("max_steps must be positive, got 0", "max_steps=0")
    refused("batch_size must be positive, got 0", "batch_size=0")
    refused("warmup_steps must not be negative, got -1", "warmup_steps=-1")
    refused("loader_workers must not be negative, got -1", "loader_workers=-1")
    refused("frozen_layers must be 0 to 36, got 37", "frozen_layers=37")
    refused("Validation needs validation.vp_dir", 'validation={"data_root": "/a"}')
    refused("GPU 3 is unavailable or off limits", machine=replace(machine, off_limits_gpus=(3,)), gpu=3)
    refused("Choose a run directory below", machine=replace(machine, output_root=tmp_path / "elsewhere"))
    refused(
        rf"VP-VLA needs files that do not exist: {tmp_path}/c/checkpoints/a\.pt, .*config\.yaml",
        f"ckpt={tmp_path}/c/checkpoints/a.pt",
    )
    refused(r"base_vlm: The model folder /nowhere does not exist", "base_vlm=/nowhere")
    for name, value in (
        ("datasets.vla_data.feed_both_images", False),
        ("framework.action_model.past_action_window_size", 4),  # chunks that start in the past
    ):
        (tmp_path / "parent/config.yaml").write_text(json.dumps(policy_config({name: value})))
        refused(rf"parent/config\.yaml: config\.yaml must set {re.escape(name)} to .*, not {value}")
    (tmp_path / "parent/config.yaml").write_text(config)
    for path in ("accelerate", "data/planner_demos/meta/info.json", "vp/planner_demos"):
        (tmp_path / path).rename(tmp_path / "hidden")
        refused(rf"Files or folders that do not exist: {tmp_path / path}$", dry_run=True)
        (tmp_path / "hidden").rename(tmp_path / path)

    asked = []
    monkeypatch.setattr("subprocess.check_output", lambda command, **options: asked.append(command) or "12\n34\n")
    refused(r"GPU 2 is busy \(PIDs: 12, 34\)\. Pass --allow-busy-gpu", gpu=2)
    assert asked[0][:3] == ["nvidia-smi", "-i", "2"]
    (tmp_path / "runs/ft").mkdir(parents=True)
    with pytest.raises(SpecError, match=r"runs/ft already exists\. Choose a new name"):
        launch_finetune(spec, machine, allow_busy_gpu=True)


def test_validation_data_must_have_layouts_and_prompts_of_its_own(tmp_path) -> None:
    spec, machine = _finetune(tmp_path)

    def demonstrations(root: str, key: str, listed: int = 0) -> None:
        meta = tmp_path / root / "planner_demos/meta"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "info.json").touch()
        (meta / "sources.jsonl").write_text(json.dumps({"episode_index": 0, "episode_key": key}) + "\n")
        (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": listed}) + "\n")

    def launch(vp_dir: str = "val_vp") -> Path:
        held_out = Validation(data_root=tmp_path / "val", vp_dir=tmp_path / vp_dir)
        return launch_finetune(replace(spec, validation=held_out), machine, dry_run=True)

    demonstrations("data", "Spoon/e11/4")
    with pytest.raises(SpecError, match=r"do not exist: .*val/planner_demos/meta/info\.json, .*val_vp/planner_demos"):
        launch()
    (tmp_path / "val_vp/planner_demos").mkdir(parents=True)
    demonstrations("val", "Carrot/e11/4")  # another task on the same layout
    with pytest.raises(SpecError, match="share 1 layouts"):
        launch()
    demonstrations("val", "Carrot/e17/4")
    launch()
    with pytest.raises(SpecError, match="must have other visual prompts"):
        launch("vp")
    demonstrations("val", "Carrot/e17/4", listed=1)
    with pytest.raises(SpecError, match=r"val/planner_demos/meta list other episodes"):
        launch()
    demonstrations("val", "Carrot/17")
    with pytest.raises(SpecError, match="Invalid or repeated episode in"):
        launch()


ECHO = """
import json, os, sys
keys = ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "WANDB_MODE", "TOKENIZERS_PARALLELISM")
print(json.dumps([os.getcwd(), *map(os.environ.get, keys), *sys.argv[1:]]))
"""


def test_a_fine_tune_checks_its_contract_and_then_trains(tmp_path, monkeypatch, capsys) -> None:
    spec, machine = _finetune(tmp_path, name="001")
    accelerate = tmp_path / "accelerate"
    accelerate.write_text(f"#!{sys.executable}\n{ECHO}")
    accelerate.chmod(0o755)
    monkeypatch.chdir(tmp_path)  # the folder of the caller does not matter
    run_dir = tmp_path / "runs/001"
    assert launch_finetune(spec, machine, gpu=2, dry_run=True) == run_dir and not (tmp_path / "runs").exists()
    preview = capsys.readouterr().out
    assert launch_finetune(spec, machine, gpu=2, allow_busy_gpu=True) == run_dir
    contract, training = (json.loads((run_dir / log).read_text()) for log in ("contract.log", "train.log"))
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [contract, training]
    assert contract == [*training, "--contract"]
    assert training[:5] == [str(REPO_ROOT), "2", "PCI_BUS_ID", "offline", "false"]
    options = ["--config_file", finetune.ACCELERATE_CONFIG, "--num_processes", "1", "--main_process_port", "29517"]
    # The trainer has one argument, and it is all that the launcher wrote.
    assert training[5:] == ["launch", *options, finetune.TRAINER, f"{run_dir}/config.yaml"]
    made = OmegaConf.load(run_dir / "config.yaml")
    assert made == training_config(spec, run_dir, machine) and made.run_id == "001"
    assert {p.name for p in run_dir.iterdir()} == {"config.yaml", "launch.txt", "contract.log", "train.log"}

    command = f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 {shlex.join([str(accelerate), *training[5:]])}"
    text = (run_dir / "launch.txt").read_text()
    commit, sets, *launched = text.splitlines()
    assert re.fullmatch(r"git [0-9a-f]{40}|git unknown", commit) and sets == "sets: planner_demos"
    assert launched == ["off-limits GPUs: none", f"{command} --contract", command]
    assert preview == f"DRY RUN: 001 -> {run_dir}\n{text}\n{(run_dir / 'config.yaml').read_text()}"


def test_both_stages_of_a_fine_tune_are_guarded(tmp_path, monkeypatch) -> None:
    spec, machine = _finetune(tmp_path)
    accelerate = tmp_path / "accelerate"
    accelerate.write_text('#!/bin/sh\necho "guarded: $GUARDED"\n')
    # Stands in for this interpreter, which starts the guard: python -m vpvla.gpu_guard LIST COMMAND ...
    guard = tmp_path / "guard"
    guard.write_text('#!/bin/sh\n[ "$2" = vpvla.gpu_guard ] || exit 9\nexport GUARDED="$3"\nshift 3\nexec "$@"\n')
    for script in (accelerate, guard):
        script.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(guard))
    run_dir = launch_finetune(spec, replace(machine, off_limits_gpus=(1, 3)), allow_busy_gpu=True)
    assert [(run_dir / log).read_text() for log in ("contract.log", "train.log")] == ["guarded: 1,3\n"] * 2
    assert "off-limits GPUs: 1, 3" in (run_dir / "launch.txt").read_text()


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
from vpvla.codec import decode
from vpvla.machine import Machine
from vpvla.spec import TrainSpec
from vpvla.training import finetune
spec, machine, finetune.PORT = json.loads(sys.argv[1])
finetune.launch_finetune(decode(TrainSpec, spec), decode(Machine, machine), allow_busy_gpu=True)
"""


@pytest.mark.parametrize("phase", ["starting", "training"])
def test_a_killed_launcher_leaves_no_trainer_behind(phase, tmp_path) -> None:
    """The real accelerate, torchrun and trainer. torchrun starts the trainer in a session of its own."""
    spec, machine = _finetune(tmp_path)
    (tmp_path / "accelerate").unlink()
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
        port = free.getsockname()[1]
    reached = tmp_path / "reached"
    env = {**os.environ, "PYTHONPATH": str(packages), "REACHED": str(reached)}
    job = json.dumps([encode(TrainSpec, spec), encode(Machine, machine), port])
    launcher = subprocess.Popen([sys.executable, "-c", LAUNCH, job], cwd=REPO_ROOT, env=env)

    def running() -> list[str]:
        """accelerate and the trainer get the folder of the run as an argument."""
        listed = subprocess.check_output(["ps", "-Awwo", "pid=,stat=,args="], text=True).splitlines()
        marked = [line for line in listed if f"{tmp_path}/runs/ft/config.yaml" in line]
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


def test_the_options_of_a_launch_reach_the_launcher(tmp_path, monkeypatch, capsys) -> None:
    asked: list = []
    monkeypatch.setattr("vpvla.__main__.launch_finetune", lambda *args, **options: asked.append((*args, options)))
    spec, _ = _finetune(tmp_path)
    file, machine_file = tmp_path / "train.json", tmp_path / "machine.json"
    file.write_text(dump(TrainSpec, spec))
    machine_file.write_text('{"runs_dir": "/data/runs"}')
    cli_main(["finetune", str(file)])
    options = ["--gpu", "2", "--allow-busy-gpu", "--dry-run", "--machine-config", str(machine_file)]
    cli_main(["finetune", str(file), *options, "--set", "name=a b", "--set", "max_steps=7"])
    (first, _, usual), (own, machine, given) = asked
    assert first == spec and usual == {"gpu": 0, "allow_busy_gpu": False, "dry_run": False}
    assert own == replace(spec, name="a b", max_steps=7) and machine.runs_dir == Path("/data/runs")
    assert given == {"gpu": 2, "allow_busy_gpu": True, "dry_run": True}
    for change, message in (
        ("lr=1", "There is no lr. Known: name, data_mix, "),
        (
            "validation.data_root=/a",
            "There is no validation.data_root, because validation is not set. "
            'Set the whole object: validation=\'{"data_root": ..., "vp_dir": ...}\'',
        ),
        ("validation.name=a", "There is no validation.name, because validation is not set. Set the whole object: "),
        ("base_vlm.ckpt=a", "There is no base_vlm.ckpt, because base_vlm is not set. It must be text or null"),
        ("batch_size=big", 'batch_size must be a whole number, not "big"'),
    ):
        with pytest.raises(SystemExit) as stopped:
            cli_main(["finetune", str(file), "--set", change])
        assert stopped.value.code.startswith(f"vpvla finetune: {message}") and "Did you mean" not in stopped.value.code
    with pytest.raises(SystemExit):
        cli_main(["finetune", "my_run", "vla_p", "--data-root", "d"])
    assert "unrecognized arguments: vla_p --data-root d" in capsys.readouterr().err


def test_cli_subcommands(tmp_path, capsys, monkeypatch) -> None:
    task = "PutSpoonOnTableClothInScene-v0"
    r1, r2 = (
        write_run(tmp_path / name, None, [make_trial(task, i, 16, success=ok) for i in range(4)])
        for name, ok in (("r1", True), ("r2", False))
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
    cli_main(["demos", "export-mimic", "demos", "--out", "out", "--checkpoints", "released"])
    assert asked == [((["demos"], "out", tmp_path / "store", Path("released")), {})]
