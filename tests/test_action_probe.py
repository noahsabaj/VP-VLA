"""Regression tests for fine-tuning diagnostics, independent of the actual VLA weights."""

import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from starVLA.training.action_probe import action_errors, probe_digest, validate_split, validation_batch
from starVLA.training.train_starvla_visual_prompt import VisualPromptTrainer
from vpvla.config import MachineConfig
from vpvla.training.finetune import FinetuneConfig, build_finetune_command


def test_metrics_use_whole_chunks_and_elementwise_mse():
    pred = np.zeros((1, 2, 2))
    ex = [{"action": [[0, 3], [-4, 0]]}]
    assert action_errors(pred, ex, 2) == {"action_mse": 6.25, "action_mae": 1.75, "examples": 1}
    for bad in (pred[:, :1], pred * np.nan, np.zeros((2, 2))):
        with pytest.raises(ValueError, match="Invalid action predictions"):
            action_errors(bad, ex, 2)
    for rows in (1, 3):
        with pytest.raises(ValueError, match="Invalid action targets"):
            action_errors(pred, [{"action": np.zeros((rows, 2))}], 2)


def test_source_manifests_group_related_tasks_and_rewordings(tmp_path):
    def manifest(root, key):
        meta = root / "planner_demos" / "meta"
        meta.mkdir(parents=True, exist_ok=True)
        (meta / "sources.jsonl").write_text(json.dumps({"episode_index": 0, "episode_key": key}))
        (meta / "episodes.jsonl").write_text(json.dumps({"episode_index": 0}))

    train, val = tmp_path / "train", tmp_path / "val"
    manifest(train, "Spoon/e11/4")
    manifest(val, "Carrot/e11/4")
    with pytest.raises(ValueError, match="share 1"):
        validate_split(train, val, ["planner_demos"])
    manifest(val, "Carrot/e17/4")
    validate_split(train, val, ["planner_demos"])
    with pytest.raises(FileNotFoundError, match="Missing validation prompts dir"):
        validate_split(train, val, ["planner_demos"], tmp_path / "vp", tmp_path / "val_vp")
    (tmp_path / "vp" / "planner_demos").mkdir(parents=True)
    with pytest.raises(ValueError, match="separate visual prompts"):
        validate_split(train, val, ["planner_demos"], tmp_path / "vp", tmp_path / "vp")
    (val / "planner_demos/meta/episodes.jsonl").write_text('{"episode_index": 1}')
    with pytest.raises(ValueError, match="inconsistent"):
        validate_split(train, val, ["planner_demos"])


def test_validation_set_must_pad_actions_like_the_training_set(monkeypatch):
    def metadata(absolute):
        return SimpleNamespace(modalities=SimpleNamespace(action={"z": SimpleNamespace(absolute=absolute)}))

    class Mixture(list):
        def __init__(self, absolute):
            super().__init__(["first", "second"])
            transforms = SimpleNamespace(eval=lambda: None)
            self.datasets = [
                SimpleNamespace(
                    dataset_name="planner_demos",
                    tag="oxe",
                    metadata=metadata(absolute),
                    transforms=transforms,
                    set_transforms_metadata=lambda merged: None,
                )
            ]
            self.merged_metadata = {"oxe": metadata(absolute)}

    loader = ModuleType("starVLA.dataloader.visual_prompt_datasets")
    loader.get_vla_dataset = lambda *args, **kwargs: Mixture(absolute=False)
    monkeypatch.setitem(sys.modules, loader.__name__, loader)
    monkeypatch.setattr("starVLA.training.action_probe.validate_split", lambda *args: None)
    cfg = OmegaConf.create(
        {
            "trainer": {"validation_root": "/val", "validation_vp_dir": "/val_vp"},
            "datasets": {"vla_data": {"data_root_dir": "/d", "visual_prompt_dir": "/v", "per_device_batch_size": 1}},
            "framework": {"action_model": {"past_action_window_size": 0, "future_action_window_size": 1}},
        }
    )
    assert validation_batch(cfg, Mixture(absolute=False)) == ["first"]
    with pytest.raises(ValueError, match="planner_demos pads actions differently"):
        validation_batch(cfg, Mixture(absolute=True))


def test_fixed_probe_leaves_stream_and_model_mode_unchanged(tmp_path):
    class Predictor(torch.nn.Module):
        def predict_action(self, examples):
            assert not self.training and not torch.is_grad_enabled()
            return {"normalized_actions": np.zeros((len(examples), 2, 1))}

    cfg = OmegaConf.create(
        {
            "trainer": {"loss_scale": {"vla": 1.0}},
            "datasets": {"vla_data": {"per_device_batch_size": 1}},
            "framework": {"action_model": {"past_action_window_size": 0, "future_action_window_size": 1}},
            "output_dir": str(tmp_path),
        }
    )
    acc = SimpleNamespace(
        gradient_accumulation_steps=1, num_processes=1, device="cpu", is_main_process=True, unwrap_model=lambda m: m
    )
    model = Predictor()
    trainer = VisualPromptTrainer(cfg, model, SimpleNamespace(dataset=None), None, None, acc)
    # There is no training iterator. Consuming a new batch here must fail.
    example = {"image": [np.zeros((3, 3, 3), dtype=np.uint8)], "lang": "move", "action": [[0], [2]]}
    for name, scale in (("train_probe", 1), ("validation", 2)):
        examples = [{**example, "action": np.array(example["action"]) * scale}]
        trainer.probes[name] = examples
        trainer.probe_hashes[name] = probe_digest(examples)
    assert len(set(trainer.probe_hashes.values())) == 2
    first = trainer.eval_action_model()
    assert first["train_probe_action_mse"] == 2
    assert first["validation_action_mse"] == 8
    assert model.training
    trainer.completed_steps = 7
    assert trainer.eval_action_model() == first
    trainer.probes["validation"][0]["action"] = [[1]]
    with pytest.raises(ValueError, match="Invalid action targets"):
        trainer.eval_action_model()
    assert model.training
    rows = [json.loads(line) for line in (tmp_path / "action_probes.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [0, 7]
    assert rows[0]["probe_sha256"] == rows[1]["probe_sha256"]


def test_guard_applies_to_training_with_validation(tmp_path):
    machine = MachineConfig(starvla_python="/env/python", off_limits_gpus=[1])
    cfg = FinetuneConfig("demo", "vla_p", "/data", "/vp", run_root=str(tmp_path), validation_root="/other")
    with pytest.raises(ValueError, match="together"):
        build_finetune_command(cfg, machine)
    cfg.validation_vp_dir = "/other_vp"
    cfg.eval_interval = 16
    cmd, _, _ = build_finetune_command(cfg, machine)
    assert cmd[cmd.index("--trainer.eval_interval") + 1] == "16"
    assert cmd[cmd.index("--trainer.validation_vp_dir") + 1] == "/other_vp"
    cfg.gpu = 1
    cfg.allow_busy_gpu = True
    with pytest.raises(ValueError, match="off limits"):
        build_finetune_command(cfg, machine)
