"""Regression tests for fine-tuning diagnostics, independent of the actual VLA weights."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from starVLA.training.action_probe import action_errors, probe_digest
from starVLA.training.train_starvla_visual_prompt import VisualPromptTrainer


def test_metrics_use_whole_chunks_and_elementwise_mse():
    pred = np.zeros((1, 2, 2))
    ex = [{"action": [[0, 3], [-4, 0]]}]
    assert action_errors(pred, ex) == {"action_mse": 6.25, "action_mae": 1.75, "examples": 1}
    for bad in (pred[:, :1], pred * np.nan, np.zeros((2, 2))):
        with pytest.raises(ValueError, match="Invalid action predictions"):
            action_errors(bad, ex)
    for rows in (1, 3):
        with pytest.raises(ValueError, match="Invalid action predictions"):
            action_errors(pred, [{"action": np.zeros((rows, 2))}])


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
    with pytest.raises(ValueError, match="Invalid action predictions"):
        trainer.eval_action_model()
    assert model.training
    rows = [json.loads(line) for line in (tmp_path / "action_probes.jsonl").read_text().splitlines()]
    assert [row["step"] for row in rows] == [0, 7]
    assert rows[0]["probe_sha256"] == rows[1]["probe_sha256"]
