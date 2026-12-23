"""CPU tests of the fine-tuning trainer with small stand-ins for the VLM, DeepSpeed and wandb."""

from __future__ import annotations

import contextlib
import json
import logging
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from accelerate import Accelerator
from accelerate.data_loader import prepare_data_loader
from accelerate.state import AcceleratorState
from accelerate.utils.deepspeed import DeepSpeedEngineWrapper
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from starVLA.model.framework.base_framework import baseframework
from starVLA.training import train_starvla_visual_prompt as training
from starVLA.training.train_starvla_visual_prompt import (
    IGNORE_INDEX,
    VisualPromptTrainer,
    answer_labels,
    setup_optimizer_and_scheduler,
)
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups
from vpvla.config import REPO_ROOT

ANSWERS = ('[{"point_2d": [12, 7], "label": "target_object"}]', '[{"bbox_2d": [3, 4, 50, 60], "label": "x"}]')
PAD, IMAGE = "<pad>", "<image>"


class Tokenizer:
    """Whole words are tokens, and a space joins the brackets after it, as in the Qwen vocabulary."""

    def __init__(self):
        self.pieces = [PAD, IMAGE]

    def encode(self, text: str) -> list[int]:
        found = re.findall(r' \[\{"|<[^>]+>| ?\w+|.|\n', text)
        self.pieces += [p for p in dict.fromkeys(found) if p not in self.pieces]
        return [self.pieces.index(p) for p in found]

    def decode(self, tokens: list[int], clean_up_tokenization_spaces: bool) -> str:
        return "".join(self.pieces[t] for t in tokens)


class VLM(torch.nn.Module):
    """The loss is a mean over the supervised tokens, as in the Hugging Face causal language models."""

    def __init__(self):
        super().__init__()
        self.processor = SimpleNamespace(tokenizer=Tokenizer())
        self.weight = torch.nn.Parameter(torch.full((400,), 0.5))

    def build_qwenvl_inputs(self, images, instructions):
        texts = [f"<user>{IMAGE * 4}{text}<end>\n<assistant>\n" for text in instructions]
        rows = [self.processor.tokenizer.encode(text) for text in texts]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([[0] * (width - len(row)) + row for row in rows]),
            "attention_mask": torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows]),
        }

    def forward(self, input_ids, attention_mask, labels, use_cache):
        return SimpleNamespace(loss=(self.weight[input_ids[labels != IGNORE_INDEX]] ** 2).mean())


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.qwen_vl_interface = VLM()
        self.action_model = torch.nn.Linear(1, 1)

    def forward(self, batch):
        inputs = torch.tensor([[float(s["x"])] for s in batch])
        shared = self.qwen_vl_interface.weight.sum()
        return {"action_loss": (self.action_model(inputs) * shared).square().mean()}


class Engine(torch.nn.Module):
    """DeepSpeed's rule: `step` follows every backward and updates only at an accumulation boundary."""

    def __init__(self, module, lr=0.01):
        super().__init__()
        self.module = module
        self.optimizer = torch.optim.SGD(module.parameters(), lr=lr)
        self.boundary = True
        self.applied: list[dict[str, torch.Tensor]] = []

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)

    def forward(self, batch):
        return self.module(batch)

    def set_gradient_accumulation_boundary(self, is_boundary):
        self.boundary = is_boundary

    def backward(self, loss):
        loss.backward()

    def step(self):
        if self.boundary:
            self.applied.append({n: p.grad.clone() for n, p in self.module.named_parameters() if p.grad is not None})
            self.optimizer.step()
            self.optimizer.zero_grad()


@pytest.fixture
def fresh_accelerate():
    """Accelerate keeps process-wide state, so give it back clean."""
    AcceleratorState._reset_state(reset_partial_state=True)
    yield
    AcceleratorState._reset_state(reset_partial_state=True)


def _config(**trainer):
    return OmegaConf.create(
        {
            "trainer": {
                "loss_scale": {"vla": 1.0, "visual_prompt": 0.1},
                "learning_rate": {"base": 1e-3, "action_model": 1e-2},
                "optimizer": {"betas": [0.9, 0.95], "weight_decay": 0.0, "eps": 1e-8},
                "lr_scheduler_type": "linear",
                "num_warmup_steps": 0,
                "scheduler_specific_kwargs": {},
                "gradient_clipping": None,
                "max_train_steps": 10,
                "logging_frequency": 1,
                "eval_interval": 100,
                "save_interval": 10,
                **trainer,
            },
            "datasets": {"vla_data": {"per_device_batch_size": 2, "dataset_py": "visual_prompt_datasets_inline_vp"}},
        }
    )


def _batch(with_prompts: bool = True) -> list[dict]:
    return [
        {
            "x": i + 1,
            "has_vp": with_prompts,
            "vp_image_overlayed": None,
            "vp_instruction": "Find it" + " now" * i,
            "vp_answer": answer,
        }
        for i, answer in enumerate(ANSWERS)
    ]


def _deepspeed_trainer(policy: Policy, newer_accelerate: bool = False) -> tuple[VisualPromptTrainer, Engine]:
    engine = Engine(policy)

    def newer_backward(loss):
        """As in accelerate 1.16: the wrapper sets the boundary itself and steps only there."""
        engine.set_gradient_accumulation_boundary(is_boundary=accelerator.sync_gradients)
        engine.backward(loss)
        if accelerator.sync_gradients:
            engine.step()

    accelerator = SimpleNamespace(
        accumulate=lambda model: contextlib.nullcontext(),
        backward=newer_backward if newer_accelerate else DeepSpeedEngineWrapper(engine).backward,
        sync_gradients=True,
        device="cpu",
        num_processes=1,
        gradient_accumulation_steps=1,
    )
    trainer = VisualPromptTrainer(_config(), engine, SimpleNamespace(dataset=None), Mock(), Mock(), accelerator)
    return trainer, engine


@pytest.mark.parametrize("newer_accelerate", [False, True])
def test_one_optimizer_update_on_the_summed_loss_per_batch(newer_accelerate):
    trainer, engine = _deepspeed_trainer(Policy(), newer_accelerate)
    batch = _batch()
    reference = Policy()
    reference.load_state_dict(engine.module.state_dict())
    metrics = trainer._train_step(batch)

    # The visual-prompt loss covers only the answers, so spell them out instead of asking the trainer.
    tokenizer = engine.module.qwen_vl_interface.processor.tokenizer
    answers = [token for answer in ANSWERS for token in tokenizer.encode(f" {answer}")]
    vp_loss = (reference.qwen_vl_interface.weight[answers] ** 2).mean()
    (reference(batch)["action_loss"] + 0.1 * vp_loss).backward()
    assert metrics["vp_loss"] == pytest.approx(0.1 * vp_loss.item())
    assert len(engine.applied) == 1
    for name, parameter in reference.named_parameters():
        torch.testing.assert_close(engine.applied[0][name], parameter.grad)

    # The boundary is set again on every backward, so a batch without prompts still updates once.
    for with_prompts in (False, True, True, False):
        before = len(engine.applied)
        trainer._train_step(_batch(with_prompts))
        assert len(engine.applied) == trainer.lr_scheduler.step.call_count == before + 1
    trainer.accelerator.sync_gradients = False
    trainer._train_step(batch)
    assert len(engine.applied) == trainer.lr_scheduler.step.call_count == 5


def test_a_prompt_loss_without_a_gradient_is_an_error():
    trainer, engine = _deepspeed_trainer(Policy())
    trainer._vp_forward_loss = lambda samples: torch.tensor(1.0)
    with pytest.raises(RuntimeError, match="reaches no trainable parameter"):
        trainer._train_step(_batch())
    assert not engine.applied


def test_only_the_answer_tokens_are_supervised():
    vlm = VLM()
    tokenizer = vlm.processor.tokenizer
    prompts = [f"Find it{' now' * i} like [1, 2]\nAnswer: {a}" for i, a in enumerate(ANSWERS)]
    inputs = vlm.build_qwenvl_inputs(None, prompts)
    assert (inputs["attention_mask"] == 0).any()
    labels = answer_labels(inputs["input_ids"], inputs["attention_mask"], list(ANSWERS), tokenizer)
    for row, answer in enumerate(ANSWERS):
        kept = labels[row] != IGNORE_INDEX
        assert torch.equal(labels[row][kept], inputs["input_ids"][row][kept])
        assert tokenizer.decode(labels[row][kept].tolist(), False) == f" {answer}"
        assert not kept[inputs["attention_mask"][row] == 0].any()
        assert not kept[inputs["input_ids"][row] == tokenizer.pieces.index(IMAGE)].any()
    with pytest.raises(ValueError, match="does not contain the answer"):
        answer_labels(inputs["input_ids"], inputs["attention_mask"], ["[]", "missing"], tokenizer)


def test_schedule_advances_once_per_optimizer_update(fresh_accelerate):
    accelerator = Accelerator(cpu=True, gradient_accumulation_steps=4)
    policy, cfg = Policy(), _config()
    optimizer, scheduler = setup_optimizer_and_scheduler(policy, cfg)
    updates = []
    optimizer.register_step_post_hook(lambda *args: updates.append(1))
    model, prepared = accelerator.prepare(policy, optimizer)
    trainer = VisualPromptTrainer(cfg, model, SimpleNamespace(dataset=None), prepared, scheduler, accelerator)
    for _ in range(12):
        trainer._train_step(_batch())
    assert len(updates) == scheduler.last_epoch == 3
    assert scheduler.get_last_lr()[0] == pytest.approx(1e-2 * 7 / 10)


class EpochDataset(Dataset):
    epoch = 0

    def __len__(self):
        return 8

    def __getitem__(self, index):
        return hash((self.epoch, index)) % 100_003

    def set_epoch(self, epoch):
        self.epoch = epoch


def test_the_batch_stream_moves_to_the_next_epoch_in_the_workers():
    def stream(workers: int) -> list[int]:
        loader = DataLoader(EpochDataset(), batch_size=4, num_workers=workers, collate_fn=list)
        trainer = SimpleNamespace(vla_train_dataloader=prepare_data_loader(loader, put_on_device=False))
        trainer.vla_iter = iter(trainer.vla_train_dataloader)
        return [x for _ in range(6) for x in VisualPromptTrainer._get_next_batch(trainer)]

    samples = stream(2)
    assert len({tuple(samples[i : i + 8]) for i in (0, 8, 16)}) == 3
    assert samples == stream(0)


@pytest.mark.parametrize(("steps", "saved"), [(4, [2, 4]), (3, [2, 3])])
def test_the_last_weights_are_saved_exactly_once(fresh_accelerate, tmp_path, steps, saved):
    cfg = _config(max_train_steps=steps, save_interval=2)
    cfg.output_dir = str(tmp_path)
    gathered = []

    def get_state_dict(model):
        gathered.append(trainer.completed_steps)
        return {"step": torch.tensor(trainer.completed_steps)}

    accelerator = SimpleNamespace(
        is_main_process=True,
        is_local_main_process=False,
        sync_gradients=True,
        num_processes=1,
        gradient_accumulation_steps=1,
        get_state_dict=get_state_dict,
        wait_for_everyone=lambda: None,
        print=lambda message: None,
    )
    trainer = VisualPromptTrainer(cfg, None, SimpleNamespace(dataset=None), None, None, accelerator)
    trainer.vla_train_dataloader = [[{}]] * 5
    trainer.checkpoint_dir = str(tmp_path / "checkpoints")
    (tmp_path / "checkpoints").mkdir()
    trainer.probes["train_probe"] = []
    trainer.eval_action_model = lambda metrics: metrics
    trainer._train_step = lambda batch: {}
    trainer.lr_scheduler = SimpleNamespace(get_last_lr=lambda: [0.0])
    trainer.tracker = SimpleNamespace(log=lambda metrics, step: None, finish=lambda: None)
    Accelerator(cpu=True)  # the accelerate logger needs its state
    trainer.train()

    assert gathered == saved
    files = {p.name: int(torch.load(p)["step"]) for p in (tmp_path / "checkpoints").iterdir()}
    assert files == {f"steps_{n}_pytorch_model.pt": n for n in saved}
    assert not (tmp_path / "final_model").exists()
    assert [json.loads(line)["steps"] for line in (tmp_path / "summary.jsonl").read_text().splitlines()] == saved


@pytest.mark.parametrize(
    ("setting", "accumulation", "message"),
    [
        ("trainer.is_resume=true", 1, "is_resume is not supported"),
        ("trainer.gradient_accumulation_steps=4", 1, "gradient_accumulation_steps must be 1, got 4"),
        ("use_inline_vp=false", 1, "The visual-prompt loss needs"),
        ("datasets.vla_data.dataset_py=vlm_datasets", 1, "The visual-prompt loss needs"),
        ("trainer.is_resume=false", 4, "Gradient accumulation must be 1, got 4"),
        ("trainer.gradient_accumulation_steps=1", 1, "all checks passed"),
    ],
)
def test_main_logs_steps_and_rejects_unsupported_settings(monkeypatch, caplog, setting, accumulation, message):
    accelerator = SimpleNamespace(gradient_accumulation_steps=accumulation, state=None, print=lambda message: None)
    monkeypatch.setattr(training, "DeepSpeedPlugin", lambda: None)
    monkeypatch.setattr(training, "Accelerator", lambda deepspeed_plugin: accelerator)
    # The first call after the checks, before anything is seeded, created or loaded.
    monkeypatch.setattr(training, "setup_directories", Mock(side_effect=ValueError("all checks passed")))
    caplog.set_level(logging.WARNING)  # restores the level of the root logger afterwards
    monkeypatch.setattr(logging.getLogger(), "handlers", [])  # basicConfig does nothing beside pytest's handlers
    cfg = OmegaConf.merge(_config(), {"is_debug": False}, OmegaConf.from_dotlist([setting]))
    with pytest.raises(ValueError, match=message):
        training.main(cfg)
    assert logging.getLogger().level == logging.INFO


def test_missing_weights_and_module_paths_are_errors(tmp_path):
    source, path = Policy(), tmp_path / "model.pt"
    torch.nn.init.constant_(source.action_model.weight, 7.0)
    modules = "qwen_vl_interface, action_model"
    torch.save(source.state_dict(), path)
    for reload_modules in (modules, None):
        model = TrainerUtils.load_pretrained_backbones(Policy(), path, reload_modules)
        for name, value in source.state_dict().items():
            assert torch.equal(model.state_dict()[name], value)
    assert TrainerUtils.load_pretrained_backbones(model, "") is model

    with pytest.raises(ValueError, match=r"'typo\.x' does not exist"):
        TrainerUtils.load_pretrained_backbones(Policy(), path, "typo.x")
    torch.save({k: v for k, v in source.state_dict().items() if not k.startswith("action_model")}, path)
    with pytest.raises(ValueError, match="no parameters for module 'action_model'"):
        TrainerUtils.load_pretrained_backbones(Policy(), path, modules)
    with pytest.raises(RuntimeError, match="Missing key"):
        TrainerUtils.load_pretrained_backbones(Policy(), path)
    torch.save({f"module.{k}": v for k, v in source.state_dict().items()}, path)
    with pytest.raises(ValueError, match="no parameters for module 'qwen_vl_interface'"):
        TrainerUtils.load_pretrained_backbones(Policy(), path, modules)

    # The mapped file can go away, because the weights were copied out of it.
    path.unlink()
    assert model.action_model.weight.item() == 7.0

    TrainerUtils.freeze_backbones(model, "qwen_vl_interface")
    TrainerUtils.print_trainable_parameters(model)
    assert [n for n, p in model.named_parameters() if p.requires_grad] == ["action_model.weight", "action_model.bias"]
    with pytest.raises(ValueError, match="'typo' does not exist"):
        TrainerUtils.freeze_backbones(model, "action_model,typo")

    groups = build_param_lr_groups(model, _config(freeze_modules="qwen_vl_interface"))
    assert [(g["name"], g["lr"], len(g["params"])) for g in groups] == [("action_model", 1e-2, 2)]
    for bad in ({"freeze_modules": "typo"}, {"learning_rate": {"base": 1e-3, "typo": 1e-2}}):
        with pytest.raises(ValueError, match="'typo' does not exist"):
            build_param_lr_groups(model, _config(**bad))


def test_policy_server_copies_the_weights_and_rejects_other_ones(tmp_path, monkeypatch):
    source, path = Policy(), tmp_path / "run/checkpoints/a.pt"
    torch.nn.init.constant_(source.action_model.weight, 7.0)
    path.parent.mkdir(parents=True)
    torch.save(source.state_dict(), path)
    (tmp_path / "run/config.yaml").write_text("trainer: {pretrained_checkpoint: base.pt}")
    (tmp_path / "run/dataset_statistics.json").write_text("{}")
    monkeypatch.setattr("starVLA.model.framework.base_framework.build_framework", lambda cfg: Policy())
    model = baseframework.from_pretrained(str(path))
    torch.save({"other": torch.zeros(1)}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        baseframework.from_pretrained(str(path))
    path.unlink()
    for name, value in source.state_dict().items():
        assert torch.equal(model.state_dict()[name], value)


def test_importing_the_training_code_leaves_logging_and_torch_distributed_alone():
    script = """
import logging, torch.distributed
handler, earlier = logging.NullHandler(), logging.getLogger("earlier")
logging.basicConfig(handlers=[handler], level=logging.WARNING)
import starVLA.training.trainer_utils.trainer_tools, starVLA.model.framework.base_framework
import starVLA.training.train_starvla_visual_prompt
assert not earlier.disabled
assert logging.getLogger().handlers == [handler] and logging.getLogger().level == logging.WARNING
assert not torch.distributed.is_initialized()
"""
    env = {"WORLD_SIZE": "1", "RANK": "0", "LOCAL_RANK": "0", "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29555"}
    subprocess.run([sys.executable, "-c", script], cwd=REPO_ROOT, env=env, check=True)
