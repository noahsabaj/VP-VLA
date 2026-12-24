"""CPU tests of the fine-tuning trainer with small stand-ins for the VLM, DeepSpeed and wandb.

The contract tests run the trainer's real `main()` on a real LeRobot export and a small random Qwen3-VL. Only the
tokenizer, the pretrained weights, DeepSpeed and wandb are stand-ins there. The launch tests at the end start real
fine-tunes, and one of them evaluates the result. Like the tests of the training data, they need the packages of the
`test` extra. Without them they are skipped, or fail in CI.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import pickle
import random
import re
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import accelerate.accelerator
import numpy as np
import pytest
import test_end_to_end as end_to_end
import torch
import transformers
from accelerate import Accelerator
from accelerate.data_loader import prepare_data_loader
from accelerate.state import AcceleratorState
from accelerate.utils import deepspeed as accelerate_deepspeed
from accelerate.utils.deepspeed import DeepSpeedEngineWrapper
from helpers import write_checkpoint
from omegaconf import OmegaConf
from test_starvla_data import _edit_prompts, _export, _prompt_file, _require
from torch.utils.data import DataLoader, Dataset
from transformers import BatchFeature, Qwen3VLConfig, Qwen3VLForConditionalGeneration

import starVLA.dataloader
from starVLA.model.framework import build_framework
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.framework.QwenOFT import Qwenvl_OFT
from starVLA.training import contract
from starVLA.training import train_starvla_visual_prompt as training
from starVLA.training.contract import ContractError, config_digest, require_contract
from starVLA.training.train_starvla_visual_prompt import (
    IGNORE_INDEX,
    VisualPromptTrainer,
    answer_labels,
    setup_optimizer_and_scheduler,
)
from starVLA.training.trainer_utils.trainer_tools import TrainerUtils, build_param_lr_groups
from vpvla.codec import flat
from vpvla.machine import Machine
from vpvla.policy_io import ActionRange
from vpvla.spec import TrainSpec, Validation
from vpvla.store import REPO_ROOT
from vpvla.training.finetune import ACCELERATE_CONFIG, launch_finetune

ANSWERS = ('[{"point_2d": [12, 7], "label": "target_object"}]', '[{"bbox_2d": [3, 4, 50, 60], "label": "x"}]')
PAD, IMAGE = "<pad>", "<image>"


# What `accelerate launch` sets for one DeepSpeed process, but on the CPU.
LAUNCH_ENV = {
    "ACCELERATE_USE_DEEPSPEED": "true",
    "ACCELERATE_DEEPSPEED_CONFIG_FILE": str(REPO_ROOT / "starVLA/config/deepseeds/ds_config.yaml"),
    "ACCELERATE_TORCH_DEVICE": "cpu",
    "LOCAL_RANK": "0",
    "RANK": "0",
    "WORLD_SIZE": "1",
}


class Tokenizer:
    """Whole words are tokens, and a space or a full stop joins the brackets beside it, as in the Qwen vocabulary."""

    def __init__(self):
        self.pieces = [PAD, IMAGE]

    def encode(self, text: str) -> list[int]:
        found = re.findall(r' \[\{"|\]\.|<[^>]+>| ?\w+|.|\n', text)
        self.pieces += [p for p in dict.fromkeys(found) if p not in self.pieces]
        return [self.pieces.index(p) for p in found]

    def decode(self, tokens: list[int], clean_up_tokenization_spaces: bool) -> str:
        return "".join(self.pieces[t] for t in tokens)

    def __call__(self, text: str, add_special_tokens: bool) -> dict[str, list[int]]:
        return {"input_ids": self.encode(text)}

    def left_padded(self, texts: list[str]) -> dict[str, torch.Tensor]:
        rows = [self.encode(text) for text in texts]
        width = max(map(len, rows))
        return {
            "input_ids": torch.tensor([[0] * (width - len(row)) + row for row in rows]),
            "attention_mask": torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in rows]),
        }


class VLM(torch.nn.Module):
    """The loss is a mean over the supervised tokens, as in the Hugging Face causal language models."""

    def __init__(self):
        super().__init__()
        self.processor = SimpleNamespace(tokenizer=Tokenizer())
        self.weight = torch.nn.Parameter(torch.full((400,), 0.5))

    def build_qwenvl_inputs(self, images, instructions):
        return self.processor.tokenizer.left_padded(
            [f"<user>{IMAGE * 4}{text}<end>\n<assistant>\n" for text in instructions]
        )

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


class ZeroEngine(Engine):
    """As with ZeRO stage 2, no gradient stays in `grad` after its backward. `step` clips and applies their sum."""

    def __init__(self, module, optimizer, clip):
        torch.nn.Module.__init__(self)
        self.module, self.optimizer, self.clip = module, optimizer, clip
        self.boundary = True
        self.sums: dict[torch.nn.Parameter, torch.Tensor] = {}
        self.global_steps = self.skipped_steps = 0

    def backward(self, loss):
        loss.backward()
        for parameter in self.module.parameters():
            if parameter.grad is not None:
                self.sums[parameter] = self.sums.get(parameter, 0) + parameter.grad
                parameter.grad = None

    def step(self):
        if not self.boundary:
            return
        for parameter, total in self.sums.items():
            parameter.grad = total
        torch.nn.utils.clip_grad_norm_(self.sums, self.clip)
        self.optimizer.step()
        self.optimizer.zero_grad()
        self.sums = {}
        self.global_steps += 1


def deepspeed_initialize(model, optimizer, config_params):
    assert config_params["zero_optimization"]["stage"] == 2
    deepspeed_initialize.weights = _digest(model.state_dict())
    return ZeroEngine(model, optimizer, config_params["gradient_clipping"]), optimizer, None, None


def _digest(value) -> str:
    if isinstance(value, dict):
        value = {name: tensor.numpy().tobytes() for name, tensor in value.items()}
    return hashlib.sha256(pickle.dumps(value)).hexdigest()


class WandbRun:
    """Write the start state, every logged step and the last random states."""

    def __init__(self, dir, **options):  # noqa: A002
        Path(dir).mkdir(parents=True, exist_ok=True)
        self.path = Path(dir) / "steps.jsonl"
        self._write({"weights": deepspeed_initialize.weights, **self._random_states()})

    def _write(self, row):
        with self.path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    @staticmethod
    def _random_states():
        states = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state().tolist()}
        return {name: _digest(repr(state)) for name, state in states.items()}

    def log(self, metrics, step):
        self._write({k: v for k, v in metrics.items() if k not in ("data_time", "model_time")} | {"step": step})

    def finish(self):
        self._write(self._random_states())


def write_fake_packages(folder: Path) -> Path:
    """Accelerate looks for an installed DeepSpeed, so give it packages on disk that lead back to this file."""
    for name, source in {
        "deepspeed/__init__.py": (
            "from test_trainer import ZeroEngine as DeepSpeedEngine\n"
            "from test_trainer import deepspeed_initialize as initialize\n"
            "from deepspeed.runtime import lr_schedules\n"
        ),
        "deepspeed/runtime/__init__.py": "",
        "deepspeed/runtime/lr_schedules.py": "VALID_LR_SCHEDULES = []\n",
        "deepspeed/comm.py": (
            "import torch.distributed\n"
            "from torch.distributed import is_initialized\n"
            "def init_distributed(dist_backend, auto_mpi_discovery):\n"
            "    store = torch.distributed.HashStore()\n"
            "    torch.distributed.init_process_group(dist_backend, store=store, rank=0, world_size=1)\n"
        ),
        "deepspeed/checkpoint/__init__.py": "",
        "deepspeed/checkpoint/utils.py": (
            "def clone_tensors_for_torch_save(state):\n    return {name: x.clone() for name, x in state.items()}\n"
        ),
        "deepspeed-0.16.9.dist-info/METADATA": "Metadata-Version: 2.1\nName: deepspeed\nVersion: 0.16.9\n",
        "wandb.py": "from test_trainer import WandbRun as init",
    }.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    return folder


class Processor:
    def __init__(self):
        self.tokenizer = Tokenizer()

    def apply_chat_template(self, messages, **options):
        assert options["padding"] and options["add_generation_prompt"]
        texts = []
        for [message] in messages:
            parts = [IMAGE * 4 if part["type"] == "image" else part["text"] for part in message["content"]]
            texts.append(f"<user>{''.join(parts)}<end>\n<assistant>\n")
        return BatchFeature(self.tokenizer.left_padded(texts))


def small_qwen(model_id, **options):
    """A random Qwen3-VL with two layers, instead of the pretrained 4B model."""
    text = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "vocab_size": 4000,
        "rope_scaling": {"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True},
    }
    vision = {"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32}
    vision["deepstack_visual_indexes"] = [0]
    return Qwen3VLForConditionalGeneration(Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=3999))


def pretend_pretrained(set_attribute):
    set_attribute(transformers.Qwen3VLForConditionalGeneration, "from_pretrained", small_qwen)
    set_attribute(transformers.AutoProcessor, "from_pretrained", lambda model_id: Processor())


def run_as_accelerate(argv: list[str], *, contract_runs: bool = True) -> None:
    """Do what `accelerate launch` does for one CPU process: set the environment and run the real trainer script."""
    if not contract_runs:
        if "--contract" in argv:
            return
        contract.require_contract = lambda cfg, digest: None
    pretend_pretrained(setattr)
    script = argv.index("starVLA/training/train_starvla_visual_prompt.py")
    sys.argv = argv[script:]
    runpy.run_path(sys.argv[0], run_name="__main__")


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
                "gradient_clipping": 1.0,
                "max_train_steps": 10,
                "logging_frequency": 1,
                "eval_interval": 100,
                "save_interval": 10,
                **trainer,
            },
            "framework": {
                "action_model": {"action_dim": 7, "past_action_window_size": 0, "future_action_window_size": 15}
            },
            "datasets": {
                "vla_data": {
                    "per_device_batch_size": 2,
                    "dataset_py": "visual_prompt_datasets_inline_vp",
                    "image_size": [224, 224],
                    "feed_both_images": True,
                    "target_object_prompt_type": "crosshair",
                    "target_location_prompt_type": "box",
                }
            },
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
    assert len(updates) == scheduler.last_epoch == contract._updates(trainer) == 3
    assert scheduler.get_last_lr()[0] == pytest.approx(1e-2 * 7 / 10)


def test_the_optimizer_follows_the_config():
    settings = {"betas": [0.8, 0.9], "weight_decay": 0.02, "eps": 1e-7}
    optimizer, _ = setup_optimizer_and_scheduler(Policy(), _config(optimizer=settings))
    for group in optimizer.param_groups:
        assert {name: group[name] for name in settings} == {**settings, "betas": (0.8, 0.9)}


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
    assert [json.loads(line)["steps"] for line in (tmp_path / "summary.jsonl").read_text().splitlines()] == saved


@pytest.mark.parametrize(
    ("setting", "accumulation", "message"),
    [
        ("trainer.is_resume=true", 1, "is_resume is not supported"),
        ("trainer.gradient_accumulation_steps=4", 1, "gradient_accumulation_steps must be 1, got 4"),
        ("trainer.gradient_clipping=0.5", 1, r"gradient_clipping must be 1\.0, as in .*/ds_config\.yaml, got 0\.5"),
        ("trainer.gradient_clipping=null", 1, r"gradient_clipping must be 1\.0, as in .*/ds_config\.yaml, got None"),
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
    monkeypatch.setattr(training, "set_seed", Mock(side_effect=ValueError("all checks passed")))
    caplog.set_level(logging.WARNING)  # restores the level of the root logger afterwards
    monkeypatch.setattr(logging.getLogger(), "handlers", [])  # basicConfig does nothing beside pytest's handlers
    cfg = OmegaConf.merge(_config(), OmegaConf.from_dotlist([setting]))
    with pytest.raises(ValueError, match=message):
        training.main(cfg, contract=True)
    launched = OmegaConf.load(REPO_ROOT / ACCELERATE_CONFIG).deepspeed_config.deepspeed_config_file
    assert training.DEEPSPEED_CONFIG.samefile(REPO_ROOT / launched)
    assert logging.getLogger().level == logging.INFO


def test_missing_weights_and_module_paths_are_errors(tmp_path):
    source, path = Policy(), tmp_path / "model.pt"
    torch.nn.init.constant_(source.action_model.weight, 7.0)
    torch.save(source.state_dict(), path)
    model = TrainerUtils.load_pretrained_backbones(Policy(), path)
    path.unlink()  # the mapped file can go away, because the weights were copied out of it
    for name, value in source.state_dict().items():
        assert torch.equal(model.state_dict()[name], value)
    weights = source.state_dict()
    for wrong, message in (
        ({k: v for k, v in weights.items() if not k.startswith("action_model")}, "Missing key.*action_model.weight"),
        ({**weights, "other": torch.zeros(1)}, 'Unexpected key.*"other"'),
        ({f"module.{k}": v for k, v in weights.items()}, "Missing key"),
    ):
        torch.save(wrong, path)
        with pytest.raises(RuntimeError, match=rf"(?s){message}"):
            TrainerUtils.load_pretrained_backbones(Policy(), path)

    TrainerUtils.freeze_backbones(model, "qwen_vl_interface")
    TrainerUtils.print_trainable_parameters(model)
    assert [n for n, p in model.named_parameters() if p.requires_grad] == ["action_model.weight", "action_model.bias"]
    with pytest.raises(ValueError, match="'typo' does not exist"):
        TrainerUtils.freeze_backbones(model, "action_model,typo")

    for frozen, group in (("qwen_vl_interface", ("action_model", 1e-2, 2)), ("action_model", ("base", 1e-3, 1))):
        groups = build_param_lr_groups(model, _config(freeze_modules=frozen))
        assert [(g["name"], g["lr"], len(g["params"])) for g in groups] == [group]
    for bad in ({"freeze_modules": "typo"}, {"learning_rate": {"base": 1e-3, "typo": 1e-2}}):
        with pytest.raises(ValueError, match="'typo' does not exist"):
            build_param_lr_groups(model, _config(**bad))


def test_policy_server_copies_the_weights_and_rejects_other_ones(tmp_path, monkeypatch):
    source, path = Policy(), tmp_path / "run/checkpoints/a.pt"
    torch.nn.init.constant_(source.action_model.weight, 7.0)
    path.parent.mkdir(parents=True)
    torch.save(source.state_dict(), path)
    config, built = tmp_path / "config.yaml", []
    config.write_text("framework: {name: QwenOFT, qwenvl: {base_vlm: Qwen/Qwen3-VL-4B-Instruct}}")
    monkeypatch.setattr(
        "starVLA.model.framework.base_framework.build_framework", lambda cfg: built.append(cfg) or Policy()
    )
    base = tmp_path / "Qwen3-VL-base"
    model = baseframework.from_pretrained(path, config, base)
    assert built[0].framework == {"name": "QwenOFT", "qwenvl": {"base_vlm": str(base)}}
    torch.save({"other": torch.zeros(1)}, path)
    with pytest.raises(RuntimeError, match="Missing key"):
        baseframework.from_pretrained(path, config, base)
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


def _export_demonstrations(root: Path) -> None:
    """Three episodes. One has no target location, so prompts and answers differ in length."""
    _export(root)
    with np.load(_prompt_file(root, 1)) as prompts:
        empty = np.zeros_like(prompts["location_masks"])
    _edit_prompts(_prompt_file(root, 1), location_masks=empty)


@pytest.fixture(scope="module")
def demonstrations(tmp_path_factory):
    _require("av", "pandas", "pyarrow")
    root = tmp_path_factory.mktemp("demonstrations")
    _export_demonstrations(root)
    return root


def _training_config(root: Path, **data):
    """What the config.yaml beside a published checkpoint holds, plus a run folder."""
    cfg = _config(max_train_steps=5, save_interval=5, num_warmup_steps=2)
    trainer = {
        "freeze_modules": "qwen_vl_interface.model.model.visual, qwen_vl_interface.model.model.language_model.layers.0"
    }
    return OmegaConf.merge(
        cfg,
        {
            "seed": 7,
            "run_id": "run",
            "output_dir": str(root / "runs/run"),
            "wandb_project": "p",
            "wandb_entity": None,
            "framework": {
                "name": "QwenOFT",
                "qwenvl": {"base_vlm": "Qwen/Qwen3-VL-4B-Instruct"},
            },
            "trainer": trainer,
            "datasets": {
                "vla_data": {
                    "data_root_dir": str(root / "data"),
                    "visual_prompt_dir": str(root / "prompts"),
                    "data_mix": "vla_p",
                    "per_device_batch_size": 4,
                    "num_workers": 0,
                    "video_backend": "pyav",
                    # Of both published checkpoints. The full stop becomes one token with the end of the answer.
                    "CoT_prompt": "Your task is {instruction}. To identify the key objects for your task. "
                    "Locate their bounding boxes in [x1,y1,x2,y2] format.",
                    "store": str(root / "store"),
                    **data,
                }
            },
        },
    )


@pytest.fixture
def check(demonstrations, tmp_path, monkeypatch):
    """Run the trainer's own `main()` in contract mode and return contract.json."""
    monkeypatch.syspath_prepend(write_fake_packages(tmp_path / "packages"))
    for name in ("DeepSpeedEngineWrapper", "DeepSpeedOptimizerWrapper", "DummyOptim", "DummyScheduler"):
        monkeypatch.setattr(accelerate.accelerator, name, getattr(accelerate_deepspeed, name), raising=False)
    monkeypatch.setattr(transformers.integrations, "HfDeepSpeedConfig", accelerate_deepspeed.HfDeepSpeedConfig)
    for name, value in LAUNCH_ENV.items():
        monkeypatch.setenv(name, value)
    pretend_pretrained(monkeypatch.setattr)

    def run(root: Path = demonstrations, changes: tuple[str, ...] = (), **data):
        cfg = OmegaConf.merge(_training_config(root, **data), OmegaConf.from_dotlist(list(changes)))
        cfg.output_dir = str(tmp_path / "run")
        Path(cfg.output_dir).mkdir(exist_ok=True)  # where the launcher has put the config
        try:
            training.main(cfg, contract=True)
        finally:
            if torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            AcceleratorState._reset_state(reset_partial_state=True)
        return json.loads((tmp_path / "run/contract.json").read_text())

    yield run
    for name in [name for name in sys.modules if name.split(".")[0] in ("deepspeed", "wandb")]:
        del sys.modules[name]


def test_the_contract_runs_real_steps_through_main(check, tmp_path):
    record = check(num_workers=2)
    assert record["passed"] and record["failures"] == []
    assert record["weights"] == {"checkpoint": None}
    assert record["samples"]["frames"] == 120 and record["samples"]["samples_per_epoch"] == [120, 120]
    steps = record["steps"]
    assert (steps["batches"], steps["updates"], steps["learning_rate_steps"]) == (3, 3, 3)
    assert len(steps["answers"]) == 12 and len({len(json.loads(a["answer"])) for a in steps["answers"]}) == 2
    assert all(json.loads(a["answer"]) and 0 < a["supervised_tokens"] < a["tokens"] / 2 for a in steps["answers"])
    assert steps["parameters"]["frozen"] and steps["parameters"]["with_gradient"]
    for once, twice in record["losses"]["gradient_norms"].values():
        assert twice == pytest.approx(2 * once)
    assert list(record["losses"]["gradient_norms"]) == ["vla", "visual_prompt"]
    assert record["statistics"] == {"examples": 32}
    served = record["served_actions"]
    assert (served["trained"], served["served"]) == ([16], 16) and served["loss"] > 0
    assert record["padding"]["examples"] == {"planner_demos": 8}
    assert record["padding"]["deltas_where_the_last_motion_is_not_zero"] == 8
    assert "starVLA/training/train_starvla_visual_prompt.py" in record["sources"]
    # No tracker, probe or checkpoint: training writes those itself.
    assert {p.name for p in (tmp_path / "run").iterdir()} == {"contract.json", "dataset_statistics.json"}


def _update_after_every_loss(monkeypatch):
    monkeypatch.setattr(VisualPromptTrainer, "_backward", lambda self, loss, last: self.accelerator.backward(loss))


def _update_before_the_last_loss(monkeypatch):
    backward = VisualPromptTrainer._backward
    monkeypatch.setattr(VisualPromptTrainer, "_backward", lambda self, loss, last: backward(self, loss, last=not last))


def _overflow(monkeypatch):
    def step(engine):
        engine.global_steps += engine.boundary
        engine.skipped_steps += engine.boundary

    monkeypatch.setattr(ZeroEngine, "step", step)


def _keep_the_workers(monkeypatch):
    loader = starVLA.dataloader.DataLoader
    monkeypatch.setattr(
        starVLA.dataloader, "DataLoader", lambda *args, **kw: loader(*args, **{**kw, "persistent_workers": True})
    )


def _ignore_the_epoch(monkeypatch):
    from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset

    monkeypatch.setattr(LeRobotMixtureDataset, "set_epoch", lambda self, epoch: setattr(self, "epoch", 0))


def _leave_the_dataset(monkeypatch):
    from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset

    sample = LeRobotMixtureDataset.sample_step
    monkeypatch.setattr(LeRobotMixtureDataset, "sample_step", lambda self, i: (*sample(self, i)[:2], 40))


def _supervise_the_whole_prompt(monkeypatch):
    monkeypatch.setattr(training, "answer_labels", lambda ids, mask, answers, tokenizer: ids.clone())


def _supervise_the_padding(monkeypatch):
    def labels(ids, mask, answers, tokenizer):
        return torch.where(mask == 0, ids, answer_labels(ids, mask, answers, tokenizer))

    monkeypatch.setattr(training, "answer_labels", labels)


def _repeat_the_last_motion(monkeypatch):
    from starVLA.dataloader import visual_prompt_datasets as data

    def chunk(actions, step, length):
        return actions[np.minimum(np.arange(step, step + length), len(actions) - 1)]

    monkeypatch.setattr(data, "action_chunk", chunk)


def _start_the_chunk_one_step_late(monkeypatch):
    from starVLA.dataloader import visual_prompt_datasets as data

    chunk = data.action_chunk
    monkeypatch.setattr(data, "action_chunk", lambda actions, step, length: chunk(actions, step + 1, length))


def _change_the_prompt_loss(monkeypatch, change):
    loss = VisualPromptTrainer._vp_forward_loss
    monkeypatch.setattr(VisualPromptTrainer, "_vp_forward_loss", lambda self, samples: change(self, loss(self, samples)))


def _drop_the_prompt_weight(monkeypatch):
    _change_the_prompt_loss(monkeypatch, lambda trainer, loss: loss / trainer.loss_weights["visual_prompt"])


def _detach_the_prompt_loss(monkeypatch):
    _change_the_prompt_loss(monkeypatch, lambda trainer, loss: loss * 0 + loss.detach())


def _break_the_prompt_loss(monkeypatch):
    _change_the_prompt_loss(monkeypatch, lambda trainer, loss: loss * float("nan"))


def _freeze_nothing(monkeypatch):
    monkeypatch.setattr(TrainerUtils, "freeze_backbones", staticmethod(lambda model, freeze_modules: model))


def _advance_the_schedule_twice(monkeypatch):
    step = VisualPromptTrainer._train_step

    def train_step(self, batch):
        self.lr_scheduler.step()
        return step(self, batch)

    monkeypatch.setattr(VisualPromptTrainer, "_train_step", train_step)


def _schedule_another_optimizer(monkeypatch):
    def setup(model, cfg):
        return setup_optimizer_and_scheduler(model, cfg)[0], setup_optimizer_and_scheduler(model, cfg)[1]

    monkeypatch.setattr(training, "setup_optimizer_and_scheduler", setup)


def _serve_half_a_chunk(monkeypatch):
    predict = Qwenvl_OFT.predict_action
    monkeypatch.setattr(
        Qwenvl_OFT,
        "predict_action",
        lambda self, examples: {"normalized_actions": predict(self, examples)["normalized_actions"][:, :8]},
    )


def _train_on_reversed_actions(monkeypatch):
    forward = Qwenvl_OFT.forward

    def reverse(self, examples):
        return forward(self, [{**s, "action": s["action"][:, ::-1]} for s in examples])

    monkeypatch.setattr(Qwenvl_OFT, "forward", reverse)


def _save_other_statistics(monkeypatch):
    from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset

    save = LeRobotMixtureDataset.save_dataset_statistics

    def doubled(self, path):
        save(self, path)
        statistics = json.loads(path.read_text())
        action = statistics["oxe_bridge"]["action"]
        action.update({key: [2 * value for value in action[key]] for key in ("q01", "q99")})
        path.write_text(json.dumps(statistics))

    monkeypatch.setattr(LeRobotMixtureDataset, "save_dataset_statistics", doubled)


@pytest.mark.parametrize(
    ("defect", "workers", "message"),
    [
        (_update_after_every_loss, 0, "Batch 1: the optimizer made 2 updates instead of 1"),
        (_update_before_the_last_loss, 0, r"Batch 1: gradients of .* arrived after the update"),
        (_overflow, 0, r"Batch 1: the optimizer made 0 updates instead of 1 \(1 skipped so far\)"),
        (_keep_the_workers, 1, "The second epoch repeats the 120 samples of the first"),
        (_ignore_the_epoch, 0, "The second epoch repeats the 120 samples of the first"),
        (_leave_the_dataset, 0, "240 samples lie outside the dataset"),
        (_supervise_the_whole_prompt, 0, r"The supervised tokens spell '.*Your task is.*, which is not the declared"),
        (_supervise_the_padding, 0, r"The supervised tokens spell '<pad>.*, which is not the declared answer"),
        (_repeat_the_last_motion, 0, r"rows past its end need \[-1\.0.*, but they hold \[1\.0"),
        (_start_the_chunk_one_step_late, 0, r"value 0 of the action was recorded as .*, but the policy client makes"),
        (_drop_the_prompt_weight, 0, "Twice the weight of the visual_prompt loss gives 1 times its gradient"),
        (_detach_the_prompt_loss, 0, "The visual_prompt loss has weight 0.1 but changes no gradient"),
        (
            _freeze_nothing,
            0,
            r"frozen parameters get a gradient: \['qwen_vl_interface.model.model.language_model.layers.0",
        ),
        (_break_the_prompt_loss, 0, "Batch 1: gradients are not finite"),
        (_advance_the_schedule_twice, 0, "2 learning-rate steps for 1 updates"),
        (_schedule_another_optimizer, 0, "the optimizer uses learning rates"),
        (_serve_half_a_chunk, 0, r"chunks of \[16\] actions, but the policy serves 8"),
        (_train_on_reversed_actions, 0, r"The action loss is .*, but the served actions are .* from the targets"),
        (_save_other_statistics, 0, r"value 0 of the action was recorded as .*, but the policy client makes"),
    ],
)
def test_the_contract_stops_a_defective_trainer(check, monkeypatch, tmp_path, defect, workers, message):
    defect(monkeypatch)
    with pytest.raises(ContractError, match=message):
        check(num_workers=workers)
    record = json.loads((tmp_path / "run/contract.json").read_text())
    assert not record["passed"] and any(re.search(message, failure) for failure in record["failures"])
    cfg = OmegaConf.create({"output_dir": str(tmp_path / "run")})
    with pytest.raises(ContractError, match="The training contract failed"):
        require_contract(cfg, record["config_sha256"])


def test_the_contract_stops_an_export_without_declared_padding(check, demonstrations, tmp_path):
    """Exports before 2026-12-23 had no flags. Their padding repeated the last motion, as with `absolute` for all."""
    shutil.copytree(demonstrations / "data", tmp_path / "data")
    shutil.copytree(demonstrations / "prompts", tmp_path / "prompts")
    path = tmp_path / "data/planner_demos/meta/modality.json"
    modality = json.loads(path.read_text())
    for flags in ({}, {"absolute": True}):
        for field in modality["action"].values():
            field.pop("absolute", None)
            field.update(flags)
        path.write_text(json.dumps(modality))
        with pytest.raises(ValueError, match=r"describes action\.x as .*, not .*'absolute': False"):
            check(tmp_path)
        assert not (tmp_path / "run/contract.json").exists()


def test_the_contract_needs_the_weights_of_the_declared_checkpoint(check, demonstrations, tmp_path, monkeypatch):
    path = tmp_path / "start.pt"
    weights = build_framework(_training_config(demonstrations)).state_dict()
    torch.save(weights, path)
    changes = (f"trainer.pretrained_checkpoint={path}",)
    assert check(changes=changes)["weights"] == {"checkpoint": str(path), "tensors": len(weights)}
    monkeypatch.setattr(TrainerUtils, "load_pretrained_backbones", staticmethod(lambda model, path: model))
    with pytest.raises(ContractError, match=r"tensors do not come from .*start\.pt: \['qwen_vl_interface"):
        check(changes=changes)


def test_the_contract_needs_a_prompt_for_a_weighted_prompt_loss(check, tmp_path):
    changes = ("datasets.vla_data.visual_prompt_dir=null",)
    with pytest.raises(ContractError, match="the first 3 batches have no visual prompt"):
        check(changes=changes)
    record = check(changes=(*changes, "trainer.loss_scale.visual_prompt=0", "trainer.loss_scale.vlm=0.1"))
    assert record["passed"] and list(record["losses"]["gradient_norms"]) == ["vla"]
    assert record["losses"]["weights_without_a_loss"] == ["vlm"]


def test_training_needs_a_passed_contract_for_its_config_and_code(tmp_path):
    cfg = OmegaConf.merge(_config(), {"output_dir": str(tmp_path)})
    with pytest.raises(ContractError, match=r"contract\.json does not exist"):
        training.main(cfg)
    path = tmp_path / "contract.json"
    record = {"passed": True, "failures": [], "config_sha256": config_digest(cfg), "sources": contract._sources()}
    assert "starVLA/training/contract.py" in record["sources"]
    path.write_text(json.dumps(record))
    require_contract(cfg, config_digest(cfg))
    cfg.trainer.max_train_steps += 1
    with pytest.raises(ContractError, match="belongs to another config"):
        training.main(cfg)
    cfg.trainer.max_train_steps -= 1
    record["sources"]["starVLA/training/contract.py"] = "0"
    path.write_text(json.dumps(record))
    with pytest.raises(ContractError, match=r"The code changed after .*: starVLA/training/contract\.py"):
        training.main(cfg)
    path.write_text(json.dumps({**record, "passed": False, "failures": ["two updates"]}))
    with pytest.raises(ContractError, match="The training contract failed: two updates"):
        training.main(cfg)


def _host(root: Path, *, contract_runs: bool = True) -> Machine:
    """A host with demonstrations, a cached base model and an `accelerate` that starts the real trainer on the CPU."""
    _export_demonstrations(root)
    write_fake_packages(root / "packages")
    accelerate = root / "accelerate"
    accelerate.write_text(
        f"#!{sys.executable}\nimport sys\nfrom test_trainer import run_as_accelerate\n"
        f"if __name__ == '__main__':\n    run_as_accelerate(sys.argv, contract_runs={contract_runs})\n"
    )
    accelerate.chmod(0o755)
    cached = root / "hf/hub/models--Qwen--Qwen3-VL-4B-Instruct"
    for name, text in (("refs/main", "abc"), ("snapshots/abc/config.json", "{}")):
        (cached / name).parent.mkdir(parents=True)
        (cached / name).write_text(text)
    return Machine(starvla_python=root / "python", store=root / "store", hf_home=root / "hf", runs_dir=root / "runs")


def _publish(root: Path) -> Path:
    """A checkpoint with random weights, and the config that it was trained with."""
    config, checkpoint = _training_config(root), root / "published/checkpoints/steps_1_pytorch_model.pt"
    checkpoint.parent.mkdir(parents=True)
    OmegaConf.save(config, root / "published/config.yaml")
    with pytest.MonkeyPatch.context() as patch:
        pretend_pretrained(patch.setattr)
        torch.manual_seed(3)
        torch.save(build_framework(config).state_dict(), checkpoint)
    return checkpoint


def _launch(machine: Machine, checkpoint: Path, name: str = "run", **settings) -> Path:
    """Run `vpvla finetune`, both processes included."""
    root = machine.runs_dir.parent
    data = {"data_mix": "vla_p", "data_root": root / "data", "vp_dir": root / "prompts"}
    size = {"batch_size": 30, "frozen_layers": 1, "max_steps": 5, "loader_workers": 1}
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PYTHONPATH", f"{root}/packages:{Path(__file__).parent}")
        for variable, value in LAUNCH_ENV.items():
            patch.setenv(variable, value)
        spec = TrainSpec(name=name, ckpt=checkpoint, **data, **size, **settings)
        return launch_finetune(spec, machine, allow_busy_gpu=True)


@pytest.fixture(scope="module")
def fine_tuned(tmp_path_factory):
    """The host and the run folder of a launch with its contract."""
    _require("av", "pandas", "pyarrow")
    root = tmp_path_factory.mktemp("checked")
    machine = _host(root)
    return machine, _launch(machine, _publish(root))


def test_a_launch_trains_exactly_as_without_its_contract(fine_tuned, tmp_path):
    """Five steps of 30 samples pass the end of the first epoch, so this also covers the second one."""
    _, checked = fine_tuned
    alone = _launch(_host(tmp_path, contract_runs=False), _publish(tmp_path))
    assert json.loads((checked / "contract.json").read_text())["passed"]
    assert not (alone / "contract.json").exists()

    # The first row holds the weights and random states at the start, and the last row the random states at the end.
    steps = (checked / "wandb/steps.jsonl").read_text()
    assert steps == (alone / "wandb/steps.jsonl").read_text()
    rows = [json.loads(line) for line in steps.splitlines()]
    assert [row.get("step") for row in rows] == [None, 1, 2, 3, 4, 5, None]
    assert len({row["action_dit_loss"] for row in rows[1:-1]}) == 5
    # The first 5 of 1000 warm-up steps to the learning rate of the checkpoint's config
    assert [row["learning_rate"] for row in rows[1:-1]] == pytest.approx([1e-5, 2e-5, 3e-5, 4e-5, 5e-5])
    for name in ("action_probes.jsonl", "dataset_statistics.json"):
        assert (checked / name).read_text() == (alone / name).read_text()
    first, second = (torch.load(run / "checkpoints/steps_5_pytorch_model.pt") for run in (checked, alone))
    assert first.keys() == second.keys()
    assert all(torch.equal(value, second[name]) for name, value in first.items())


def test_a_checkpoint_is_the_start_of_the_next_fine_tune(fine_tuned, tmp_path):
    machine, first = fine_tuned
    checkpoint, before = first / "checkpoints/steps_5_pytorch_model.pt", (first / "config.yaml").read_text()
    _export(tmp_path, seed="17", episodes=1)
    held_out = Validation(data_root=tmp_path / "data", vp_dir=tmp_path / "prompts")
    second = _launch(machine, checkpoint, "second", validation=held_out)
    weights = torch.load(checkpoint)
    contract = json.loads((second / "contract.json").read_text())
    assert contract["passed"] and contract["weights"] == {"checkpoint": str(checkpoint), "tensors": len(weights)}
    start = json.loads((second / "wandb/steps.jsonl").read_text().splitlines()[0])
    assert start["weights"] == _digest(weights)
    # Nothing else changes from one generation to the next.
    configs = [flat(OmegaConf.to_container(OmegaConf.load(run / "config.yaml"))) for run in (first, second)]
    changed = {name for name in configs[0] | configs[1] if configs[0].get(name) != configs[1].get(name)}
    names = {"run_id", "output_dir", "trainer.pretrained_checkpoint"}
    assert changed == names | {"trainer.validation_root", "trainer.validation_vp_dir"}
    assert (first / "config.yaml").read_text() == before
    # The probe on the validation data is measured before the first step and after the last, on the same examples.
    probes = [json.loads(line) for line in (second / "action_probes.jsonl").read_text().splitlines()]
    assert [probe["step"] for probe in probes] == [0, 5] and probes[0]["probe_sha256"] == probes[1]["probe_sha256"]
    assert probes[0]["validation_action_mse"] != probes[1]["validation_action_mse"]
    assert not any("validation_action_mse" in line for line in (first / "action_probes.jsonl").read_text().splitlines())


# Read by the Python of the policy server when it starts
SMALL_POLICY = """
import sys
if "vpvla.services.policy" in sys.orig_argv:
    import torch
    from test_trainer import pretend_pretrained
    pretend_pretrained(setattr)
    move = torch.nn.Module.to
    torch.nn.Module.to = lambda model, target: model if target == "cuda" else move(model, target)
"""


def test_a_checkpoint_is_evaluated(fine_tuned, tmp_path, monkeypatch):
    """`vpvla eval` with all its processes. The simulator, SAM and the VLM are the stand-ins of the end-to-end runs."""
    _, trained = fine_tuned
    checkpoint = trained / "checkpoints/steps_5_pytorch_model.pt"
    run = {"controller": {"kind": "VpVla", "ckpt": str(checkpoint)}, "tasks": [end_to_end.CARROT], "episode_steps": 3}
    monkeypatch.setitem(end_to_end.RUNS, "tuned", {**run, "layouts": end_to_end.layouts(28, 1)})
    (tmp_path / "sitecustomize.py").write_text(SMALL_POLICY)
    with end_to_end.temporary_folder() as temporary:
        lab = end_to_end.Lab(tmp_path / "lab", Path(temporary), follow_golden=False)
        folders = f"$PYTHONPATH:{tmp_path}:{Path(__file__).parent}"
        end_to_end.write_script(lab.root / "envs/starvla/python", f'PYTHONPATH={folders} exec {sys.executable} "$@"')
        with end_to_end.running(lab.start("tuned"), Path(temporary) / "tuned") as process:
            assert process.wait(end_to_end.TIMEOUT) == 0, lab._logs("tuned")
            lab._check_cleanup("tuned")
    manifest = json.loads((lab.root / "runs/tuned/run.json").read_text())
    base = OmegaConf.load(trained / "config.yaml").framework.qwenvl.base_vlm
    expected = {"policy": checkpoint, "policy_config": trained / "config.yaml", "policy_base": Path(base)}
    expected["policy_stats"] = trained / "dataset_statistics.json"
    assert {role: Path(manifest["inputs"][role]["path"]) for role in expected} == expected
    (record,) = map(json.loads, (lab.root / "runs/tuned/episodes.jsonl").read_text().splitlines())
    assert (record["steps"], record["model_calls"]["vla"]["calls"]) == (3, 3)
    # Motions of the trained policy, in the units of its demonstrations
    executed = np.fromfile(lab.root / f"traces/tuned/{end_to_end.CARROT.split('-')[0]}.0.f32", np.float32).reshape(3, 7)
    actions = ActionRange.load(trained / "dataset_statistics.json")
    assert executed[:, :3].any(axis=1).all()
    assert (executed[:, :3] >= actions.low[:3] - 1e-6).all() and (executed[:, :3] <= actions.high[:3] + 1e-6).all()


def test_a_launch_stops_when_the_contract_fails(tmp_path):
    accelerate = tmp_path / "accelerate"
    accelerate.write_text(f"#!{sys.executable}\nimport sys\nprint(sys.argv[-1])\nsys.exit('--contract' in sys.argv)\n")
    accelerate.chmod(0o755)
    for path in ("data/planner_demos/meta/info.json", "vp/planner_demos/x"):
        (tmp_path / path).parent.mkdir(parents=True)
        (tmp_path / path).touch()
    data = {"data_mix": "vla_p", "data_root": tmp_path / "data", "vp_dir": tmp_path / "vp"}
    spec = TrainSpec(name="ft", ckpt=write_checkpoint(tmp_path / "run"), **data)
    with pytest.raises(RuntimeError, match=r"contract exited with code 1, see .*/ft/contract\.log$"):
        launch_finetune(
            spec, Machine(starvla_python=tmp_path / "python", runs_dir=tmp_path / "runs"), allow_busy_gpu=True
        )
    assert (tmp_path / "runs/ft/contract.log").read_text() == "--contract\n"
    assert not (tmp_path / "runs/ft/train.log").exists()
