"""
CPU smoke test for the QwenOFT framework.

The real Qwen3-VL backbone is swapped for a tiny stub (character-level tokenizer + one embedding layer),
so this runs in seconds without GPUs, network access or pretrained weights. What it covers is the framework
glue around the VLM: prompt construction with action tokens, action-token gathering under left padding,
the L1 regression head, and the dtype/shape contract of `predict_action`.
"""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from PIL import Image
from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

import starVLA.model.framework.QwenOFT as qwen_oft
from starVLA.model.framework import build_framework
from starVLA.model.modules.vlm.QWen3 import _QWen3_VL_Interface

REPO_ROOT = Path(__file__).resolve().parents[1]
HIDDEN_SIZE = 32
ACTION_DIM = 7
FUTURE_WINDOW = 7
CHUNK_LEN = 1 + FUTURE_WINDOW
VOCAB_SIZE = 256
ACTION_TOKEN = "🔍"
ACTION_TOKEN_ID = VOCAB_SIZE - 1
PAD_TOKEN_ID = 0


class _StubTokenizer:
    """Character-level tokenizer; the action token gets its own id."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [self.encode_char(c) for c in text]}

    @staticmethod
    def encode_char(c):
        if c == ACTION_TOKEN:
            return ACTION_TOKEN_ID
        return 1 + ord(c) % (VOCAB_SIZE - 2)


class _StubBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=HIDDEN_SIZE)
        self.embed = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        self.image_proj = nn.Linear(3, HIDDEN_SIZE)
        self.layer = nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE)


class _StubVLInterface(nn.Module):
    """Mimics the parts of `_QWen3_VL_Interface` that QwenOFT relies on."""

    def __init__(self):
        super().__init__()
        self.model = _StubBackbone()
        self.processor = SimpleNamespace(tokenizer=_StubTokenizer())

    def build_qwenvl_inputs(self, images, instructions, **kwargs):
        assert len(images) == len(instructions)
        token_lists = [self.processor.tokenizer(text)["input_ids"] for text in instructions]
        max_len = max(len(ids) for ids in token_lists)
        # left padding, same as the real processor
        input_ids = torch.full((len(token_lists), max_len), PAD_TOKEN_ID, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        for i, ids in enumerate(token_lists):
            input_ids[i, max_len - len(ids) :] = torch.tensor(ids)
            attention_mask[i, max_len - len(ids) :] = 1

        # mean RGB of each sample, with a weight for the place of each view, so the images condition the output
        pixel_values = []
        for views in images:
            assert all(isinstance(img, Image.Image) for img in views)
            means = [(i + 1) * np.asarray(img, dtype=np.float32).mean((0, 1)) / 255.0 for i, img in enumerate(views)]
            pixel_values.append(np.mean(means, axis=0))
        pixel_values = torch.tensor(np.stack(pixel_values))

        weight = self.model.embed.weight
        return {
            "input_ids": input_ids.to(weight.device),
            "attention_mask": attention_mask.to(weight.device),
            "pixel_values": pixel_values.to(weight.device, weight.dtype),
        }

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, **kwargs):
        self.options = kwargs
        h0 = self.model.embed(input_ids) + self.model.image_proj(pixel_values).unsqueeze(1)
        h1 = torch.tanh(self.model.layer(h0)) * attention_mask.unsqueeze(-1).to(h0.dtype)
        return SimpleNamespace(hidden_states=(h0, h1))


def _make_config(future=FUTURE_WINDOW):
    return OmegaConf.create(
        {
            "framework": {
                "name": "QwenOFT",
                "qwenvl": {"base_vlm": "stub"},
                "action_model": {
                    "action_model_type": "MLP",
                    "action_dim": ACTION_DIM,
                    "future_action_window_size": future,
                },
            },
            "datasets": {"vla_data": {}},
        }
    )


def _make_examples(batch_size, num_views=2):
    rng = np.random.default_rng(0)
    langs = ["pick up the red block", "open the drawer", "put the spoon in the cup"]
    return [
        {
            # raw uint8 HWC arrays, as the websocket policy server hands them over
            "image": [rng.integers(0, 256, size=(224, 224, 3), dtype=np.uint8) for _ in range(num_views)],
            "lang": langs[i % len(langs)],
            "action": rng.uniform(-1, 1, size=(CHUNK_LEN, ACTION_DIM)).astype(np.float32),
        }
        for i in range(batch_size)
    ]


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(qwen_oft, "get_vlm_model", lambda config: _StubVLInterface())
    torch.manual_seed(0)
    return build_framework(_make_config()).eval()


def test_builds_qwenoft_with_stub_vlm(model):
    assert isinstance(model, qwen_oft.Qwenvl_OFT)
    assert model.action_token_id == ACTION_TOKEN_ID
    assert model.chunk_len == CHUNK_LEN


def test_the_loss_compares_the_actions_that_the_policy_serves(model):
    examples = _make_examples(3)
    for example in examples:
        example["image"] = [Image.fromarray(image) for image in example["image"]]  # as in training
    served = model.predict_action(examples=examples)["normalized_actions"]
    distance = np.abs(served - np.stack([example["action"] for example in examples])).mean()
    assert model(examples)["action_loss"].item() == pytest.approx(distance, rel=1e-5)


@pytest.mark.parametrize("batch_size", [1, 3])
# bfloat16 weights stand in for GPU autocast: numpy has no bfloat16, so predict_action must upcast before returning
@pytest.mark.parametrize("model_dtype", [torch.float32, torch.bfloat16])
def test_predict_action_dtype_and_shape(model, batch_size, model_dtype):
    model.to(model_dtype)

    output = model.predict_action(examples=_make_examples(batch_size))

    actions = output["normalized_actions"]
    assert isinstance(actions, np.ndarray)
    assert actions.dtype == np.float32
    assert actions.shape == (batch_size, CHUNK_LEN, ACTION_DIM)
    assert np.isfinite(actions).all()


def test_the_policy_never_resizes_a_view_itself(model):
    (example,) = _make_examples(1)
    example["image"][1] = example["image"][1][:-2]
    with pytest.raises(ValueError, match=r"must have \(224, 224\) pixels, got \(224, 222\)"):
        model.predict_action(examples=[example])


def test_forward_returns_finite_scalar_loss(model):
    model.train()
    examples = _make_examples(2)
    for example in examples:
        example["image"] = [Image.fromarray(img) for img in example["image"]]

    loss = model(examples)["action_loss"]

    assert model.qwen_vl_interface.options["logits_to_keep"] == 1
    assert model.qwen_vl_interface.options["use_cache"] is False
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert model.action_model.model.fc2.weight.grad is not None


@pytest.mark.parametrize(("future", "rows", "accepted"), [(7, 16, False), (7, 8, True)])
def test_forward_needs_one_target_per_predicted_action(monkeypatch, future, rows, accepted):
    monkeypatch.setattr(qwen_oft, "get_vlm_model", lambda config: _StubVLInterface())
    model = build_framework(_make_config(future))
    example = {"image": [Image.new("RGB", (8, 8))], "lang": "move", "action": np.zeros((rows, ACTION_DIM))}
    if accepted:
        assert torch.isfinite(model([example])["action_loss"])
    else:
        with pytest.raises(ValueError, match="predicts 8 actions, but the targets have 16"):
            model([example])


def test_checkpoint_keys_and_unknown_framework(model):
    assert {key.split(".")[0] for key in model.state_dict()} == {"qwen_vl_interface", "action_model"}
    layers = (
        "layer_norm1",
        "fc1",
        "layer_norm2",
        "fc2",
        *(f"mlp_resnet_blocks.{i}.ffn.{j}" for i in (0, 1) for j in (0, 1)),
    )
    assert set(model.action_model.state_dict()) == {
        f"model.{name}.{kind}" for name in layers for kind in ("weight", "bias")
    }
    config = _make_config()
    config.framework.name = "Other"
    with pytest.raises(NotImplementedError, match="'Other'"):
        build_framework(config)


@pytest.mark.parametrize("frozen", [0, 2])
def test_action_loss_needs_no_logits_or_cache(frozen):
    """`QwenOFT.forward` skips the unused logits and cache. Hidden states and gradients must stay bit-identical."""
    torch.manual_seed(0)
    rope = {"rope_type": "default", "mrope_section": [4, 2, 2], "mrope_interleaved": True}
    config = Qwen3VLConfig(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": 1000,
            "rope_scaling": rope,
        },
        vision_config={
            "depth": 3,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_heads": 2,
            "out_hidden_size": 64,
            "patch_size": 16,
            "deepstack_visual_indexes": [0, 1, 2],
        },
        image_token_id=990,
        video_token_id=991,
        vision_start_token_id=992,
        vision_end_token_id=993,
    )
    vlm = Qwen3VLForConditionalGeneration(config).train()
    for layer in vlm.model.language_model.layers[:frozen]:
        layer.requires_grad_(False)
    ids = torch.randint(1, 900, (2, 40))
    ids[:, 8], ids[:, 9:25], ids[:, 25] = 992, 990, 993
    mask = torch.ones_like(ids)
    mask[0, :5] = 0
    inputs = {
        "input_ids": ids,
        "attention_mask": mask,
        "pixel_values": torch.randn(2 * 64, 3 * 2 * 16 * 16),
        "image_grid_thw": torch.tensor([[1, 8, 8]] * 2),
    }

    def run(**options):
        vlm.zero_grad(set_to_none=True)
        output = vlm(**inputs, output_hidden_states=True, return_dict=True, **options)
        output.hidden_states[-1][:, -8:].abs().mean().backward()
        return output, {name: p.grad.clone() for name, p in vlm.named_parameters() if p.grad is not None}

    full, full_grads = run()
    short, short_grads = run(use_cache=False, logits_to_keep=1)
    assert full.logits.shape[1] == 40 and short.logits.shape[1] == 1
    assert full.past_key_values is not None and short.past_key_values is None
    assert torch.equal(full.hidden_states[-1], short.hidden_states[-1])
    assert full_grads.keys() == short_grads.keys()
    assert all(torch.equal(grad, short_grads[name]) for name, grad in full_grads.items())


@pytest.mark.parametrize(("template", "text"), [(None, "move"), ("Task: {instruction}!", "Task: move!")])
def test_qwen3_inputs_hold_images_then_prompt(template, text):
    class Batch(dict):
        def to(self, device):
            return self

    calls = []
    vlm = _QWen3_VL_Interface.__new__(_QWen3_VL_Interface)
    nn.Module.__init__(vlm)
    vlm.config = OmegaConf.create({"datasets": {"vla_data": {"CoT_prompt": template} if template else {}}})
    vlm.model = SimpleNamespace(device="cpu")
    vlm.processor = SimpleNamespace(
        apply_chat_template=lambda messages, **options: calls.append((messages, options)) or Batch()
    )
    vlm.build_qwenvl_inputs(images=[["first", "second"]], instructions=["move"])
    messages, options = calls[0]
    content = [{"type": "image", "image": "first"}, {"type": "image", "image": "second"}, {"type": "text", "text": text}]
    assert messages == [[{"role": "user", "content": content}]]
    assert options["padding"] and options["add_generation_prompt"]


def test_importing_the_model_keeps_the_logging_setup():
    code = """
import logging
logging.basicConfig(level=logging.INFO)
handlers = logging.root.handlers[:]
loggers = [logging.getLogger(name) for name in ("asyncio", "vpvla.services.rpc")]
import starVLA.model.framework.base_framework
import starVLA.model.framework.QwenOFT
assert logging.root.handlers == handlers, logging.root.handlers
assert not any(logger.disabled for logger in loggers)
"""
    subprocess.run([sys.executable, "-c", code], check=True, cwd=REPO_ROOT)
