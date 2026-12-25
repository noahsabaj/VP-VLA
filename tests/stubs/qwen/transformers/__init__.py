"""The parts of transformers that the policy, VLM and depth servers import, with tiny models that read the picture.

One token is one character, so the models see exactly the text that the services built.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from fakeworld import trace
from fakeworld.skill import GRASP_Z, moves, predict
from fakeworld.view import (
    CAMERA_P,
    CAMERA_R,
    HEIGHT,
    MODELS,
    TABLE_Z,
    WIDTH,
    describe,
    find_color,
    find_hand,
    middle,
    model_named_in,
    pixel_to_plane,
    share,
)

ACTION_TOKEN = "🔍"
HIDDEN = 28  # four numbers for each of the seven action values
NO_SEED = torch.initial_seed()
HEAD_RANGE = 1.25  # the action head reaches a little past the normalized range
WOBBLE = np.array([0.1, -0.2, 0.3])  # share of the largest turn in roll, pitch and yaw, with alternating sign


def _name(path):
    return json.loads((Path(path) / "config.json").read_text())["_name_or_path"]


class PretrainedConfig:
    pass


class PreTrainedModel(torch.nn.Module):
    def __init__(self, config):
        super().__init__()

    def to(self, target):  # there is no GPU, and float32 keeps the results the same on every CPU
        trace.record("to", target=str(target))
        return self


class BatchFeature(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        return self


class _Tokenizer:
    padding_side = "right"

    def __call__(self, text, add_special_tokens=True):
        assert not add_special_tokens
        return {"input_ids": [ord(c) for c in text]}


class AutoProcessor:
    @classmethod
    def from_pretrained(cls, path):
        self = cls()
        self.name, self.tokenizer = _name(path), _Tokenizer()
        return self

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, return_dict, return_tensors, padding=False
    ):
        conversations = messages if isinstance(messages[0], list) else [messages]
        assert tokenize and add_generation_prompt and return_dict and return_tensors == "pt"
        texts, images, counts = [], [], []
        for conversation in conversations:
            parts = [(turn["role"], part) for turn in conversation for part in turn["content"]]
            texts.append("\n".join(f"<{role}> {part['text']}" for role, part in parts if part["type"] == "text"))
            found = [np.asarray(part["image"]) for _, part in parts if part["type"] == "image"]
            images += found
            counts.append(len(found))
        length = max(map(len, texts))
        assert padding or len(texts) == 1
        pad = str.rjust if self.tokenizer.padding_side == "left" else str.ljust
        ids = torch.tensor([[ord(c) for c in pad(text, length, "\0")] for text in texts])
        batch = BatchFeature(input_ids=ids, attention_mask=(ids > 0).long(), image_counts=torch.tensor(counts))
        if images:
            batch["pixel_values"] = torch.from_numpy(np.stack(images)).float()
        return batch

    def batch_decode(self, ids, skip_special_tokens, clean_up_tokenization_spaces):
        return ["".join(chr(i) for i in row if i > 0) for row in ids.tolist()]


class _Layer(torch.nn.Module):
    def forward(self, hidden):
        return hidden


class Qwen3VLForConditionalGeneration(torch.nn.Module):
    device = "cpu"

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(text_config=SimpleNamespace(hidden_size=HIDDEN), vision_config=SimpleNamespace())
        self.layers = torch.nn.ModuleList([_Layer()])
        self.scale, self.shift = (torch.nn.Parameter(torch.zeros(1)) for _ in range(2))  # until a checkpoint is loaded
        self.register_buffer("label", torch.zeros(32, dtype=torch.uint8))

    @classmethod
    def from_pretrained(cls, path, *, attn_implementation, device_map=None, torch_dtype=None, dtype=None):
        trace.record_load(model=_name(path), attention=attn_implementation, dtype=str(torch_dtype or dtype))
        return cls()

    def _samples(self, input_ids, image_counts, pixel_values=None, **_options):
        images = np.empty((0, 1, 1, 3), np.uint8) if pixel_values is None else pixel_values.byte().numpy()
        texts = ["".join(chr(i) for i in ids if i > 0) for ids in input_ids.tolist()]
        trace.record_batch(texts)
        ends = np.cumsum(image_counts.tolist())
        return [
            (text, list(images[end - count : end]))
            for text, end, count in zip(texts, ends, image_counts.tolist(), strict=True)
        ]

    def forward(self, input_ids, *, use_cache, logits_to_keep, output_hidden_states, return_dict, **inputs):
        assert output_hidden_states and return_dict and not use_cache and logits_to_keep == 1
        hidden = torch.zeros(*input_ids.shape, HIDDEN)
        for row, (text, images) in enumerate(self._samples(input_ids, **inputs)):
            weights = bytes(self.label.tolist()).rstrip(b"\0").decode()
            attention = self.config._attn_implementation if hasattr(self.config, "_attn_implementation") else None
            trace.record("prompt", text=text, images=len(images), weights=weights, attention=attention)
            slots = input_ids[row] == ord(ACTION_TOKEN)
            hidden[row, slots] = _encode(_see_and_act(images, int(slots.sum()), float(self.scale), float(self.shift)))
        for layer in self.layers:
            hidden = layer.forward(hidden)
        return SimpleNamespace(hidden_states=(hidden,))

    def generate(self, input_ids, *, max_new_tokens, do_sample=True, **inputs):
        assert (input_ids[:, -1] > 0).all(), "a prompt that ends in padding cannot be continued"
        answers = []
        for text, images in self._samples(input_ids, **inputs):
            answers.append(_answer(text, images)[: 4 * max_new_tokens])
            seeded = {"seed": torch.initial_seed()} if not images else {"seeded": torch.initial_seed() != NO_SEED}
            seen = [describe(image) for image in images]
            trace.record("prompt", text=text, images=seen, sampled=do_sample, **(seeded if do_sample else {}))
        length = max(map(len, answers))
        new = torch.tensor([[ord(c) for c in answer.ljust(length, "\0")] for answer in answers])
        return torch.cat([input_ids, new], dim=1)


def _encode(actions):
    """Hidden states with mean 0 and a fixed variance, so that the layer norms of the real action head keep them."""
    angle = torch.arcsin(torch.tensor(np.array(actions) / HEAD_RANGE, dtype=torch.float32).clamp(-1, 1))
    return torch.cat([angle.sin(), angle.cos(), -angle.sin(), -angle.cos()], dim=1)


def _see_and_act(images, length, scale, shift):
    """Normalized actions of a policy that follows the crosshair and the box of the second picture."""
    picture, marked = images[0], images[-1].astype(float)
    size, hand = picture.shape[1::-1], find_hand(picture)
    r, g, b = marked[..., 0], marked[..., 1], marked[..., 2]
    green, red = share(g - np.maximum(r, b), 60, 200), share(r - np.maximum(g, b), 90, 200)
    if hand is None or green.sum() < 8:
        return [[shift] * 3 + [0.0] * 3 + [1.0]] * length
    x, y = middle(green)
    grasp, target = pixel_to_plane(x, y, size, GRASP_Z)[:2], None
    rows, columns = np.indices(red.shape)
    red *= share(np.maximum(abs(columns - x), abs(rows - y)), 4, 6)  # the crosshair has a red dot in its middle
    if red.sum() > 40:
        target = pixel_to_plane(*middle(red), size, TABLE_Z)[:2]
    actions = []
    for k, (step, closed) in enumerate(predict(*hand, grasp, target, length)):
        actions.append([*(step * scale + shift), *(WOBBLE * (-1) ** k), 0.0 if closed else 1.0])
    return actions


def _answer(text, images):
    if match := re.search(r"TASK DESCRIPTION:\n(.*?)\n\nDecompose", text, re.DOTALL):
        steps = [part for obj, target in moves(match[1]) for part in _subtasks(obj, target)]
        return json.dumps({"subtasks": steps})
    if match := re.search(r'^Instruction: "(.*)"$', text, re.MULTILINE):
        return _plan(match[1], images[0])
    current = re.search(r"CURRENT SUBTASK:\n(.*)\nNEXT SUBTASK: (.*)\n", text)
    subtask, upcoming = current[1], current[2]
    proceed = "GRIPPER STATE CHANGE DETECTED" in text and "None (this is" not in upcoming
    if proceed:
        subtask = upcoming
    obj, target = (moves(subtask) or [(subtask.removeprefix("pick up the "), None)])[0]
    decision = {"reasoning": "", "decision": "proceed" if proceed else "continue"}
    return json.dumps({**decision, "target_object": obj, "target_location": target})


def _subtasks(obj, target):
    return f"pick up the {obj}", f"place the {obj} on the {target}"


def _plan(instruction, image):
    steps = []
    for names in moves(instruction):
        points = [_point(image, name) for name in names]
        if None in points:
            return json.dumps({"feasible": False, "steps": []})
        obj, target = (name.split(" that is ")[0] for name in names)
        steps.append({"object": obj, "object_point": points[0], "target": target, "target_point": points[1]})
    return json.dumps({"feasible": bool(steps), "summary": instruction, "steps": steps})


def _point(image, name):
    model = model_named_in(name)
    masks = [] if model is None else find_color(image, MODELS[model][1])
    if not masks:
        return None
    middles = [middle(mask) for mask in masks]
    # Of two things that look the same, the one lower in the picture is closer to the camera.
    order = 1 if "closer to the camera" in name else -1 if "farther from the camera" in name else 0
    x, y = max(middles, key=lambda p: order * p[1])
    return [round(1000 * x / (image.shape[1] - 1)), round(1000 * y / (image.shape[0] - 1))]


class _Pixels(torch.Tensor):
    def to(self, device):
        return self.as_subclass(torch.Tensor)


class AutoImageProcessor:
    @classmethod
    def from_pretrained(cls, folder):
        assert (Path(folder) / "config.json").is_file()
        return cls()

    def __call__(self, images, return_tensors):
        assert return_tensors == "pt"
        return {"pixel_values": torch.from_numpy(np.array(images)[None]).float().as_subclass(_Pixels)}


class AutoModelForDepthEstimation(PreTrainedModel):
    @classmethod
    def from_pretrained(cls, folder):
        trace.record_load(model="/".join(Path(folder).parts[-3:]))
        return cls(PretrainedConfig())

    def forward(self, pixel_values):
        """Depth of every pixel at half size, up to an unknown scale and shift, from the height of the named things."""
        trace.record("prompt", text="", images=len(pixel_values))
        image = pixel_values[0].byte().numpy()
        height = np.full(image.shape[:2], TABLE_Z)
        for size, color in MODELS.values():
            for mask in find_color(image, color):
                height[mask] = TABLE_Z + size[2]
        v, u = np.mgrid[: image.shape[0], : image.shape[1]]
        offset = pixel_to_plane(u[..., None], v[..., None], (WIDTH, HEIGHT), height[..., None]) - CAMERA_P
        depth = sum(offset[::2, ::2, k] * CAMERA_R[k, 2] for k in range(3))
        return SimpleNamespace(predicted_depth=torch.tensor(depth[None] * 0.4 + 0.1).float())
