"""Qwen-OFT framework: continuous action chunk regression via action tokens in Qwen3-VL."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.action_model.MLP_ActionHeader import get_action_model
from starVLA.model.modules.vlm import get_vlm_model


def to_pil_preserve(images: Any, scale_float: bool = True) -> Any:
    """Convert nested HWC numpy arrays to PIL Images while preserving container structure."""
    if isinstance(images, list):
        return [to_pil_preserve(x, scale_float) for x in images]
    if isinstance(images, tuple):
        return tuple(to_pil_preserve(x, scale_float) for x in images)
    if isinstance(images, Image.Image):
        return images
    if isinstance(images, np.ndarray):
        if images.ndim != 3 or images.shape[2] not in (1, 3, 4):
            raise ValueError(f"Expected 3D HWC array with 1/3/4 channels, got shape={images.shape}")
        arr = images
        if np.issubdtype(arr.dtype, np.floating):
            if not scale_float:
                raise TypeError("Float array provided with scale_float=False")
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        elif arr.dtype != np.uint8:
            arr = arr.astype(np.uint8)
        if arr.shape[2] == 1:
            return Image.fromarray(arr[:, :, 0], mode="L")
        return Image.fromarray(arr, mode="RGB" if arr.shape[2] == 3 else "RGBA")
    raise TypeError(f"Unsupported element type: {type(images)}")


def resize_images(images, target_size=(224, 224)):
    if isinstance(images, Image.Image):
        return images.resize(target_size)
    if isinstance(images, list):
        return [resize_images(img, target_size) for img in images]
    raise ValueError("Unsupported image type or structure.")


class Qwenvl_OFT(baseframework):
    """Predict continuous future action chunks conditioned on visual-prompted images and language."""

    def __init__(self, config: Any = None, **kwargs) -> None:
        super().__init__()
        self.config = config
        self.qwen_vl_interface = get_vlm_model(config=self.config)
        config.framework.action_model.action_hidden_dim = self.qwen_vl_interface.model.config.hidden_size
        self.action_model = get_action_model(config=self.config)

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

        self.action_token = "🔍"
        self.action_token_id = self.qwen_vl_interface.processor.tokenizer("🔍", add_special_tokens=False)["input_ids"][0]
        self.l1_loss = nn.L1Loss()

    def _append_action_suffix(self, instructions: list[str]) -> list[str]:
        tokens = self.action_token * self.chunk_len
        suffix = f" Please predict the next {self.chunk_len} robot actions: <action>{tokens}<action>."
        return [inst + suffix for inst in instructions]

    def forward(self, examples: list[dict] | None = None, **kwargs) -> dict[str, torch.Tensor]:
        batch_images = [ex["image"] for ex in examples]
        instructions = self._append_action_suffix([ex["lang"] for ex in examples])
        actions = [ex["action"] for ex in examples]

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            qwenvl_outputs = self.qwen_vl_interface(
                **qwen_inputs,
                use_cache=False,
                logits_to_keep=1,
                output_attentions=False,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        with torch.autocast("cuda", dtype=torch.float32):
            queries = self._gather_action_token_embeddings(
                last_hidden, qwen_inputs.get("input_ids"), self.action_token_id
            )
            pred_actions = self.action_model.predict_action(queries)
            target = torch.tensor(np.array(actions), device=pred_actions.device, dtype=pred_actions.dtype)
            if target.shape[1] != self.chunk_len:
                raise ValueError(f"The model predicts {self.chunk_len} actions, but the targets have {target.shape[1]}")
            action_loss = self.l1_loss(pred_actions, target)

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(self, examples: list[dict] | None = None, **kwargs: str) -> dict[str, np.ndarray]:
        batch_images = [to_pil_preserve(ex["image"]) for ex in examples]
        instructions = self._append_action_suffix([ex["lang"] for ex in examples])

        img_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if img_size and any(getattr(im, "size", None) != tuple(img_size) for imgs in batch_images for im in imgs):
            batch_images = resize_images(batch_images, target_size=img_size)

        qwen_inputs = self.qwen_vl_interface.build_qwenvl_inputs(images=batch_images, instructions=instructions)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            try:
                qwenvl_outputs = self.qwen_vl_interface(
                    **qwen_inputs,
                    use_cache=False,
                    logits_to_keep=1,
                    output_attentions=False,
                    output_hidden_states=True,
                    return_dict=True,
                )
            except TypeError:
                qwenvl_outputs = self.qwen_vl_interface(
                    **qwen_inputs, use_cache=False, output_attentions=False, output_hidden_states=True, return_dict=True
                )
            last_hidden = qwenvl_outputs.hidden_states[-1]

        with torch.autocast("cuda", dtype=torch.float32):
            queries = self._gather_action_token_embeddings(
                last_hidden, qwen_inputs.get("input_ids"), self.action_token_id
            )
            pred_actions = self.action_model.predict_action(queries)

        return {"normalized_actions": pred_actions.detach().float().cpu().numpy()}

    def _gather_action_token_embeddings(
        self, last_hidden: torch.Tensor, input_ids: torch.Tensor, action_token_id=None
    ) -> torch.Tensor:
        if action_token_id is None:
            raise ValueError("action_token_id cannot be None")
        device = input_ids.device
        B, L, H = last_hidden.shape
        if isinstance(action_token_id, (list, tuple, set)):
            mask = torch.isin(input_ids, torch.tensor(list(action_token_id), device=device, dtype=input_ids.dtype))
        else:
            mask = input_ids == action_token_id

        counts = mask.sum(dim=1)
        if (counts < self.chunk_len).any():
            bad = (counts < self.chunk_len).nonzero(as_tuple=False).flatten().tolist()
            raise RuntimeError(
                f"Insufficient action tokens (< {self.chunk_len}) in samples {bad}: counts={counts.tolist()}"
            )

        idx = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        masked_pos = torch.where(mask, idx, torch.full_like(idx, -1))
        selected_pos = masked_pos.topk(k=self.chunk_len, dim=-1).values.sort(dim=-1).values
        return last_hidden.gather(dim=1, index=selected_pos.unsqueeze(-1).expand(-1, -1, H))
