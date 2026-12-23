# Copyright 2025 starVLA community. All rights reserved.
# Licensed under the MIT License, Version 1.0 (the "License");
# Implemented by [Jinhui YE / HKUST University] in [2025].

"""Qwen3-VL wrapper: chat-template preprocessing and a CausalLM-like forward."""

import torch
import torch.nn as nn
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration


class _QWen3_VL_Interface(nn.Module):
    """Lightweight wrapper around Qwen3-VL (https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct)."""

    def __init__(self, config):
        super().__init__()

        qwenvl_config = config.framework.get("qwenvl", {})
        model_id = qwenvl_config.get("base_vlm", "Qwen/Qwen3-VL-4B-Instruct")

        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            attn_implementation="flash_attention_2",
            dtype=torch.bfloat16,
        )
        processor = AutoProcessor.from_pretrained(model_id)
        processor.tokenizer.padding_side = "left"

        self.model = model
        self.processor = processor
        self.config = config

        # The framework reads hidden_size from the top-level config.
        self.model.config.hidden_size = self.model.config.text_config.hidden_size

    def forward(self, **kwargs):
        """Forward pass delegating to the underlying Qwen3-VL backbone."""
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(**kwargs)

    def build_qwenvl_inputs(self, images, instructions):
        """Build left-padded model inputs in the Qwen3-VL Instruct chat format, one user message per sample."""
        messages = []
        assert len(images) == len(instructions), "Images and instructions must have the same length"
        for imgs, instruction in zip(images, instructions, strict=True):
            prompt = instruction
            if "CoT_prompt" in self.config.datasets.vla_data:
                prompt = self.config.datasets.vla_data.get("CoT_prompt", "").replace("{instruction}", instruction)
            content = [{"type": "image", "image": img} for img in imgs]
            messages.append([{"role": "user", "content": [*content, {"type": "text", "text": prompt}]}])

        batch_inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        return batch_inputs.to(self.model.device)
