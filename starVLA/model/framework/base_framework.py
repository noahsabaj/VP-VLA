"""Base framework abstraction for pretrained loading."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import PretrainedConfig, PreTrainedModel

from starVLA.model.framework import build_framework

logger = logging.getLogger(__name__)


class baseframework(PreTrainedModel):
    def __init__(self) -> None:
        super().__init__(PretrainedConfig())

    @classmethod
    def from_pretrained(cls, checkpoint: Path, config: Path, base_vlm: Path):
        """The model of a config.yaml with the weights of a checkpoint. `base_vlm` gives the tokenizer and settings."""
        cfg = OmegaConf.load(config)
        cfg.framework.qwenvl.base_vlm = str(base_vlm)
        model = build_framework(cfg=cfg)

        state = torch.load(checkpoint, map_location="cpu", mmap=True)
        try:
            model.load_state_dict(state, strict=True)
        except RuntimeError:
            model_keys, ckpt_keys = set(model.state_dict()), set(state)
            if missing := model_keys - ckpt_keys:
                logger.warning(f"Missing keys in state_dict: {missing}")
            if unexpected := ckpt_keys - model_keys:
                logger.warning(f"Unexpected keys in state_dict: {unexpected}")
            raise
        return model
