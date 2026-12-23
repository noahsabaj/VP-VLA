"""Base framework abstraction for pretrained loading."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import PretrainedConfig, PreTrainedModel

from starVLA.model.framework import build_framework
from starVLA.model.tools import read_mode_config

logger = logging.getLogger(__name__)


class baseframework(PreTrainedModel):
    def __init__(self) -> None:
        super().__init__(PretrainedConfig())

    @classmethod
    def from_pretrained(cls, pretrained_checkpoint: str, **kwargs):
        pretrained_checkpoint = Path(pretrained_checkpoint)
        model_config, _ = read_mode_config(pretrained_checkpoint)
        cfg = OmegaConf.create(model_config)
        cfg.trainer.pretrained_checkpoint = None
        model = build_framework(cfg=cfg)

        state = torch.load(pretrained_checkpoint, map_location="cpu", mmap=True)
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
