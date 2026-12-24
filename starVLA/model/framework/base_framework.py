"""Base framework abstraction for pretrained loading."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
from omegaconf import OmegaConf
from transformers import PretrainedConfig, PreTrainedModel

from starVLA.model.framework import build_framework
from vpvla.policy_io import CONFIG_FILE, run_file

logger = logging.getLogger(__name__)


class baseframework(PreTrainedModel):
    def __init__(self) -> None:
        super().__init__(PretrainedConfig())

    @classmethod
    def from_pretrained(cls, checkpoint: Path):
        """The model of the config.yaml in the folder of a training run, with the weights of its checkpoint."""
        model = build_framework(cfg=OmegaConf.load(run_file(checkpoint, CONFIG_FILE)))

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
