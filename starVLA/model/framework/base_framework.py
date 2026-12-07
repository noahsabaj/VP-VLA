"""Base framework abstraction for pretrained loading and action unnormalization."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from omegaconf import OmegaConf
from transformers import PretrainedConfig, PreTrainedModel

from starVLA.model.framework import build_framework
from starVLA.model.tools import auto_get_trainable_modules, read_mode_config
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


class baseframework(PreTrainedModel):
    def __init__(self, hf_config=PretrainedConfig()) -> None:
        super().__init__(hf_config)

    @classmethod
    def from_pretrained(cls, pretrained_checkpoint: str, **kwargs):
        pretrained_checkpoint = Path(pretrained_checkpoint)
        model_config, norm_stats = read_mode_config(pretrained_checkpoint)
        cfg = OmegaConf.create(model_config)
        cfg.trainer.pretrained_checkpoint = None
        model = build_framework(cfg=cfg)
        model.norm_stats = norm_stats

        state = torch.load(pretrained_checkpoint, map_location="cpu")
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

    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        if unnorm_key is None:
            assert len(norm_stats) == 1, f"Multiple datasets in norm_stats; pass unnorm_key from {norm_stats.keys()}"
            unnorm_key = next(iter(norm_stats.keys()))
        assert unnorm_key in norm_stats, f"unnorm_key {unnorm_key!r} not in {norm_stats.keys()}"
        return unnorm_key

    @classmethod
    def get_action_stats(cls, unnorm_key=None, norm_stats=None):
        stats = cls.norm_stats if norm_stats is None else norm_stats
        return stats[cls._check_unnorm_key(stats, unnorm_key)]["action"]

    @property
    def trainable_module_keys(self, max_depth=1) -> List[str]:
        return auto_get_trainable_modules(self, max_depth=max_depth)

    @staticmethod
    def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["q01"], dtype=bool))
        high, low = np.array(action_norm_stats["q99"]), np.array(action_norm_stats["q01"])
        norm = np.clip(normalized_actions, -1, 1)
        norm[:, 6] = np.where(norm[:, 6] < 0.5, 0, 1)
        return np.where(mask, 0.5 * (norm + 1) * (high - low) + low, norm)
