"""Fixed Qwen-OFT action probes. Reuse the training transform for held-out robot demonstrations."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy

import numpy as np


def validation_batch(cfg, train):
    """Sample once, without advancing the training stream or replacing training statistics."""
    if not (root := cfg.trainer.get("validation_root")):
        return None
    from starVLA.dataloader.visual_prompt_datasets import get_vla_dataset

    data_cfg = deepcopy(cfg.datasets.vla_data)
    data_cfg.data_root_dir, data_cfg.visual_prompt_dir = root, cfg.trainer.validation_vp_dir
    val = get_vla_dataset(data_cfg, train.chunk_len, mode="validation")
    val.action_range = train.action_range
    return [val[i] for i in range(min(len(val), data_cfg.per_device_batch_size))]


def probe_digest(examples: list[dict]) -> str:
    """Identify the actual normalized targets, prompted views and text, including order."""
    digest = hashlib.sha256()
    for ex in examples:
        digest.update(json.dumps(ex["lang"]).encode())
        for obj in [*ex["image"], ex["action"]]:
            array = np.asarray(obj)
            digest.update(str((array.shape, array.dtype.str)).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def action_errors(predictions: np.ndarray, examples: list[dict]) -> dict:
    """Compare whole chunks, as QwenOFT.forward does. Never broadcast time or action axes."""
    pred = np.asarray(predictions, dtype=np.float64)
    target = np.asarray([ex["action"] for ex in examples], dtype=np.float64)
    if (
        target.ndim != 3
        or not target.size
        or pred.shape != target.shape
        or not (np.isfinite(pred).all() and np.isfinite(target).all())
    ):
        raise ValueError(f"Invalid action predictions {pred.shape} for targets {target.shape}")
    error = pred - target
    return {
        "action_mse": float(np.mean(error**2)),
        "action_mae": float(np.mean(np.abs(error))),
        "examples": len(examples),
    }
