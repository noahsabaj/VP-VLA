"""Dataloader factory for visual-prompted VLA training."""

from __future__ import annotations

from pathlib import Path

import torch.distributed as dist
from torch.utils.data import DataLoader


def build_dataloader(cfg, dataset_py: str = "visual_prompt_datasets_inline_vp"):
    from starVLA.dataloader.visual_prompt_datasets import (
        collate_fn,
        get_vla_dataset,
        get_vla_dataset_with_inline_vp,
    )

    loaders = {
        "visual_prompt_datasets": get_vla_dataset,
        "visual_prompt_datasets_inline_vp": get_vla_dataset_with_inline_vp,
    }
    if dataset_py not in loaders:
        raise NotImplementedError(f"Unsupported dataset_py={dataset_py!r}")
    data_cfg = cfg.datasets.vla_data
    try:
        num_workers = int(data_cfg.get("num_workers", 4))
    except (AttributeError, TypeError):
        num_workers = 4
    dataset = loaders[dataset_py](data_cfg=data_cfg)
    dl = DataLoader(
        dataset,
        batch_size=data_cfg.per_device_batch_size,
        collate_fn=collate_fn,
        num_workers=num_workers,
        prefetch_factor=4 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        pin_memory=True,
    )
    if dist.get_rank() == 0:
        dataset.save_dataset_statistics(Path(cfg.output_dir) / "dataset_statistics.json")
    return dl
