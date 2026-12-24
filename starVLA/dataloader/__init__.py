"""Dataloader factory for visual-prompted VLA training."""

from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader

from starVLA.training.trainer_utils.trainer_tools import is_main_process
from vpvla.policy_io import STATISTICS_FILE


def build_dataloader(cfg, chunk_len: int):
    from starVLA.dataloader.visual_prompt_datasets import collate_fn, get_vla_dataset

    data_cfg = cfg.datasets.vla_data
    try:
        num_workers = int(data_cfg.get("num_workers", 4))
    except (AttributeError, TypeError):
        num_workers = 4
    dataset = get_vla_dataset(data_cfg, chunk_len, seed=int(cfg.get("seed", 42)))
    dl = DataLoader(
        dataset,
        batch_size=data_cfg.per_device_batch_size,
        collate_fn=collate_fn,
        num_workers=num_workers,
        prefetch_factor=4 if num_workers > 0 else None,
        # accelerate calls dataset.set_epoch in this process before each pass. Only new workers see that epoch.
        persistent_workers=False,
        pin_memory=True,
    )
    if is_main_process():
        dataset.save_dataset_statistics(Path(cfg.output_dir) / STATISTICS_FILE)
    return dl
