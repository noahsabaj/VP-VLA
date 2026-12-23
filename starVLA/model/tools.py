"""Checkpoint config loading."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

from omegaconf import OmegaConf

logger = logging.getLogger(__name__)


def read_mode_config(pretrained_checkpoint):
    """Load `config.yaml` and `dataset_statistics.json` beside a `.pt` checkpoint."""
    if not os.path.isfile(pretrained_checkpoint):
        logger.error(f"Pretrained checkpoint `{pretrained_checkpoint}` does not exist.")
        raise FileNotFoundError(f"Pretrained checkpoint `{pretrained_checkpoint}` does not exist.")
    ckpt = Path(pretrained_checkpoint)
    assert ckpt.suffix == ".pt"
    run_dir = ckpt.parents[1]
    config_yaml, stats_json = run_dir / "config.yaml", run_dir / "dataset_statistics.json"
    assert config_yaml.exists(), f"Missing `config.yaml` for `{run_dir}`"
    assert stats_json.exists(), f"Missing `dataset_statistics.json` for `{run_dir}`"
    global_cfg = OmegaConf.to_container(OmegaConf.load(str(config_yaml)), resolve=True)
    norm_stats = json.loads(stats_json.read_text(encoding="utf-8"))
    return global_cfg, norm_stats
