"""Model introspection, framework registry, and checkpoint config loading."""

from __future__ import annotations

import json
import os
from pathlib import Path

from omegaconf import OmegaConf

from starVLA.training.trainer_utils import initialize_overwatch

overwatch = initialize_overwatch(__name__)


def is_module_trainable(module) -> bool:
    params = list(module.parameters(recurse=False))
    return all(p.requires_grad for p in params) if params else True


def auto_get_trainable_modules(module, prefix: str = "", max_depth: int | None = None) -> list[str]:
    children = list(module.named_children())
    if (max_depth is not None and max_depth <= 0) or not children:
        return [prefix] if prefix and is_module_trainable(module) else []

    child_keys: list[str] = []
    all_trainable = True
    for name, child in children:
        full = f"{prefix}.{name}" if prefix else name
        keys = auto_get_trainable_modules(child, full, None if max_depth is None else max_depth - 1)
        if not keys:
            if is_module_trainable(child):
                keys = [full]
            else:
                all_trainable = False
        elif len(keys) > 1:
            all_trainable = False
        child_keys.extend(keys)

    if is_module_trainable(module) and all_trainable and child_keys:
        return [prefix] if prefix else child_keys
    return child_keys


class Registry:
    def __init__(self, name: str):
        self.name = name
        self._registry = {}

    def register(self, key: str):
        def decorator(cls):
            self._registry[key] = cls
            return cls

        return decorator

    def __getitem__(self, key):
        return self._registry[key]

    def list(self):
        return dict(self._registry)


FRAMEWORK_REGISTRY = Registry("frameworks")


def read_mode_config(pretrained_checkpoint):
    """Load `config.yaml` and `dataset_statistics.json` beside a `.pt` checkpoint."""
    if not os.path.isfile(pretrained_checkpoint):
        overwatch.error(f"Pretrained checkpoint `{pretrained_checkpoint}` does not exist.")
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
