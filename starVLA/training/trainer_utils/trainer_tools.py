"""Training utilities: dotlist normalization, parameter groups, freezing, and checkpoint loading."""

from __future__ import annotations

import torch
import torch.distributed as dist

IGNORE_INDEX = -100  # the label that the Hugging Face language-model loss skips


def normalize_dotlist_args(args):
    """Convert ['--x.y', 'val'] and ['--flag'] to ['x.y=val', 'flag=true']."""
    normalized, skip = [], False
    for i, arg in enumerate(args):
        if skip:
            skip = False
            continue
        if not arg.startswith("--"):
            continue
        key = arg.lstrip("-")
        if "=" in key:
            normalized.append(key)
        elif i + 1 < len(args) and not args[i + 1].startswith("--"):
            normalized.append(f"{key}={args[i + 1]}")
            skip = True
        else:
            normalized.append(f"{key}=true")
    return normalized


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def _module_paths(paths: str | None) -> list[str]:
    return [p.strip() for p in (paths or "").split(",") if p.strip()]


def _resolve_submodule(model, path: str):
    module = model
    for attr in path.split("."):
        module = getattr(module, attr, None)
        if module is None:
            raise ValueError(f"Module path {path!r} does not exist in {type(model).__name__}")
    return module


def build_param_lr_groups(model, cfg):
    """Build optimizer parameter groups per module LR, excluding frozen modules."""
    lr_cfg = cfg.trainer.learning_rate
    base_lr = lr_cfg.get("base", 1e-4)
    frozen_params: set[int] = set()
    for path in _module_paths(cfg.trainer.get("freeze_modules")):
        frozen_params.update(id(p) for p in _resolve_submodule(model, path).parameters())

    used_params: set[int] = set()
    param_groups = []
    for module_name, lr in lr_cfg.items():
        if module_name == "base":
            continue
        params = [p for p in _resolve_submodule(model, module_name).parameters() if id(p) not in frozen_params]
        if params:
            param_groups.append({"params": params, "lr": lr, "name": module_name})
            used_params.update(id(p) for p in params)

    other_params = [p for p in model.parameters() if id(p) not in used_params and id(p) not in frozen_params]
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "name": "base"})
    return param_groups


class TrainerUtils:
    @staticmethod
    def freeze_backbones(model, freeze_modules=""):
        frozen = _module_paths(freeze_modules)
        for path in frozen:
            for param in _resolve_submodule(model, path).parameters():
                param.requires_grad = False
        if is_main_process():
            print(f"Frozen modules: {frozen}")
        return model

    @staticmethod
    def print_trainable_parameters(model):
        if not is_main_process():
            return
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"# Parameters (in millions): {total / 1e6:.3f} Total, {trainable / 1e6:.3f} Trainable")

    @staticmethod
    def load_pretrained_backbones(model, checkpoint_path=None, reload_modules=None):
        """Load a whole checkpoint, or only the comma-separated `reload_modules`. Every named weight must exist."""
        if not checkpoint_path:
            return model
        if is_main_process():
            print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True)

        paths = _module_paths(reload_modules)
        for path in paths:
            module, prefix = _resolve_submodule(model, path), path + "."
            weights = {k[len(prefix) :]: v for k, v in checkpoint.items() if k.startswith(prefix)}
            if not weights:
                raise ValueError(f"Checkpoint {checkpoint_path} has no parameters for module {path!r}")
            module.load_state_dict(weights, strict=True)
        if not paths:
            model.load_state_dict(checkpoint, strict=True)
        if is_main_process():
            print(f"Loaded parameters: {', '.join(paths) or '<full_model>'}")
        return model
