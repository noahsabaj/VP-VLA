"""Training utilities: dotlist normalization, parameter groups, freezing, and checkpoint loading."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image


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


def _resolve_submodule(model, path: str):
    module = model
    for attr in path.split("."):
        module = getattr(module, attr)
    return module


def build_param_lr_groups(model, cfg):
    """Build optimizer parameter groups per module LR, excluding frozen modules."""
    lr_cfg = cfg.trainer.learning_rate
    base_lr = lr_cfg.get("base", 1e-4)
    freeze_modules = cfg.trainer.get("freeze_modules", "")
    freeze_patterns = [p.strip() for p in freeze_modules.split(",") if p.strip()] if isinstance(freeze_modules, str) else []

    frozen_params: set[int] = set()
    for path in freeze_patterns:
        try:
            frozen_params.update(id(p) for p in _resolve_submodule(model, path).parameters())
        except AttributeError:
            print(f"freeze module path does not exist: {path}")

    used_params: set[int] = set()
    param_groups = []
    for module_name, lr in lr_cfg.items():
        if module_name == "base":
            continue
        try:
            params = [p for p in _resolve_submodule(model, module_name).parameters() if id(p) not in frozen_params]
        except AttributeError:
            continue
        if params:
            param_groups.append({"params": params, "lr": lr, "name": module_name})
            used_params.update(id(p) for p in params)

    other_params = [p for p in model.parameters() if id(p) not in used_params and id(p) not in frozen_params]
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "name": "base"})
    return param_groups


def resize_images(images, target_size=(224, 224)):
    if isinstance(images, Image.Image):
        return images.resize(target_size)
    if isinstance(images, list):
        return [resize_images(img, target_size) for img in images]
    raise ValueError("Unsupported image type or structure.")


def is_main_process() -> bool:
    return int(os.environ.get("RANK", 0)) == 0


class TrainerUtils:
    @staticmethod
    def freeze_backbones(model, freeze_modules=""):
        frozen = []
        if isinstance(freeze_modules, str) and freeze_modules:
            for path in (p.strip() for p in freeze_modules.split(",") if p.strip()):
                try:
                    for param in _resolve_submodule(model, path).parameters():
                        param.requires_grad = False
                    frozen.append(path)
                except AttributeError:
                    print(f"module path does not exist, cannot freeze: {path}")
        if is_main_process():
            print(f"Frozen modules: {frozen}")
        return model

    @staticmethod
    def print_trainable_parameters(model):
        if dist.get_rank() != 0:
            return
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"# Parameters (in millions): {total / 1e6:.3f} Total, {trainable / 1e6:.3f} Trainable")
        return total, trainable

    @staticmethod
    def load_pretrained_backbones(model, checkpoint_path=None, reload_modules=None):
        if not checkpoint_path:
            return []
        if dist.get_rank() == 0:
            print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        if reload_modules:
            for path in (p.strip() for p in reload_modules.split(",") if p.strip()):
                try:
                    module = _resolve_submodule(model, path)
                except AttributeError:
                    print(f"cannot find module path: {path}")
                    continue
                prefix = path + "."
                sub = {k[len(prefix) :]: v for k, v in checkpoint.items() if k.startswith(prefix)}
                if sub:
                    module.load_state_dict(sub, strict=True)
                    if dist.get_rank() == 0:
                        print(f"Loaded parameters to module '{path}'")
                else:
                    print(f"parameters not found in checkpoint '{path}'")
        else:
            model.load_state_dict(checkpoint, strict=False)
            if dist.get_rank() == 0:
                print("Loaded <full_model> parameters")
        return model

    @staticmethod
    def setup_distributed_training(accelerator, *components):
        return accelerator.prepare(*components)

    @staticmethod
    def euclidean_distance(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
        return float(np.linalg.norm(predicted - ground_truth))

    @staticmethod
    def _reset_dataloader(dataloader, epoch_counter):
        epoch_counter += 1
        if hasattr(dataloader, "sampler") and callable(getattr(dataloader.sampler, "set_epoch", None)):
            dataloader.sampler.set_epoch(epoch_counter)
        return iter(dataloader), epoch_counter
