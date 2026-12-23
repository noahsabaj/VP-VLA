"""Fixed Qwen-OFT action probes. Reuse the training transform for held-out robot demonstrations."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path

import numpy as np


def layout_groups(dataset: Path) -> set[tuple[str, int]]:
    """Group all wordings, controllers and standard tasks sharing a layout seed and index."""
    meta = dataset / "meta"
    indexed: set[int] = set()
    groups = set()
    for line in (meta / "sources.jsonl").read_text().splitlines():
        source = json.loads(line)
        idx = source["episode_index"]
        match = re.fullmatch(r"[^/]+/(e?[0-9]+|None)/([0-9]+)", source["episode_key"])
        if match is None or idx in indexed:
            raise ValueError(f"Invalid or repeated episode identity in {meta}")
        indexed.add(idx)
        groups.add((match[1], int(match[2])))
    expected = [json.loads(line)["episode_index"] for line in (meta / "episodes.jsonl").read_text().splitlines()]
    if not indexed or indexed != set(expected) or len(expected) != len(indexed):
        raise ValueError(f"Missing or inconsistent source identities in {meta}")
    return groups


def validate_split(
    train_root: Path, val_root: Path, datasets: list[str], train_vp: Path | None = None, val_vp: Path | None = None
) -> None:
    """Reject layouts, and visual prompts when both roots are given, that training and validation share."""
    train = set().union(*(layout_groups(train_root / name) for name in datasets))
    val = set().union(*(layout_groups(val_root / name) for name in datasets))
    if train & val:
        raise ValueError(f"Training and validation share {len(train & val)} layout groups")
    if train_vp is None or val_vp is None:
        return
    for name in datasets:
        if not (val_vp / name).is_dir():
            raise FileNotFoundError(f"Missing validation prompts dir {val_vp / name}")
        if (val_vp / name).samefile(train_vp / name):
            raise ValueError("Use separate visual prompts for validation")


def _absolute_actions(metadata) -> dict[str, bool]:
    return {name: field.absolute for name, field in metadata.modalities.action.items()}


def validation_batch(cfg, train):
    """Sample once, without advancing the training stream or replacing training statistics."""
    root = cfg.trainer.get("validation_root")
    vp_dir = cfg.trainer.get("validation_vp_dir")
    if not root and not vp_dir:
        return None
    if not root or not vp_dir:
        raise ValueError("Supply validation_root and validation_vp_dir together")
    from starVLA.dataloader import action_indices
    from starVLA.dataloader.visual_prompt_datasets import get_vla_dataset

    data_cfg = deepcopy(cfg.datasets.vla_data)
    names = [ds.dataset_name for ds in train.datasets]
    validate_split(Path(data_cfg.data_root_dir), Path(root), names, Path(data_cfg.visual_prompt_dir), Path(vp_dir))
    data_cfg.data_root_dir, data_cfg.visual_prompt_dir = root, vp_dir
    val = get_vla_dataset(data_cfg, action_indices(cfg), mode="validation")
    if {ds.dataset_name for ds in val.datasets} != set(names):
        raise ValueError("Incomplete validation mixture")
    for ds in val.datasets:
        if _absolute_actions(ds.metadata) != _absolute_actions(train.merged_metadata[ds.tag]):
            raise ValueError(
                f"Validation set {ds.dataset_name} pads actions differently from training: "
                "the 'absolute' flags in meta/modality.json differ. Export both sets with the same version"
            )
        ds.set_transforms_metadata(train.merged_metadata[ds.tag])
        ds.transforms.eval()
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


def action_errors(predictions: np.ndarray, examples: list[dict], horizon: int) -> dict:
    """Compare whole chunks, as QwenOFT.forward does. Never broadcast time or action axes."""
    pred = np.asarray(predictions, dtype=np.float64)
    target = np.asarray([ex["action"] for ex in examples], dtype=np.float64)
    if target.ndim != 3 or target.shape[1] != horizon or not target.size:
        raise ValueError(f"Invalid action targets {target.shape} for horizon {horizon}")
    if pred.shape != target.shape or not (np.isfinite(pred).all() and np.isfinite(target).all()):
        raise ValueError(f"Invalid action predictions {pred.shape} for targets {target.shape}")
    error = pred - target
    return {
        "action_mse": float(np.mean(error**2)),
        "action_mae": float(np.mean(np.abs(error))),
        "examples": len(examples),
    }
