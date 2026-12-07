# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LeRobot v2.0 single-dataset and weighted-mixture dataset loaders for starVLA training."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import random
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch.distributed as dist
from PIL import Image
from pydantic import BaseModel
from torch.utils.data import Dataset
from tqdm import tqdm

from starVLA.dataloader.gr00t_lerobot.embodiment_tags import EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.schema import (
    DatasetMetadata,
    DatasetStatisticalValues,
    LeRobotModalityMetadata,
    LeRobotStateActionMetadata,
)
from starVLA.dataloader.gr00t_lerobot.transform import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_timestamps

LE_ROBOT_MODALITY_FILENAME = "meta/modality.json"
LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_STATS_FILENAME = "meta/stats_gr00t.json"
LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"
_STAT_KEYS = ("mean", "std", "max", "min", "q01", "q99")


def _is_main() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def calculate_dataset_statistics(parquet_paths: list[Path]) -> dict:
    """Calculate per-column statistics across a dataset's parquet episodes."""
    all_data = pd.concat(
        [pd.read_parquet(p) for p in tqdm(sorted(parquet_paths), desc="Collecting parquet files...")], axis=0
    )
    stats: dict[str, dict[str, list[float]]] = {}
    for col in all_data.columns:
        if "task_info" in col:
            continue
        try:
            arr = np.vstack([np.asarray(x, dtype=np.float32) for x in all_data[col]])
        except Exception as exc:
            print(f"Warning: Failed to process modality {col}: {exc}")
            continue
        stats[col] = {
            "mean": np.mean(arr, axis=0).tolist(),
            "std": np.std(arr, axis=0).tolist(),
            "min": np.min(arr, axis=0).tolist(),
            "max": np.max(arr, axis=0).tolist(),
            "q01": np.quantile(arr, 0.01, axis=0).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).tolist(),
        }
    return stats


def safe_hash(input_tuple) -> int:
    return int(hashlib.sha256(repr(input_tuple).encode("utf-8")).hexdigest(), 16) & ((1 << 128) - 1)


def combine_modality_stats(modality_stats: dict) -> dict:
    combined: dict[str, list[float]] = {k: [] for k in _STAT_KEYS}
    for subkey_stats in modality_stats.values():
        for k in _STAT_KEYS:
            val = getattr(subkey_stats, k)
            if isinstance(val, (list, tuple)):
                combined[k].extend(val)
            elif hasattr(val, "tolist"):
                combined[k].extend(val.tolist())
            else:
                combined[k].append(float(val))
    return combined


def generate_action_mask_for_used_keys(action_modalities: dict, used_action_keys_ordered) -> list[bool]:
    mask: list[bool] = []
    for subkey in used_action_keys_ordered:
        if subkey in action_modalities:
            cfg = action_modalities[subkey]
            dim = cfg.shape[0] if (hasattr(cfg, "shape") and len(cfg.shape) > 0) else 1
            mask.extend([("gripper" not in subkey.lower())] * dim)
    return mask


def get_used_modality_keys(modality_keys: dict) -> tuple[list[str], list[str]]:
    return (
        [k.replace("action.", "") for k in modality_keys.get("action", []) if k.startswith("action.")],
        [k.replace("state.", "") for k in modality_keys.get("state", []) if k.startswith("state.")],
    )


class ModalityConfig(BaseModel):
    delta_indices: list[int]
    modality_keys: list[str]


class LeRobotSingleDataset(Dataset):
    """Single LeRobot v2.0 dataset loader."""

    def __init__(
        self,
        dataset_path: Path | str,
        modality_configs: dict[str, ModalityConfig],
        embodiment_tag: str | EmbodimentTag,
        video_backend: str = "decord",
        video_backend_kwargs: dict | None = None,
        transforms: ComposedModalityTransform | None = None,
        delete_pause_frame: bool = False,
        data_cfg=None,
        **kwargs,
    ):
        self.dataset_path = Path(dataset_path)
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")
        self.data_cfg = data_cfg
        self.delete_pause_frame = delete_pause_frame
        self.modality_configs = modality_configs
        self.video_backend = video_backend
        self.video_backend_kwargs = video_backend_kwargs or {}
        self.transforms = transforms if transforms is not None else ComposedModalityTransform(transforms=[])
        self.dataset_name = self.dataset_path.name
        self.tag = embodiment_tag.value if isinstance(embodiment_tag, EmbodimentTag) else embodiment_tag

        self.lerobot_modality_meta = LeRobotModalityMetadata.model_validate(
            json.loads((self.dataset_path / LE_ROBOT_MODALITY_FILENAME).read_text())
        )
        self.lerobot_info_meta = json.loads((self.dataset_path / LE_ROBOT_INFO_FILENAME).read_text())
        self.data_path_pattern: str = self.lerobot_info_meta["data_path"]
        self.video_path_pattern: str = self.lerobot_info_meta["video_path"]
        self.chunk_size: int = self.lerobot_info_meta["chunks_size"]
        self.metadata = self._load_metadata(EmbodimentTag(self.tag))

        with open(self.dataset_path / LE_ROBOT_TASKS_FILENAME) as f:
            self.tasks = pd.DataFrame([json.loads(line) for line in f]).set_index("task_index")
        with open(self.dataset_path / LE_ROBOT_EPISODE_FILENAME) as f:
            episodes = [json.loads(line) for line in f]
        self.trajectory_ids = np.array([e["episode_index"] for e in episodes])
        self.trajectory_lengths = np.array([e["length"] for e in episodes])
        self._traj_id_to_idx = {int(tid): i for i, tid in enumerate(self.trajectory_ids)}

        self.modality_keys = {m: cfg.modality_keys for m, cfg in self.modality_configs.items()}
        self.delta_indices = {
            key: np.array(cfg.delta_indices) for cfg in self.modality_configs.values() for key in cfg.modality_keys
        }
        self.curr_traj_data: pd.DataFrame | None = None
        self.curr_traj_id: int | None = None
        self.all_steps = self._get_all_steps()
        self.set_transforms_metadata(self.metadata)
        self.set_epoch(0)
        self._check_integrity()
        print(f"Initialized dataset {self.dataset_name} with {embodiment_tag}")

    def _load_metadata(self, embodiment_tag: EmbodimentTag) -> DatasetMetadata:
        le_mod, le_info = self.lerobot_modality_meta, self.lerobot_info_meta
        mod_meta: dict[str, dict] = {}
        for modality in ("state", "action"):
            sa_meta: dict[str, LeRobotStateActionMetadata] = getattr(le_mod, modality)
            mod_meta[modality] = {
                subkey: {
                    "absolute": m.absolute,
                    "rotation_type": m.rotation_type,
                    "shape": [m.end - m.start],
                    "continuous": bool(np.issubdtype(np.dtype(m.dtype), np.floating)),
                }
                for subkey, m in sa_meta.items()
            }

        mod_meta["video"] = {}
        for new_key, vmeta in le_mod.video.items():
            orig_key = vmeta.original_key or new_key
            le_v = le_info["features"][orig_key]
            h, w = le_v["shape"][le_v["names"].index("height")], le_v["shape"][le_v["names"].index("width")]
            try:
                ch, fps = le_v["shape"][le_v["names"].index("channel")], le_v["video_info"]["video.fps"]
            except (ValueError, KeyError):
                ch, fps = le_v["info"]["video.channels"], le_v["info"]["video.fps"]
            mod_meta["video"][new_key] = {"resolution": [w, h], "channels": ch, "fps": fps}

        stats_path = self.dataset_path / LE_ROBOT_STATS_FILENAME
        le_stats = None
        if stats_path.exists():
            try:
                le_stats = json.loads(stats_path.read_text())
                for stat in le_stats.values():
                    DatasetStatisticalValues.model_validate(stat)
            except Exception as exc:
                print(f"Failed to load dataset statistics ({exc}), rebuilding...")
                le_stats = None

        if le_stats is None and _is_main():
            pfiles = [p for p in self.dataset_path.glob(LE_ROBOT_DATA_FILENAME) if "episode_033675.parquet" not in p.name]
            le_stats = calculate_dataset_statistics(pfiles)
            stats_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = stats_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(le_stats, indent=4))
            os.replace(tmp, stats_path)
        if dist.is_initialized():
            dist.barrier()
        if le_stats is None:
            le_stats = json.loads(stats_path.read_text())

        ds_stats: dict[str, dict] = {}
        for modality in ("state", "action"):
            ds_stats[modality] = {}
            for subkey in mod_meta[modality]:
                meta = le_mod.get_key_meta(f"{modality}.{subkey}")
                assert isinstance(meta, LeRobotStateActionMetadata)
                idx = np.arange(meta.start, meta.end)
                ds_stats[modality][subkey] = {
                    k: np.array(v)[idx].tolist() for k, v in le_stats[meta.original_key].items()
                }
        return DatasetMetadata(statistics=ds_stats, modalities=mod_meta, embodiment_tag=embodiment_tag)  # type: ignore

    def _get_all_steps(self) -> list[tuple[int, int]]:
        steps_path = self.dataset_path / "meta" / "steps_data_index.pkl"
        if steps_path.exists():
            try:
                with open(steps_path, "rb") as f:
                    return pickle.load(f)["steps"]
            except Exception as exc:
                print(f"Failed to load cached steps ({exc}), rebuilding.")

        if _is_main():
            all_steps: list[tuple[int, int]] = []
            has_lang = bool(self.modality_keys.get("language"))
            for tid, tlen in tqdm(
                zip(self.trajectory_ids, self.trajectory_lengths), total=len(self.trajectory_ids), desc="Indexing steps"
            ):
                try:
                    data = self.get_trajectory_data(int(tid))
                    if has_lang:
                        self.curr_traj_data, self.curr_traj_id = data, int(tid)
                        lang = self.get_language(int(tid), self.modality_keys["language"][0], 0)
                        if not lang or lang[0] == "":
                            continue
                except Exception as exc:
                    print(f"Skipping trajectory {tid}: {exc}")
                    continue
                all_steps.extend((tid, i) for i in range(int(tlen)))
            steps_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = steps_path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"steps": all_steps, "total_steps": len(all_steps)}, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, steps_path)
        if dist.is_initialized():
            dist.barrier()
        with open(steps_path, "rb") as f:
            return pickle.load(f)["steps"]

    def _check_integrity(self) -> None:
        for cfg in self.modality_configs.values():
            for key in cfg.modality_keys:
                if key not in ("lapa_action", "dream_actions"):
                    self.lerobot_modality_meta.get_key_meta(key)

    def set_transforms_metadata(self, metadata: DatasetMetadata) -> None:
        self.transforms.set_metadata(metadata)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.all_steps)

    def __str__(self) -> str:
        return f"{self.dataset_name} ({len(self)} steps)"

    def __getitem__(self, index: int) -> dict:
        tid, base_idx = self.all_steps[index]
        data = self.get_step_data(tid, base_idx)
        images = [Image.fromarray(data[k][0]).resize((224, 224)) for k in self.modality_keys["video"]]
        lang = data[self.modality_keys["language"][0]][0]
        action = np.concatenate([data[k] for k in self.modality_keys["action"]], axis=1)
        return dict(action=action, image=images, language=lang)

    def get_step_data(self, trajectory_id: int, base_index: int) -> dict:
        self.curr_traj_data = self.get_trajectory_data(trajectory_id)
        self.curr_traj_id = trajectory_id
        return {
            key: self.get_data_by_modality(trajectory_id, modality, key, base_index)
            for modality, keys in self.modality_keys.items()
            for key in keys
        }

    def get_trajectory_data(self, trajectory_id: int) -> pd.DataFrame:
        if self.curr_traj_id == trajectory_id and self.curr_traj_data is not None:
            return self.curr_traj_data
        p = self.dataset_path / self.data_path_pattern.format(
            episode_chunk=self.get_episode_chunk(trajectory_id), episode_index=trajectory_id
        )
        assert p.exists(), f"Parquet file not found at {p}"
        return pd.read_parquet(p)

    def get_trajectory_index(self, trajectory_id: int) -> int:
        return self._traj_id_to_idx[int(trajectory_id)]

    def get_episode_chunk(self, ep_index: int) -> int:
        return ep_index // self.chunk_size

    def retrieve_data_and_pad(
        self, array: np.ndarray, step_indices: np.ndarray, max_length: int, padding_strategy: str = "first_last"
    ) -> np.ndarray:
        front, end = step_indices < 0, step_indices >= max_length
        pad = front | end
        raw = array[step_indices[~pad]]
        out = np.zeros((len(step_indices),) if raw.ndim == 1 else (len(step_indices), *array.shape[1:]))
        out[~pad] = raw
        if pad.any():
            if padding_strategy == "first_last":
                out[front], out[end] = array[0], array[-1]
            elif padding_strategy != "zero":
                raise ValueError(f"Invalid padding strategy: {padding_strategy}")
        return out

    def get_video_path(self, trajectory_id: int, key: str) -> Path:
        orig_key = self.lerobot_modality_meta.video[key].original_key or key
        return self.dataset_path / self.video_path_pattern.format(
            episode_chunk=self.get_episode_chunk(trajectory_id), episode_index=trajectory_id, video_key=orig_key
        )

    def get_video(self, trajectory_id: int, key: str, base_index: int) -> np.ndarray:
        assert key.startswith("video.") and self.curr_traj_data is not None
        max_len = self.trajectory_lengths[self.get_trajectory_index(trajectory_id)]
        idx = np.clip(self.delta_indices[key] + base_index, 0, max_len - 1)
        ts = self.curr_traj_data["timestamp"].to_numpy()[idx]
        return get_frames_by_timestamps(
            self.get_video_path(trajectory_id, key.replace("video.", "")).as_posix(),
            ts,
            video_backend=self.video_backend,
            video_backend_kwargs=self.video_backend_kwargs,
        )

    def get_state_or_action(self, trajectory_id: int, modality: str, key: str, base_index: int) -> np.ndarray:
        assert key.startswith(f"{modality}.") and self.curr_traj_data is not None
        subkey = key.replace(f"{modality}.", "")
        le_cfg = getattr(self.lerobot_modality_meta, modality)[subkey]
        arr = np.stack(self.curr_traj_data[le_cfg.original_key or subkey])[:, le_cfg.start : le_cfg.end]
        abs_flag = getattr(self.metadata.modalities, modality)[subkey].absolute
        return self.retrieve_data_and_pad(
            arr,
            self.delta_indices[key] + base_index,
            int(self.trajectory_lengths[self.get_trajectory_index(trajectory_id)]),
            padding_strategy="first_last" if abs_flag else "zero",
        )

    def get_language(self, trajectory_id: int, key: str, base_index: int) -> list[str]:
        assert key.startswith("annotation.") and self.curr_traj_data is not None
        max_len = self.trajectory_lengths[self.get_trajectory_index(trajectory_id)]
        idx = np.clip(self.delta_indices[key] + base_index, 0, max_len - 1)
        subkey = key.replace("annotation.", "")
        orig_key = self.lerobot_modality_meta.annotation[subkey].original_key or key
        task_indices = [
            v if isinstance(v, (int, float)) else v.item() for v in self.curr_traj_data[orig_key].iloc[idx]
        ]
        return self.tasks.loc[task_indices]["task"].tolist()

    def get_data_by_modality(self, trajectory_id: int, modality: str, key: str, base_index: int):
        if modality == "video":
            return self.get_video(trajectory_id, key, base_index)
        if modality in ("state", "action"):
            return self.get_state_or_action(trajectory_id, modality, key, base_index)
        if modality == "language":
            return self.get_language(trajectory_id, key, base_index)
        raise ValueError(f"Invalid modality: {modality}")


class LeRobotMixtureDataset(Dataset):
    """Weighted mixture of LeRobotSingleDatasets with merged normalization statistics."""

    def __init__(
        self,
        data_mixture: Sequence[tuple[LeRobotSingleDataset, float]],
        mode: str,
        balance_dataset_weights: bool = True,
        balance_trajectory_weights: bool = True,
        seed: int = 42,
        metadata_config: dict | None = None,
        **kwargs,
    ):
        pairs = [(d, w) for d, w in data_mixture if len(d) > 0]
        if not pairs:
            raise ValueError("No valid datasets found in the mixture. All datasets are empty.")
        self.datasets = [d for d, _ in pairs]
        raw_weights = np.array([w for _, w in pairs], dtype=np.float64)
        self.balance_dataset_weights = balance_dataset_weights
        self.balance_trajectory_weights = balance_trajectory_weights
        self.seed, self.mode = seed, mode
        self.data_cfg = kwargs.get("data_cfg")
        self.dataset_lengths = np.array([len(d) for d in self.datasets])

        w = raw_weights * self.dataset_lengths if balance_dataset_weights else raw_weights.copy()
        w = np.maximum(w, 1e-8)
        self.dataset_sampling_weights = (
            np.ones(len(self.datasets)) / len(self.datasets) if (w.sum() == 0 or np.isnan(w.sum())) else w / w.sum()
        )
        self.trajectory_sampling_weights: list[np.ndarray] = []
        for ds in self.datasets:
            tw = ds.trajectory_lengths.astype(np.float64) if balance_trajectory_weights else np.ones(len(ds.trajectory_lengths))
            tw = np.maximum(tw, 1e-8)
            self.trajectory_sampling_weights.append(tw / tw.sum())

        prim = raw_weights == 1.0
        self.primary_dataset_indices = prim if prim.any() else (raw_weights == raw_weights.max())
        self.set_epoch(0)
        self.update_metadata(metadata_config or {"percentile_mixing_method": "min_max"})

    def __str__(self) -> str:
        return json.dumps(
            {
                "Mixture dataset": [
                    {"Dataset": str(d), "Sampling weight": float(w)}
                    for d, w in zip(self.datasets, self.dataset_sampling_weights)
                ]
            },
            indent=2,
        )

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def sample_step(self, index: int) -> tuple[LeRobotSingleDataset, int, int]:
        rng = np.random.default_rng(index if self.mode != "train" else safe_hash((self.epoch, index, self.seed)))
        ds = self.datasets[int(rng.choice(len(self.datasets), p=self.dataset_sampling_weights))]
        tid, step = ds.all_steps[int(rng.choice(len(ds.all_steps)))]
        return ds, tid, step

    def __getitem__(self, index: int) -> dict:
        for attempt in range(10):
            try:
                while True:
                    ds, tid, step = self.sample_step(index)
                    vkey = ds.modality_keys["video"][0].replace("video.", "")
                    if os.path.exists(ds.get_video_path(tid, vkey)):
                        break
                    index = random.randint(0, len(self) - 1)
                data = ds.transforms(ds.get_step_data(tid, step))
                prim, wrist = [], []
                for vk in ds.modality_keys["video"]:
                    img = Image.fromarray(data[vk][0]).resize((224, 224))
                    (wrist if "wrist" in vk else prim).append(img)
                out = {
                    "action": np.concatenate([data[k] for k in ds.modality_keys["action"]], axis=1).astype(np.float16),
                    "image": prim + wrist,
                    "lang": data[ds.modality_keys["language"][0]][0],
                }
                if self.data_cfg is not None and self.data_cfg.get("include_state", False) not in ("False", False):
                    out["state"] = np.concatenate([data[k] for k in ds.modality_keys["state"]], axis=1).astype(np.float16)
                return out
            except Exception:
                if attempt == 9:
                    raise
                index = random.randint(0, len(self) - 1)
        raise RuntimeError("Unreachable")

    def __len__(self) -> int:
        valid = (self.dataset_lengths > 0) & (~np.isnan(self.dataset_lengths)) & (self.dataset_sampling_weights > 0)
        if not valid.any():
            return 0
        prim = self.primary_dataset_indices & valid
        if not prim.any():
            return int(self.dataset_lengths[valid].max())
        ratios = (self.dataset_lengths / self.dataset_sampling_weights)[prim]
        ratios = ratios[np.isfinite(ratios)]
        return int(ratios.max()) if len(ratios) else 0

    @staticmethod
    def compute_overall_statistics(
        per_task_stats: list[dict],
        dataset_sampling_weights: list[float] | np.ndarray,
        percentile_mixing_method: str = "weighted_average",
    ) -> dict[str, dict[str, list[float]]]:
        w = np.asarray(dataset_sampling_weights, dtype=np.float64)
        w = w / w.sum()
        overall: dict[str, dict[str, list[float]]] = {}
        for mod in per_task_stats[0]:
            means = np.array([s[mod]["mean"] for s in per_task_stats])
            stds = np.array([s[mod]["std"] for s in per_task_stats])
            w_mean = np.average(means, axis=0, weights=w)
            w_sq = np.average(stds**2 + means**2, axis=0, weights=w)
            q01 = np.array([s[mod]["q01"] for s in per_task_stats])
            q99 = np.array([s[mod]["q99"] for s in per_task_stats])
            if percentile_mixing_method == "weighted_average":
                out_q01, out_q99 = np.average(q01, axis=0, weights=w), np.average(q99, axis=0, weights=w)
            elif percentile_mixing_method == "min_max":
                out_q01, out_q99 = q01.min(axis=0), q99.max(axis=0)
            else:
                raise ValueError(f"Invalid percentile mixing method: {percentile_mixing_method}")
            overall[mod] = {
                "min": np.min([s[mod]["min"] for s in per_task_stats], axis=0).tolist(),
                "max": np.max([s[mod]["max"] for s in per_task_stats], axis=0).tolist(),
                "mean": w_mean.tolist(),
                "std": np.sqrt(np.maximum(w_sq - w_mean**2, 0.0)).tolist(),
                "q01": out_q01.tolist(),
                "q99": out_q99.tolist(),
            }
        return overall

    @staticmethod
    def merge_metadata(
        metadatas: list[DatasetMetadata], dataset_sampling_weights: list[float], percentile_mixing_method: str
    ) -> DatasetMetadata:
        dicts = [m.model_dump(mode="json") for m in metadatas]
        assert all(m.embodiment_tag == metadatas[0].embodiment_tag for m in metadatas)
        ds_stats = {
            mod: LeRobotMixtureDataset.compute_overall_statistics(
                [m["statistics"][mod] for m in dicts], dataset_sampling_weights, percentile_mixing_method
            )
            for mod in ("state", "action")
        }
        mod_cfgs: dict[str, set[str]] = defaultdict(set)
        for m in dicts:
            for mod, cfg in m["modalities"].items():
                mod_cfgs[mod].add(json.dumps(cfg))
        merged_mods = {}
        for mod, cfgs in mod_cfgs.items():
            assert len(cfgs) == 1, f"Multiple modality configs for {mod}"
            merged_mods[mod] = json.loads(cfgs.pop())
        return DatasetMetadata.model_validate(
            {"embodiment_tag": metadatas[0].embodiment_tag, "statistics": ds_stats, "modalities": merged_mods}
        )

    def update_metadata(self, metadata_config: dict) -> None:
        self.tag = EmbodimentTag.NEW_EMBODIMENT.value
        self.merged_metadata: dict[str, DatasetMetadata] = {}
        by_tag: dict[str, list[DatasetMetadata]] = defaultdict(list)
        for ds in self.datasets:
            by_tag[ds.tag].append(ds.metadata)
        for tag, metas in by_tag.items():
            self.merged_metadata[tag] = self.merge_metadata(
                metas, self.dataset_sampling_weights.tolist(), metadata_config["percentile_mixing_method"]
            )
        for ds in self.datasets:
            ds.set_transforms_metadata(self.merged_metadata[ds.tag])

    def save_dataset_statistics(self, save_path: Path | str, format: str = "json") -> None:
        if format.lower() != "json":
            raise ValueError(f"Unsupported format: {format}")
        save_path = Path(save_path)
        if save_path.suffix != ".json":
            save_path = save_path.with_suffix(".json")
        save_path.parent.mkdir(parents=True, exist_ok=True)

        used_a, used_s = [], []
        for ds in self.datasets:
            a, s = get_used_modality_keys(ds.modality_keys)
            used_a.extend(k for k in a if k not in used_a)
            used_s.extend(k for k in s if k not in used_s)

        statistics_data: dict[str, dict] = {}
        for tag, meta in self.merged_metadata.items():
            tag_stats: dict = {}
            for mod, used in (("action", used_a), ("state", used_s)):
                mod_stats = getattr(meta.statistics, mod, None)
                if not mod_stats:
                    continue
                filtered = {k: mod_stats[k] for k in used if k in mod_stats}
                if filtered:
                    comb = combine_modality_stats(filtered)
                    if mod == "action":
                        comb["mask"] = generate_action_mask_for_used_keys(meta.modalities.action, filtered.keys())
                    tag_stats[mod] = comb
            tag_stats["num_transitions"] = sum(len(d) for d in self.datasets if d.tag == tag)
            tag_stats["num_trajectories"] = sum(len(d.trajectory_ids) for d in self.datasets if d.tag == tag)
            statistics_data[tag] = tag_stats

        save_path.write_text(json.dumps(statistics_data, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Merged dataset statistics saved to: {save_path}")
