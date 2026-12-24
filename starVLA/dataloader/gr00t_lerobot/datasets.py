# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LeRobot v2.0 single-dataset and weighted-mixture dataset loaders for starVLA training."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Dataset
from tqdm import tqdm

from starVLA.dataloader.gr00t_lerobot.video import check_video_backend, get_frames_by_timestamps
from vpvla.policy_io import (
    ACTION,
    DATASET_STATISTICS,
    ROBOT,
    STATE,
    VIDEO_KEY,
    ActionRange,
    check_modality,
    column_statistics,
)
from vpvla.store import artifact, file_digest, listing

LE_ROBOT_EPISODE_FILENAME = "meta/episodes.jsonl"
LE_ROBOT_TASKS_FILENAME = "meta/tasks.jsonl"
LE_ROBOT_INFO_FILENAME = "meta/info.json"
LE_ROBOT_DATA_FILENAME = "data/*/*.parquet"
# Episodes of the public Bridge release left out of the statistics. They may also be unreadable.
KNOWN_BAD_EPISODES = (33675,)
_STAT_KEYS = ("mean", "std", "max", "min", "q01", "q99")
_COLUMNS = {"action": ACTION, "observation.state": STATE}


def safe_hash(input_tuple) -> int:
    return int(hashlib.sha256(repr(input_tuple).encode("utf-8")).hexdigest(), 16) & ((1 << 128) - 1)


class LeRobotSingleDataset(Dataset):
    """One LeRobot v2.0 dataset with the columns of `vpvla.policy_io`."""

    def __init__(self, dataset_path: Path, video_backend: str, store: Path):
        check_video_backend(video_backend)
        self.dataset_path, self.store = dataset_path, store
        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset path {dataset_path} does not exist")
        check_modality(self.dataset_path / "meta" / "modality.json")
        self.video_backend = video_backend
        self.dataset_name = self.dataset_path.name

        info = json.loads((self.dataset_path / LE_ROBOT_INFO_FILENAME).read_text())
        self.data_path_pattern: str = info["data_path"]
        self.video_path_pattern: str = info["video_path"]
        self.chunk_size: int = info["chunks_size"]
        self.statistics = self._load_statistics()

        with open(self.dataset_path / LE_ROBOT_TASKS_FILENAME) as f:
            self.tasks = {task["task_index"]: task["task"] for task in map(json.loads, f)}
        with open(self.dataset_path / LE_ROBOT_EPISODE_FILENAME) as f:
            episodes = [json.loads(line) for line in f]
        self.trajectory_ids = np.array([e["episode_index"] for e in episodes])
        self.trajectory_lengths = np.array([e["length"] for e in episodes])
        self._traj_id_to_idx = {int(tid): i for i, tid in enumerate(self.trajectory_ids)}

        self.curr_traj_data: pd.DataFrame | None = None
        self.curr_traj_id: int | None = None
        self.all_steps = self._get_all_steps()
        print(f"Initialized dataset {self.dataset_name}")

    def _load_statistics(self) -> dict[str, dict[str, list[float]]]:
        path = self._statistics_file()
        try:
            found = json.loads(path.read_text())
            if all(len(found[name][key]) == len(cols) for name, cols in _COLUMNS.items() for key in _STAT_KEYS):
                return found
        except (KeyError, TypeError, ValueError):
            pass
        raise ValueError(f"{path} has no complete statistics of the actions and states. Export the dataset again")

    def _statistics_file(self) -> Path:
        """The statistics that the exporter wrote, or for a public release without any, those of its episodes."""
        exported = self.dataset_path / "meta" / DATASET_STATISTICS
        if exported.exists():
            return exported
        bad = {f"episode_{tid:06d}.parquet" for tid in KNOWN_BAD_EPISODES}
        files = sorted(p for p in self.dataset_path.glob(LE_ROBOT_DATA_FILENAME) if p.name not in bad)

        def build(out: Path) -> None:
            data = pd.concat(
                [pd.read_parquet(p, columns=list(_COLUMNS)) for p in tqdm(files, desc="Reading statistics")]
            )
            stats = {name: column_statistics(np.stack(data[name]).astype(np.float32)) for name in _COLUMNS}
            (out / "stats.json").write_text(json.dumps(stats, indent=4))

        inputs = {"episodes": listing(self.dataset_path, files), "numpy": np.__version__, "pandas": pd.__version__}
        return artifact(self.store, "lerobot_stats", inputs, build) / "stats.json"

    def _get_all_steps(self) -> list[tuple[int, int]]:
        """List every (episode, step) whose instruction can be read."""
        meta = (LE_ROBOT_EPISODE_FILENAME, LE_ROBOT_TASKS_FILENAME, LE_ROBOT_INFO_FILENAME)
        inputs = {
            "meta": {name: file_digest(self.dataset_path / name) for name in meta},
            "episodes": listing(self.dataset_path, self.dataset_path.glob(LE_ROBOT_DATA_FILENAME)),
        }

        def build(out: Path) -> None:
            np.save(out / "steps.npy", np.array(self._index_steps(), dtype=np.int64).reshape(-1, 2))

        steps = np.load(artifact(self.store, "lerobot_steps", inputs, build) / "steps.npy")
        return list(zip(*steps.T.tolist(), strict=True))

    def _index_steps(self) -> list[tuple[int, int]]:
        all_steps: list[tuple[int, int]] = []
        failures: dict[int, Exception] = {}
        for tid, tlen in tqdm(
            zip(self.trajectory_ids, self.trajectory_lengths, strict=True),
            total=len(self.trajectory_ids),
            desc="Indexing steps",
        ):
            try:
                if not self.instruction(int(tid), 0):
                    continue
            except Exception as exc:
                if int(tid) in KNOWN_BAD_EPISODES:
                    print(f"Skipping known bad episode {tid}: {exc}")
                else:
                    failures[int(tid)] = exc
                continue
            all_steps.extend((tid, i) for i in range(int(tlen)))
        if failures:
            first = next(iter(failures))
            raise RuntimeError(
                f"Cannot read {len(failures)} of {len(self.trajectory_ids)} episodes in {self.dataset_path}: "
                f"{list(failures)[:10]}. Episode {first}: {failures[first]!r}"
            ) from failures[first]
        return all_steps

    def __len__(self) -> int:
        return len(self.all_steps)

    def __str__(self) -> str:
        return f"{self.dataset_name} ({len(self)} steps)"

    def episode_length(self, trajectory_id: int) -> int:
        return int(self.trajectory_lengths[self._traj_id_to_idx[int(trajectory_id)]])

    def get_trajectory_data(self, trajectory_id: int) -> pd.DataFrame:
        if self.curr_traj_id != trajectory_id or self.curr_traj_data is None:
            p = self.dataset_path / self.data_path_pattern.format(
                episode_chunk=trajectory_id // self.chunk_size, episode_index=trajectory_id
            )
            assert p.exists(), f"Parquet file not found at {p}"
            self.curr_traj_data, self.curr_traj_id = pd.read_parquet(p), trajectory_id
        return self.curr_traj_data

    def get_video_path(self, trajectory_id: int) -> Path:
        return self.dataset_path / self.video_path_pattern.format(
            episode_chunk=trajectory_id // self.chunk_size, episode_index=trajectory_id, video_key=VIDEO_KEY
        )

    def frame(self, trajectory_id: int, step: int) -> np.ndarray:
        timestamp = self.get_trajectory_data(trajectory_id)["timestamp"].to_numpy()[[step]]
        path = self.get_video_path(trajectory_id).as_posix()
        return get_frames_by_timestamps(path, timestamp, video_backend=self.video_backend)[0]

    def instruction(self, trajectory_id: int, step: int) -> str:
        return self.tasks[int(self.get_trajectory_data(trajectory_id)["task_index"].iloc[step])]

    def actions(self, trajectory_id: int) -> np.ndarray:
        """Every recorded action of an episode, before normalization."""
        return np.stack(self.get_trajectory_data(trajectory_id)["action"])


class LeRobotMixtureDataset(Dataset):
    """Weighted mixture of LeRobotSingleDatasets with merged normalization statistics."""

    def __init__(
        self,
        data_mixture: Sequence[tuple[LeRobotSingleDataset, float]],
        mode: str,
        balance_dataset_weights: bool = True,
        seed: int = 42,
    ):
        pairs = [(d, w) for d, w in data_mixture if len(d) > 0]
        if not pairs:
            raise ValueError("No valid datasets found in the mixture. All datasets are empty.")
        self.datasets = [d for d, _ in pairs]
        raw_weights = np.array([w for _, w in pairs], dtype=np.float64)
        self.seed, self.mode = seed, mode
        self.dataset_lengths = np.array([len(d) for d in self.datasets])

        w = raw_weights * self.dataset_lengths if balance_dataset_weights else raw_weights.copy()
        w = np.maximum(w, 1e-8)
        self.dataset_sampling_weights = (
            np.ones(len(self.datasets)) / len(self.datasets) if (w.sum() == 0 or np.isnan(w.sum())) else w / w.sum()
        )
        prim = raw_weights == 1.0
        self.primary_dataset_indices = prim if prim.any() else (raw_weights == raw_weights.max())
        self.set_epoch(0)
        self.statistics = {
            name: self._overall_statistics([ds.statistics[name] for ds in self.datasets]) for name in _COLUMNS
        }
        self.action_range = ActionRange.of(self.statistics["action"])

    def __str__(self) -> str:
        return json.dumps(
            {
                "Mixture dataset": [
                    {"Dataset": str(d), "Sampling weight": float(w)}
                    for d, w in zip(self.datasets, self.dataset_sampling_weights, strict=True)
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

    def _overall_statistics(self, per_dataset: list[dict]) -> dict[str, list[float]]:
        w = self.dataset_sampling_weights
        stats = {k: np.array([s[k] for s in per_dataset]) for k in _STAT_KEYS}
        mean = np.average(stats["mean"], axis=0, weights=w)
        square = np.average(stats["std"] ** 2 + stats["mean"] ** 2, axis=0, weights=w)
        overall = {
            "mean": mean,
            "std": np.sqrt(np.maximum(square - mean**2, 0.0)),
            "max": stats["max"].max(axis=0),
            "min": stats["min"].min(axis=0),
            "q01": stats["q01"].min(axis=0),
            "q99": stats["q99"].max(axis=0),
        }
        return {k: v.tolist() for k, v in overall.items()}

    def save_dataset_statistics(self, save_path: Path) -> None:
        """Write the statistics that serving reads back with `ActionRange.load`."""
        save_path.parent.mkdir(parents=True, exist_ok=True)
        statistics = {
            "action": {**self.statistics["action"], "mask": ActionRange.mask()},
            "state": self.statistics["observation.state"],
            "num_transitions": sum(map(len, self.datasets)),
            "num_trajectories": sum(len(ds.trajectory_ids) for ds in self.datasets),
        }
        save_path.write_text(json.dumps({ROBOT: statistics}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Merged dataset statistics saved to: {save_path}")
