"""Ring replay buffer for Human-Free Live Imitation with exact intervention-segment chunk masking.

Stores all episodes (successful and failed, policy and planner steps) in compact uint8 frames
so the same buffer supports both masked intervention imitation (D_H: y=1 & h_t=1) and optional
Phase 2 sparse-reward off-policy RL / IDQL without changing the data schema.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch


@dataclass
class EpisodePayload:
    """Compact episode trajectory committed from a SimplerEnv worker to the live learner."""

    frames: np.ndarray  # (T, C, H, W) uint8 (C=3 RGB or C=6 [RGB, VP])
    states: np.ndarray  # (T, 8) float32
    actions: np.ndarray  # (T, 7) float32
    intervened: np.ndarray  # (T,) bool — h_t == 1 on planner intervention steps
    success: bool  # y == 1 iff task succeeded
    task_id: int = 0
    is_offline: bool = False  # True for preloaded offline demos (Q1 dilution ablation)

    def validate(self) -> None:
        t = len(self.actions)
        if t == 0:
            raise ValueError("EpisodePayload must contain at least one step")
        if self.frames.ndim != 4 or self.frames.shape[0] != t:
            raise ValueError(f"Expected frames (T, C, H, W) with T={t}, got {self.frames.shape}")
        if self.states.shape != (t, 8):
            raise ValueError(f"Expected states ({t}, 8), got {self.states.shape}")
        if self.actions.shape != (t, 7):
            raise ValueError(f"Expected actions ({t}, 7), got {self.actions.shape}")
        if self.intervened.shape != (t,):
            raise ValueError(f"Expected intervened ({t},), got {self.intervened.shape}")


class LiveReplayBuffer:
    """Thread-safe ring replay buffer with exact intervention-segment boundary chunk masks.

    Each valid imitation index `slot` (where `y=1` and `h_t=1`) precomputes its action chunk
    `A_t^h = (a_t, ..., a_{t+H-1})` and binary mask `m_t in {0, 1}^H` truncated strictly at the
    end of the contiguous intervention segment (and never crossing episode boundaries).
    """

    def __init__(
        self,
        *,
        capacity_steps: int = 50_000,
        image_channels: int = 3,
        image_size: int = 128,
        state_dim: int = 8,
        action_dim: int = 7,
        chunk_horizon: int = 5,
        seed: int = 0,
    ) -> None:
        if capacity_steps < chunk_horizon:
            raise ValueError(f"capacity_steps ({capacity_steps}) must be >= chunk_horizon ({chunk_horizon})")
        self.capacity = int(capacity_steps)
        self.image_channels = int(image_channels)
        self.image_size = int(image_size)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.chunk_horizon = int(chunk_horizon)
        self._rng = np.random.default_rng(seed)
        self._lock = threading.RLock()

        self._frames = np.zeros((self.capacity, self.image_channels, self.image_size, self.image_size), dtype=np.uint8)
        self._states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self._chunks = np.zeros((self.capacity, self.chunk_horizon, self.action_dim), dtype=np.float32)
        self._masks = np.zeros((self.capacity, self.chunk_horizon), dtype=np.float32)
        self._task_ids = np.zeros((self.capacity,), dtype=np.int64)
        self._intervened = np.zeros((self.capacity,), dtype=np.bool_)
        self._success = np.zeros((self.capacity,), dtype=np.bool_)
        self._is_offline = np.zeros((self.capacity,), dtype=np.bool_)
        self._imitation_valid = np.zeros((self.capacity,), dtype=np.bool_)

        self._write_pos = 0
        self._size = 0
        self._total_episodes = 0
        self._successful_episodes = 0
        self._total_steps_written = 0
        self._online_indices = np.zeros((0,), dtype=np.int64)
        self._offline_indices = np.zeros((0,), dtype=np.int64)
        self._indices_dirty = False

    def add_episode(self, ep: EpisodePayload) -> dict[str, int]:
        """Append one complete episode to the ring buffer and update imitation indices."""
        ep.validate()
        t = len(ep.actions)
        if t > self.capacity:
            raise ValueError(f"Episode length {t} exceeds buffer capacity {self.capacity}")

        frames = np.ascontiguousarray(ep.frames, dtype=np.uint8)
        states = np.ascontiguousarray(ep.states, dtype=np.float32)
        actions = np.ascontiguousarray(ep.actions, dtype=np.float32)
        intervened = np.asarray(ep.intervened, dtype=np.bool_)

        h = self.chunk_horizon
        chunks = np.zeros((t, h, self.action_dim), dtype=np.float32)
        masks = np.zeros((t, h), dtype=np.float32)
        valid = np.zeros((t,), dtype=np.bool_)

        # Precompute strictly bounded intervention-segment chunks (Live Imitation Appendix A.2)
        for i in range(t):
            if ep.success and intervened[i]:
                valid[i] = True
                for k in range(h):
                    j = i + k
                    if j < t and intervened[j]:
                        chunks[i, k] = actions[j]
                        masks[i, k] = 1.0
                    else:
                        break

        with self._lock:
            idx = (np.arange(t, dtype=np.int64) + self._write_pos) % self.capacity
            self._frames[idx] = frames
            self._states[idx] = states
            self._actions[idx] = actions
            self._chunks[idx] = chunks
            self._masks[idx] = masks
            self._task_ids[idx] = int(ep.task_id)
            self._intervened[idx] = intervened
            self._success[idx] = bool(ep.success)
            self._is_offline[idx] = bool(ep.is_offline)
            self._imitation_valid[idx] = valid

            self._write_pos = int((self._write_pos + t) % self.capacity)
            self._size = min(self.capacity, self._size + t)
            self._total_episodes += 1
            self._successful_episodes += int(bool(ep.success))
            self._total_steps_written += t
            self._indices_dirty = True
            return {
                "steps_added": t,
                "imitation_steps_added": int(valid.sum()),
                "total_episodes": self._total_episodes,
                "imitation_size": self.imitation_size,
            }

    def _refresh_indices_locked(self) -> None:
        if not self._indices_dirty:
            return
        valid_mask = self._imitation_valid[: self._size]
        offline_mask = valid_mask & self._is_offline[: self._size]
        online_mask = valid_mask & (~self._is_offline[: self._size])
        self._offline_indices = np.flatnonzero(offline_mask).astype(np.int64)
        self._online_indices = np.flatnonzero(online_mask).astype(np.int64)
        self._indices_dirty = False

    @property
    def size(self) -> int:
        with self._lock:
            return self._size

    @property
    def imitation_size(self) -> int:
        with self._lock:
            self._refresh_indices_locked()
            return int(len(self._online_indices) + len(self._offline_indices))

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._refresh_indices_locked()
            return {
                "total_episodes": self._total_episodes,
                "successful_episodes": self._successful_episodes,
                "stored_steps": self._size,
                "total_steps_written": self._total_steps_written,
                "online_imitation_steps": len(self._online_indices),
                "offline_imitation_steps": len(self._offline_indices),
                "imitation_steps": len(self._online_indices) + len(self._offline_indices),
            }

    def sample_imitation_batch(
        self,
        batch_size: int,
        *,
        device: torch.device | str = "cpu",
        new_data_ratio: float | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Sample a minibatch from D_H (successful intervention steps) with optional online upweighting."""
        with self._lock:
            self._refresh_indices_locked()
            n_on = len(self._online_indices)
            n_off = len(self._offline_indices)
            if n_on + n_off == 0:
                return None

            if new_data_ratio is not None and n_on > 0 and n_off > 0:
                n_batch_on = max(1, min(batch_size - 1, round(batch_size * float(new_data_ratio))))
                n_batch_off = batch_size - n_batch_on
                sel_on = self._online_indices[self._rng.integers(0, n_on, size=n_batch_on)]
                sel_off = self._offline_indices[self._rng.integers(0, n_off, size=n_batch_off)]
                chosen = np.concatenate([sel_on, sel_off])
            elif n_off == 0:
                chosen = self._online_indices[self._rng.integers(0, n_on, size=batch_size)]
            elif n_on == 0:
                chosen = self._offline_indices[self._rng.integers(0, n_off, size=batch_size)]
            else:
                pool = np.concatenate([self._online_indices, self._offline_indices])
                chosen = pool[self._rng.integers(0, len(pool), size=batch_size)]

            frames = self._frames[chosen].copy()
            states = self._states[chosen].copy()
            chunks = self._chunks[chosen].copy()
            masks = self._masks[chosen].copy()
            task_ids = self._task_ids[chosen].copy()

        dev = torch.device(device)
        non_blocking = dev.type == "cuda"
        return {
            "obs_rgb": torch.from_numpy(frames).to(device=dev, non_blocking=non_blocking),
            "obs_state": torch.from_numpy(states).to(device=dev, non_blocking=non_blocking),
            "actions": torch.from_numpy(chunks).to(device=dev, non_blocking=non_blocking),
            "chunk_mask": torch.from_numpy(masks).to(device=dev, non_blocking=non_blocking),
            "task_ids": torch.from_numpy(task_ids).to(device=dev, non_blocking=non_blocking),
        }

    def state_dict(self) -> dict[str, Any]:
        """Serialize compact buffer snapshot for crash-safe resumption."""
        with self._lock:
            n = self._size
            return {
                "capacity": self.capacity,
                "write_pos": self._write_pos,
                "size": n,
                "total_episodes": self._total_episodes,
                "successful_episodes": self._successful_episodes,
                "total_steps_written": self._total_steps_written,
                "frames": self._frames[:n].copy(),
                "states": self._states[:n].copy(),
                "actions": self._actions[:n].copy(),
                "chunks": self._chunks[:n].copy(),
                "masks": self._masks[:n].copy(),
                "task_ids": self._task_ids[:n].copy(),
                "intervened": self._intervened[:n].copy(),
                "success": self._success[:n].copy(),
                "is_offline": self._is_offline[:n].copy(),
                "imitation_valid": self._imitation_valid[:n].copy(),
            }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        with self._lock:
            n = int(state["size"])
            if n > self.capacity:
                raise ValueError(f"Saved buffer size {n} exceeds capacity {self.capacity}")
            self._frames[:n] = state["frames"]
            self._states[:n] = state["states"]
            self._actions[:n] = state["actions"]
            self._chunks[:n] = state["chunks"]
            self._masks[:n] = state["masks"]
            self._task_ids[:n] = state["task_ids"]
            self._intervened[:n] = state["intervened"]
            self._success[:n] = state["success"]
            self._is_offline[:n] = state["is_offline"]
            self._imitation_valid[:n] = state["imitation_valid"]
            self._write_pos = int(state["write_pos"]) % self.capacity
            self._size = n
            self._total_episodes = int(state["total_episodes"])
            self._successful_episodes = int(state["successful_episodes"])
            self._total_steps_written = int(state["total_steps_written"])
            self._indices_dirty = True
