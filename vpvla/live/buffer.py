"""Ring replay buffer for Human-Free Live Imitation with exact intervention-segment chunk masking.

Stores all episodes (successful and failed, policy and planner steps) in compact uint8 frames
so the same buffer supports both masked intervention imitation (D_H: y=1 & h_t=1) and optional
Phase 2 sparse-reward off-policy RL / IDQL without changing the data schema.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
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
        feature_shape: tuple[int, ...] | None = None,
        feature_dtype: torch.dtype = torch.float16,
        feature_device: torch.device | str = "cpu",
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

        self._feature_shape: tuple[int, ...] | None = tuple(int(d) for d in feature_shape) if feature_shape else None
        self._feature_dtype = feature_dtype
        self._feature_device = torch.device(feature_device)
        self._features: torch.Tensor | None = (
            torch.zeros((self.capacity, *self._feature_shape), dtype=self._feature_dtype, device=self._feature_device)
            if self._feature_shape is not None
            else None
        )

        self._frames = np.zeros((self.capacity, self.image_channels, self.image_size, self.image_size), dtype=np.uint8)
        self._states = np.zeros((self.capacity, self.state_dim), dtype=np.float32)
        self._actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self._prev_actions = np.zeros((self.capacity, self.action_dim), dtype=np.float32)
        self._chunks = np.zeros((self.capacity, self.chunk_horizon, self.action_dim), dtype=np.float32)
        self._masks = np.zeros((self.capacity, self.chunk_horizon), dtype=np.float32)
        self._task_ids = np.zeros((self.capacity,), dtype=np.int64)
        self._episode_ids = np.full((self.capacity,), -1, dtype=np.int64)
        self._step_in_ep = np.zeros((self.capacity,), dtype=np.int32)
        self._intervened = np.zeros((self.capacity,), dtype=np.bool_)
        self._success = np.zeros((self.capacity,), dtype=np.bool_)
        self._is_offline = np.zeros((self.capacity,), dtype=np.bool_)
        self._imitation_valid = np.zeros((self.capacity,), dtype=np.bool_)

        self._write_pos = 0
        self._size = 0
        self._total_episodes = 0
        self._next_episode_id = 0
        self._successful_episodes = 0
        self._total_steps_written = 0
        self._online_indices = np.zeros((0,), dtype=np.int64)
        self._offline_indices = np.zeros((0,), dtype=np.int64)
        self._indices_dirty = False

    @property
    def has_features(self) -> bool:
        return self._features is not None

    @property
    def feature_device(self) -> torch.device:
        return self._feature_device

    def add_episode(
        self,
        ep: EpisodePayload,
        *,
        features: torch.Tensor | np.ndarray | None = None,
    ) -> dict[str, int]:
        """Append one complete episode (and optional cached frozen vision features) to the ring buffer."""
        ep.validate()
        t = len(ep.actions)
        if t > self.capacity:
            raise ValueError(f"Episode length {t} exceeds buffer capacity {self.capacity}")

        feat_t: torch.Tensor | None = None
        if features is not None:
            feat_t = torch.as_tensor(features)
            if feat_t.shape[0] != t:
                raise ValueError(f"Expected features leading dim T={t}, got {tuple(feat_t.shape)}")
            feat_t = feat_t.to(device=self._feature_device, dtype=self._feature_dtype)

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

        prev_actions = np.zeros_like(actions)
        if t > 1:
            prev_actions[1:] = actions[:-1]

        with self._lock:
            ep_id = self._next_episode_id
            self._next_episode_id += 1
            idx = (np.arange(t, dtype=np.int64) + self._write_pos) % self.capacity
            self._frames[idx] = frames
            if feat_t is not None:
                if self._features is None:
                    self._feature_shape = tuple(int(d) for d in feat_t.shape[1:])
                    self._features = torch.zeros(
                        (self.capacity, *self._feature_shape),
                        dtype=self._feature_dtype,
                        device=self._feature_device,
                    )
                elif tuple(feat_t.shape[1:]) != self._feature_shape:
                    raise ValueError(
                        f"Feature shape mismatch: expected {self._feature_shape}, got {tuple(feat_t.shape[1:])}"
                    )
                idx_t = torch.from_numpy(idx).to(device=self._feature_device)
                self._features[idx_t] = feat_t
            self._states[idx] = states
            self._actions[idx] = actions
            self._prev_actions[idx] = prev_actions
            self._chunks[idx] = chunks
            self._masks[idx] = masks
            self._task_ids[idx] = int(ep.task_id)
            self._episode_ids[idx] = ep_id
            self._step_in_ep[idx] = np.arange(t, dtype=np.int32)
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

    def reencode_features(self, encode_episode_fn: Callable[[np.ndarray], torch.Tensor]) -> int:
        """Recompute cached frozen features for every episode currently stored in the ring buffer."""
        with self._lock:
            n = self._size
            if n == 0:
                return 0
            ep_slots: dict[int, list[tuple[int, int]]] = {}
            legacy_slots: list[int] = []
            for slot in range(n):
                ep_id = int(self._episode_ids[slot])
                if ep_id < 0:
                    legacy_slots.append(slot)
                else:
                    ep_slots.setdefault(ep_id, []).append((int(self._step_in_ep[slot]), slot))
            work = []
            for pairs in ep_slots.values():
                pairs.sort(key=lambda item: item[0])
                slots = np.asarray([slot for _, slot in pairs], dtype=np.int64)
                work.append((slots, self._frames[slots].copy()))
            if legacy_slots:
                slots = np.asarray(legacy_slots, dtype=np.int64)
                work.append((slots, self._frames[slots].copy()))

        encoded_steps = 0
        for slots, frames in work:
            feats = encode_episode_fn(frames).to(device=self._feature_device, dtype=self._feature_dtype)
            with self._lock:
                if self._features is None:
                    self._feature_shape = tuple(int(d) for d in feats.shape[1:])
                    self._features = torch.zeros(
                        (self.capacity, *self._feature_shape),
                        dtype=self._feature_dtype,
                        device=self._feature_device,
                    )
                idx_t = torch.from_numpy(slots).to(device=self._feature_device)
                self._features[idx_t] = feats
                encoded_steps += len(slots)
        return encoded_steps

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

    def _select_anchor_slots_locked(self, batch_size: int, new_data_ratio: float | None) -> np.ndarray | None:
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
            return np.concatenate([sel_on, sel_off])
        if n_off == 0:
            return self._online_indices[self._rng.integers(0, n_on, size=batch_size)]
        if n_on == 0:
            return self._offline_indices[self._rng.integers(0, n_off, size=batch_size)]
        pool = np.concatenate([self._online_indices, self._offline_indices])
        return pool[self._rng.integers(0, len(pool), size=batch_size)]

    def sample_imitation_batch(
        self,
        batch_size: int,
        *,
        device: torch.device | str = "cpu",
        new_data_ratio: float | None = None,
        include_frames: bool | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Sample a minibatch from D_H (successful intervention steps) with optional online upweighting."""
        dev = torch.device(device)
        non_blocking = dev.type == "cuda"
        with self._lock:
            chosen = self._select_anchor_slots_locked(batch_size, new_data_ratio)
            if chosen is None:
                return None

            want_frames = (self._features is None) if include_frames is None else bool(include_frames)
            frames = self._frames[chosen].copy() if want_frames else None
            feat_batch: torch.Tensor | None = None
            if self._features is not None:
                idx_t = torch.from_numpy(chosen).to(device=self._feature_device)
                # Fancy indexing already allocates a fresh detached copy
                feat_batch = self._features[idx_t]
            states = self._states[chosen].copy()
            chunks = self._chunks[chosen].copy()
            masks = self._masks[chosen].copy()
            task_ids = self._task_ids[chosen].copy()

        out: dict[str, torch.Tensor] = {
            "obs_state": torch.from_numpy(states).to(device=dev, non_blocking=non_blocking),
            "actions": torch.from_numpy(chunks).to(device=dev, non_blocking=non_blocking),
            "chunk_mask": torch.from_numpy(masks).to(device=dev, non_blocking=non_blocking),
            "task_ids": torch.from_numpy(task_ids).to(device=dev, non_blocking=non_blocking),
        }
        if frames is not None:
            out["obs_rgb"] = torch.from_numpy(frames).to(device=dev, non_blocking=non_blocking)
        if feat_batch is not None:
            out["obs_feat"] = feat_batch.to(device=dev, non_blocking=non_blocking)
        return out

    def sample_sequence_batch(
        self,
        batch_size: int,
        seq_len: int,
        *,
        device: torch.device | str = "cpu",
        new_data_ratio: float | None = None,
        include_frames: bool | None = None,
    ) -> dict[str, torch.Tensor] | None:
        """Sample left-aligned same-episode causal windows anchored on valid D_H steps.

        Strictly preserves episode boundaries across ring-buffer wrap-around:
        - `valid_mask (B, T)` is True for every real episode step (both policy and planner) in the window.
        - `chunk_mask (B, T, H)` is non-zero ONLY on valid intervention steps (`y=1 & h_t=1`).
        """
        t_w = max(1, int(seq_len))
        dev = torch.device(device)
        non_blocking = dev.type == "cuda"
        with self._lock:
            chosen = self._select_anchor_slots_locked(batch_size, new_data_ratio)
            if chosen is None:
                return None

            b = len(chosen)
            want_frames = (self._features is None) if include_frames is None else bool(include_frames)
            frames = (
                np.zeros((b, t_w, self.image_channels, self.image_size, self.image_size), dtype=np.uint8)
                if want_frames
                else None
            )
            slot_mat = np.zeros((b, t_w), dtype=np.int64)
            states = np.zeros((b, t_w, self.state_dim), dtype=np.float32)
            prev_actions = np.zeros((b, t_w, self.action_dim), dtype=np.float32)
            chunks = np.zeros((b, t_w, self.chunk_horizon, self.action_dim), dtype=np.float32)
            masks = np.zeros((b, t_w, self.chunk_horizon), dtype=np.float32)
            valid_mask = np.zeros((b, t_w), dtype=np.bool_)
            task_ids = np.zeros((b,), dtype=np.int64)

            cap = self.capacity
            for i, anchor in enumerate(chosen):
                anchor_i = int(anchor)
                ep_id = int(self._episode_ids[anchor_i])
                anchor_step = int(self._step_in_ep[anchor_i])
                task_ids[i] = int(self._task_ids[anchor_i])

                # Walk backward up to (t_w - 1) steps within the exact same contiguous episode
                back = 0
                max_back = min(t_w - 1, anchor_step)
                while back < max_back:
                    prev_slot = (anchor_i - (back + 1)) % cap
                    if self._episode_ids[prev_slot] == ep_id and self._step_in_ep[prev_slot] == anchor_step - (back + 1):
                        back += 1
                    else:
                        break

                # If backward prefix is shorter than t_w, extend forward within the same episode
                fwd = 0
                max_fwd = (t_w - 1) - back
                while fwd < max_fwd:
                    next_slot = (anchor_i + (fwd + 1)) % cap
                    if self._episode_ids[next_slot] == ep_id and self._step_in_ep[next_slot] == anchor_step + (fwd + 1):
                        fwd += 1
                    else:
                        break

                start_slot = (anchor_i - back) % cap
                win_len = back + 1 + fwd
                slots = (start_slot + np.arange(win_len, dtype=np.int64)) % cap

                slot_mat[i, :win_len] = slots
                if frames is not None:
                    frames[i, :win_len] = self._frames[slots]
                states[i, :win_len] = self._states[slots]
                prev_actions[i, :win_len] = self._prev_actions[slots]
                chunks[i, :win_len] = self._chunks[slots]
                masks[i, :win_len] = self._masks[slots]
                valid_mask[i, :win_len] = True

            feat_seq: torch.Tensor | None = None
            if self._features is not None:
                slot_t = torch.from_numpy(slot_mat).to(device=self._feature_device)
                # Fancy indexing already allocates a fresh detached copy
                feat_seq = self._features[slot_t]
                if not bool(valid_mask.all()):
                    vm_f = torch.from_numpy(valid_mask).to(device=feat_seq.device)
                    while vm_f.ndim < feat_seq.ndim:
                        vm_f = vm_f.unsqueeze(-1)
                    feat_seq.masked_fill_(~vm_f, 0)

        out: dict[str, torch.Tensor] = {
            "obs_state": torch.from_numpy(states).to(device=dev, non_blocking=non_blocking),
            "prev_actions": torch.from_numpy(prev_actions).to(device=dev, non_blocking=non_blocking),
            "actions": torch.from_numpy(chunks).to(device=dev, non_blocking=non_blocking),
            "chunk_mask": torch.from_numpy(masks).to(device=dev, non_blocking=non_blocking),
            "valid_mask": torch.from_numpy(valid_mask).to(device=dev, non_blocking=non_blocking),
            "task_ids": torch.from_numpy(task_ids).to(device=dev, non_blocking=non_blocking),
        }
        if frames is not None:
            out["obs_rgb"] = torch.from_numpy(frames).to(device=dev, non_blocking=non_blocking)
        if feat_seq is not None:
            out["obs_feat"] = feat_seq.to(device=dev, non_blocking=non_blocking)
        return out

    def state_dict(self) -> dict[str, Any]:
        """Serialize compact buffer snapshot for crash-safe resumption."""
        with self._lock:
            n = self._size
            return {
                "capacity": self.capacity,
                "rng_state": self._rng.bit_generator.state,
                "write_pos": self._write_pos,
                "size": n,
                "total_episodes": self._total_episodes,
                "next_episode_id": self._next_episode_id,
                "successful_episodes": self._successful_episodes,
                "total_steps_written": self._total_steps_written,
                "frames": self._frames[:n].copy(),
                "states": self._states[:n].copy(),
                "actions": self._actions[:n].copy(),
                "prev_actions": self._prev_actions[:n].copy(),
                "chunks": self._chunks[:n].copy(),
                "masks": self._masks[:n].copy(),
                "task_ids": self._task_ids[:n].copy(),
                "episode_ids": self._episode_ids[:n].copy(),
                "step_in_ep": self._step_in_ep[:n].copy(),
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
            if "prev_actions" in state:
                self._prev_actions[:n] = state["prev_actions"]
            self._chunks[:n] = state["chunks"]
            self._masks[:n] = state["masks"]
            self._task_ids[:n] = state["task_ids"]
            if "episode_ids" in state:
                self._episode_ids[:n] = state["episode_ids"]
            else:
                self._episode_ids[:n] = -1
            if "step_in_ep" in state:
                self._step_in_ep[:n] = state["step_in_ep"]
            else:
                self._step_in_ep[:n] = 0
            self._intervened[:n] = state["intervened"]
            self._success[:n] = state["success"]
            self._is_offline[:n] = state["is_offline"]
            self._imitation_valid[:n] = state["imitation_valid"]
            if "rng_state" in state:
                self._rng.bit_generator.state = state["rng_state"]
            self._write_pos = int(state["write_pos"]) % self.capacity
            self._size = n
            self._total_episodes = int(state["total_episodes"])
            self._next_episode_id = int(state.get("next_episode_id", self._total_episodes))
            self._successful_episodes = int(state["successful_episodes"])
            self._total_steps_written = int(state["total_steps_written"])
            self._indices_dirty = True
