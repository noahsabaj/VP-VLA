"""Concurrent GPU Live Imitation learner + low-latency RPC inference service.

Runs continuous micro-block Adam updates on a background thread while serving policy queries
over `vpvla.services.rpc.RpcServer` (Unix socket + POSIX SHM) with single-step inference
preemption and periodic atomic checkpoints.
"""

from __future__ import annotations

import argparse
import collections
import copy
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch

from vpvla.live.ark import ArkConfig, ArkStackCache, RoutingOverride
from vpvla.live.ark_policy import ArkTemporalDiffusionConfig, ArkTemporalDiffusionPolicy
from vpvla.live.buffer import EpisodePayload, LiveReplayBuffer
from vpvla.live.network import LiveDiffusionConfig, LiveDiffusionPolicy
from vpvla.live.vision import ALL_BACKBONES, FrozenVisionExtractor, is_frozen_backbone
from vpvla.live.weights import load_policy_state, portable_state
from vpvla.services.rpc import RpcServer, add_rpc_args, enable_tf32


@dataclass
class LiveLearnerConfig:
    """Training, concurrency, and ablation settings for `LiveLearnerEngine`."""

    model: LiveDiffusionConfig = field(default_factory=LiveDiffusionConfig)
    policy_type: Literal["markov", "ark"] = "markov"
    ark: ArkConfig = field(default_factory=ArkConfig)
    seq_len: int = 32
    iid_batch_size: int = 128
    iid_loss_weight: float = 0.5
    include_prev_action: bool = False
    ark_include_state: bool = False
    state_noise_std: float = 0.02
    mem_lag_max: int = 32
    mem_lag_prob: float = 0.75
    mem_dropout: float = 0.1
    use_current_vis_skip: bool = True
    grad_checkpoint_vision: bool = False
    device: str = "cuda"
    use_bf16: bool = True
    compile_model: bool = False
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 1e-2
    grad_clip: float = 10.0
    steps_per_block: int = 5
    min_imitation_steps: int = 16
    buffer_capacity: int = 50_000
    new_data_ratio: float | None = None
    update_mode: str = "live"  # "live" | "batch" | "offline"
    batch_collect_episodes: int = 10
    batch_train_steps: int = 250
    num_candidates: int = 8
    ddim_eta: float = 1.0
    checkpoint_dir: str | None = None
    checkpoint_every_steps: int = 2000
    feature_cache_device: str = "auto"  # "auto" | "cuda" | "cpu"
    vision_encode_batch_size: int = 32
    max_sessions: int = 64
    seed: int = 0


def _decode_routing_override(raw: Any) -> RoutingOverride:
    if raw is None or isinstance(raw, str):
        return raw  # type: ignore[return-value]
    return torch.as_tensor(np.asarray(raw, dtype=np.bool_), dtype=torch.bool)


class LiveLearnerEngine:
    """Owns the live training model, inference model snapshot, replay buffer, and learner thread."""

    def __init__(self, cfg: LiveLearnerConfig) -> None:
        if cfg.update_mode not in ("live", "batch", "offline"):
            raise ValueError(f"Unsupported update_mode {cfg.update_mode!r}; expected live | batch | offline")
        if cfg.policy_type not in ("markov", "ark"):
            raise ValueError(f"Unsupported policy_type {cfg.policy_type!r}; expected markov | ark")
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_amp = bool(cfg.use_bf16 and self.device.type == "cuda")

        self.vision_extractor: FrozenVisionExtractor | None = None
        feature_shape: tuple[int, ...] | None = None
        feature_device: torch.device | str = "cpu"
        if is_frozen_backbone(cfg.model.backbone):
            self.vision_extractor = FrozenVisionExtractor(
                cfg.model.backbone,
                model_id=cfg.model.vision_model_id,
                device=self.device,
                use_bf16=cfg.use_bf16,
            )
            feature_shape = self.vision_extractor.feature_shape
            if cfg.feature_cache_device == "auto":
                if self.device.type == "cuda":
                    est_bytes = int(cfg.buffer_capacity) * int(np.prod(feature_shape)) * 2
                    total_mem = int(torch.cuda.get_device_properties(self.device).total_memory)
                    feature_device = self.device if est_bytes <= int(0.35 * total_mem) else torch.device("cpu")
                else:
                    feature_device = torch.device("cpu")
            else:
                feature_device = torch.device(cfg.feature_cache_device)

        self.train_model: LiveDiffusionPolicy | ArkTemporalDiffusionPolicy
        self.infer_model: LiveDiffusionPolicy | ArkTemporalDiffusionPolicy
        if cfg.policy_type == "ark":
            ark_policy_cfg = ArkTemporalDiffusionConfig(
                vision=cfg.model,
                ark=cfg.ark,
                seq_len=cfg.seq_len,
                include_prev_action=cfg.include_prev_action,
                ark_include_state=cfg.ark_include_state,
                state_noise_std=cfg.state_noise_std,
                mem_lag_max=cfg.mem_lag_max,
                mem_lag_prob=cfg.mem_lag_prob,
                mem_dropout=cfg.mem_dropout,
                use_current_vis_skip=cfg.use_current_vis_skip,
                grad_checkpoint_vision=cfg.grad_checkpoint_vision,
            )
            self.train_model = ArkTemporalDiffusionPolicy(ark_policy_cfg).to(self.device)
        else:
            self.train_model = LiveDiffusionPolicy(cfg.model).to(self.device)
        self.infer_model = copy.deepcopy(self.train_model).to(self.device).eval()
        for p in self.infer_model.parameters():
            p.requires_grad_(False)

        if cfg.compile_model and self.device.type == "cuda" and self.vision_extractor is None:
            self.train_model.encoder = torch.compile(self.train_model.encoder)  # type: ignore[assignment]
            self.infer_model.encoder = torch.compile(self.infer_model.encoder)  # type: ignore[assignment]

        decay_params: list[torch.nn.Parameter] = []
        no_decay_params: list[torch.nn.Parameter] = []
        for name, param in self.train_model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "bias" in name or "norm" in name or ".w_r." in name or ".w_f." in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": float(cfg.weight_decay)},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=cfg.lr,
        )
        self.buffer = LiveReplayBuffer(
            capacity_steps=cfg.buffer_capacity,
            image_channels=cfg.model.in_channels,
            image_size=cfg.model.image_size,
            state_dim=cfg.model.state_dim,
            action_dim=cfg.model.action_dim,
            chunk_horizon=cfg.model.chunk_horizon,
            seed=cfg.seed,
            feature_shape=feature_shape,
            feature_dtype=torch.float16,
            feature_device=feature_device,
        )

        self._gpu_lock = threading.Lock()
        self._infer_requested = threading.Event()
        self._stop_event = threading.Event()
        self._pause_training = threading.Event()
        self._update_lock = threading.RLock()
        self._training_error: Exception | None = None
        self._published_step = 0
        self._thread: threading.Thread | None = None
        self._infer_stream = torch.cuda.Stream(device=self.device, priority=-1) if self.device.type == "cuda" else None
        self._caches: collections.OrderedDict[str, ArkStackCache] = collections.OrderedDict()
        self._frame_histories: collections.OrderedDict[str, collections.deque[np.ndarray]] = collections.OrderedDict()

        self._start_monotonic = time.monotonic()
        self._last_publish_monotonic = self._start_monotonic
        self._policy_version = 0
        self._grad_steps = 0
        self._last_loss = float("nan")
        self._last_ark_metrics: dict[str, Any] = {}
        self._episodes_since_batch_train = 0
        self._infer_latencies_ms: collections.deque[float] = collections.deque(maxlen=256)
        self._weight_ages_ms: collections.deque[float] = collections.deque(maxlen=256)
        self._step_times: collections.deque[float] = collections.deque(maxlen=128)
        self._ckpt_dir = Path(cfg.checkpoint_dir) if cfg.checkpoint_dir else None

    def _get_or_init_cache_locked(self, session_id: str) -> ArkStackCache:
        assert isinstance(self.infer_model, ArkTemporalDiffusionPolicy)
        cache = self._caches.get(session_id)
        if cache is None:
            cache = self.infer_model.init_cache(batch_size=1, device=self.device)
            self._caches[session_id] = cache
        else:
            self._caches.move_to_end(session_id)
        while len(self._caches) > max(1, self.cfg.max_sessions):
            self._caches.popitem(last=False)
        return cache

    def _get_or_init_frame_history_locked(self, session_id: str) -> collections.deque[np.ndarray]:
        stride = self.vision_extractor.temporal_stride if self.vision_extractor is not None else 0
        hist = self._frame_histories.get(session_id)
        if hist is None:
            hist = collections.deque(maxlen=max(1, stride + 1))
            self._frame_histories[session_id] = hist
        else:
            self._frame_histories.move_to_end(session_id)
        while len(self._frame_histories) > max(1, self.cfg.max_sessions):
            self._frame_histories.popitem(last=False)
        return hist

    def _prepare_live_obs_locked(self, obs_rgb: np.ndarray, session_id: str) -> torch.Tensor:
        frame = np.ascontiguousarray(obs_rgb, dtype=np.uint8)
        if self.vision_extractor is None:
            return torch.from_numpy(frame)
        if self.vision_extractor.temporal_stride > 0:
            hist = self._get_or_init_frame_history_locked(session_id)
            hist.append(frame)
            prev_frame = hist[0]
            return self.vision_extractor.encode_step(frame, prev_frame)
        return self.vision_extractor.encode_step(frame)

    def reset_episode(self, session_id: str = "default") -> dict[str, Any]:
        """Reset/create a fresh Ark episodic memory cache and temporal vision frame window."""
        with self._gpu_lock:
            if self.vision_extractor is not None:
                stride = self.vision_extractor.temporal_stride
                self._frame_histories[session_id] = collections.deque(maxlen=max(1, stride + 1))
                self._frame_histories.move_to_end(session_id)
                while len(self._frame_histories) > max(1, self.cfg.max_sessions):
                    self._frame_histories.popitem(last=False)
            if self.cfg.policy_type == "ark":
                assert isinstance(self.infer_model, ArkTemporalDiffusionPolicy)
                self._caches[session_id] = self.infer_model.init_cache(batch_size=1, device=self.device)
                self._caches.move_to_end(session_id)
                while len(self._caches) > max(1, self.cfg.max_sessions):
                    self._caches.popitem(last=False)
        return {"session_id": session_id, "policy_type": self.cfg.policy_type, "cache_step": 0}

    def start(self) -> None:
        if self.cfg.update_mode == "live" and self._thread is None:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._train_loop, name="live-imitation-learner", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None

    def _publish_weights(self) -> None:
        """Copy latest trained weights into the inference model and bump version."""
        with self._gpu_lock:
            self.infer_model.load_state_dict(self.train_model.state_dict())
            if self._infer_stream is not None:
                self._infer_stream.wait_stream(torch.cuda.current_stream(self.device))
            self._policy_version += 1
            self._published_step = self._grad_steps
            self._last_publish_monotonic = time.monotonic()

    def _train_one_step(self) -> float | None:
        iid_batch: dict[str, torch.Tensor] | None = None
        if self.cfg.policy_type == "ark":
            batch = self.buffer.sample_sequence_batch(
                self.cfg.batch_size,
                self.cfg.seq_len,
                device=self.device,
                new_data_ratio=self.cfg.new_data_ratio,
            )
            if batch is not None and self.cfg.iid_batch_size > 0 and self.cfg.iid_loss_weight > 0.0:
                iid_batch = self.buffer.sample_imitation_batch(
                    self.cfg.iid_batch_size,
                    device=self.device,
                    new_data_ratio=self.cfg.new_data_ratio,
                )
        else:
            batch = self.buffer.sample_imitation_batch(
                self.cfg.batch_size,
                device=self.device,
                new_data_ratio=self.cfg.new_data_ratio,
            )
        if batch is None:
            return None
        t0 = time.perf_counter()
        with self._gpu_lock:
            self.train_model.train()
            self.optimizer.zero_grad(set_to_none=True)
            ark_metrics: dict[str, Any] = {}
            obs_key = "obs_feat" if self.vision_extractor is not None else "obs_rgb"
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                if isinstance(self.train_model, ArkTemporalDiffusionPolicy):
                    loss, ark_metrics = self.train_model.compute_loss(
                        batch[obs_key],
                        batch["obs_state"],
                        batch["actions"],
                        batch["chunk_mask"],
                        batch["valid_mask"],
                        prev_actions=batch["prev_actions"],
                        task_ids=batch["task_ids"],
                        iid_batch=iid_batch,
                        iid_loss_weight=self.cfg.iid_loss_weight,
                    )
                else:
                    loss = self.train_model.compute_loss(
                        batch[obs_key],
                        batch["obs_state"],
                        batch["actions"],
                        batch["chunk_mask"],
                        batch["task_ids"],
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.train_model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            loss_val = float(ark_metrics.get("diffusion_loss", loss.detach().item()))
            if ark_metrics:
                self._last_ark_metrics = ark_metrics
            self._grad_steps += 1
            self._last_loss = loss_val
        self._step_times.append(time.perf_counter() - t0)
        return loss_val

    def train_steps(self, num_steps: int, *, publish_every: int | None = None) -> dict[str, Any]:
        """Run `num_steps` synchronous gradient steps (used by batch/offline modes and unit tests)."""
        with self._update_lock:
            if self._pause_training.is_set():
                raise RuntimeError("Cannot train during frozen evaluation")
            return self._train_steps(num_steps, publish_every or self.cfg.steps_per_block)

    def _train_steps(self, num_steps: int, every: int) -> dict[str, Any]:
        done = 0
        for _ in range(int(num_steps)):
            if self._stop_event.is_set():
                break
            loss = self._train_one_step()
            if loss is None:
                break
            done += 1
            if done % every == 0:
                self._publish_weights()
            if self._ckpt_dir is not None and self.cfg.checkpoint_every_steps > 0:
                if self._grad_steps % self.cfg.checkpoint_every_steps == 0:
                    self.save_checkpoint(self._ckpt_dir / "latest.pt")
        if done > 0 and done % every != 0:
            self._publish_weights()
        return {"steps_run": done, "grad_steps": self._grad_steps, "policy_version": self._policy_version}

    def pause(self) -> None:
        """Drain any in-flight update and publish its weights before acknowledging a probe."""
        self._pause_training.set()
        with self._update_lock:
            self._check_training()
            if self._published_step != self._grad_steps:
                self._publish_weights()

    def resume(self) -> None:
        self._check_training()
        self._pause_training.clear()

    def _check_training(self) -> None:
        if self._training_error is not None:
            raise RuntimeError(f"Live learner failed: {self._training_error}") from self._training_error

    def _train_loop(self) -> None:
        try:
            while not self._stop_event.is_set():
                if self._pause_training.is_set() or self.buffer.imitation_size < self.cfg.min_imitation_steps:
                    self._stop_event.wait(0.01)
                    continue
                if self._infer_requested.is_set():
                    self._stop_event.wait(0.001)
                    continue
                with self._update_lock:
                    if self._pause_training.is_set():
                        continue
                    loss = self._train_one_step()
                    if loss is not None and self._grad_steps - self._published_step >= self.cfg.steps_per_block:
                        self._publish_weights()
                        if self._ckpt_dir and self.cfg.checkpoint_every_steps > 0:
                            if self._grad_steps % self.cfg.checkpoint_every_steps == 0:
                                self.save_checkpoint(self._ckpt_dir / "latest.pt")
                if loss is None:
                    self._stop_event.wait(0.01)
        except Exception as exc:
            self._training_error = exc
            logging.exception("Live learner failed")

    def observe_step(
        self,
        obs_rgb: np.ndarray,
        obs_state: np.ndarray,
        *,
        session_id: str = "default",
        prev_action: np.ndarray | None = None,
        task_id: int = 0,
        routing_override: Any = None,
    ) -> dict[str, Any]:
        """Advance Ark episode memory (and multi-frame vision history) by 1 step without DDIM sampling."""
        if self.cfg.policy_type != "ark":
            if self.vision_extractor is not None and self.vision_extractor.temporal_stride > 0:
                with self._gpu_lock:
                    hist = self._get_or_init_frame_history_locked(session_id)
                    hist.append(np.ascontiguousarray(obs_rgb, dtype=np.uint8))
            return {"policy_type": self.cfg.policy_type, "policy_version": int(self._policy_version)}
        t0 = time.perf_counter()
        self._infer_requested.set()
        try:
            state_t = torch.from_numpy(np.ascontiguousarray(obs_state, dtype=np.float32))
            prev_t = (
                torch.from_numpy(np.ascontiguousarray(prev_action, dtype=np.float32))
                if prev_action is not None
                else None
            )
            override = _decode_routing_override(routing_override)
            with self._gpu_lock:
                assert isinstance(self.infer_model, ArkTemporalDiffusionPolicy)
                ver = self._policy_version
                cache = self._get_or_init_cache_locked(session_id)
                if self._infer_stream is not None:
                    with torch.cuda.stream(self._infer_stream):
                        obs_in = self._prepare_live_obs_locked(obs_rgb, session_id)
                        _, _, _, step_info = self.infer_model.observe_step(
                            obs_in,
                            state_t,
                            cache,
                            prev_action=prev_t,
                            task_id=task_id,
                            routing_override=override,
                        )
                    self._infer_stream.synchronize()
                else:
                    obs_in = self._prepare_live_obs_locked(obs_rgb, session_id)
                    _, _, _, step_info = self.infer_model.observe_step(
                        obs_in,
                        state_t,
                        cache,
                        prev_action=prev_t,
                        task_id=task_id,
                        routing_override=override,
                    )
                carried = cache.carried_scalars()
        finally:
            self._infer_requested.clear()

        return {
            "policy_type": "ark",
            "policy_version": int(ver),
            "kv_retained_frac": float(step_info["kv_retained_frac"]),
            "per_layer_kv_frac": list(step_info["per_layer_kv_frac"]),
            "cache_step": int(step_info["cache_step"]),
            "carried_scalars": carried,
            "infer_ms": float((time.perf_counter() - t0) * 1000.0),
        }

    def infer(
        self,
        obs_rgb: np.ndarray,
        obs_state: np.ndarray,
        *,
        task_id: int = 0,
        num_candidates: int | None = None,
        eta: float | None = None,
        sample_seed: int | None = None,
        session_id: str = "default",
        prev_action: np.ndarray | None = None,
        routing_override: Any = None,
    ) -> dict[str, Any]:
        """Serve one policy query using the latest published weights with high-priority preemption."""
        t0 = time.perf_counter()
        self._infer_requested.set()
        step_info: dict[str, Any] = {}
        carried: dict[str, int] | None = None
        try:
            state_t = torch.from_numpy(np.ascontiguousarray(obs_state, dtype=np.float32))
            prev_t = (
                torch.from_numpy(np.ascontiguousarray(prev_action, dtype=np.float32))
                if prev_action is not None
                else None
            )
            override = _decode_routing_override(routing_override)
            k_cand = num_candidates or self.cfg.num_candidates
            ddim_eta = self.cfg.ddim_eta if eta is None else float(eta)
            generator = None
            if sample_seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(int(sample_seed))
            with self._gpu_lock:
                ver = self._policy_version
                age_ms = (time.monotonic() - self._last_publish_monotonic) * 1000.0
                if isinstance(self.infer_model, ArkTemporalDiffusionPolicy):
                    cache = self._get_or_init_cache_locked(session_id)
                    if self._infer_stream is not None:
                        with torch.cuda.stream(self._infer_stream):
                            obs_in = self._prepare_live_obs_locked(obs_rgb, session_id)
                            chunk, chunk_std, _, step_info = self.infer_model.sample_chunks_step(
                                obs_in,
                                state_t,
                                cache,
                                prev_action=prev_t,
                                task_id=task_id,
                                num_candidates=k_cand,
                                eta=ddim_eta,
                                generator=generator,
                                routing_override=override,
                            )
                        self._infer_stream.synchronize()
                    else:
                        obs_in = self._prepare_live_obs_locked(obs_rgb, session_id)
                        chunk, chunk_std, _, step_info = self.infer_model.sample_chunks_step(
                            obs_in,
                            state_t,
                            cache,
                            prev_action=prev_t,
                            task_id=task_id,
                            num_candidates=k_cand,
                            eta=ddim_eta,
                            generator=generator,
                            routing_override=override,
                        )
                    carried = cache.carried_scalars()
                else:
                    if self._infer_stream is not None:
                        with torch.cuda.stream(self._infer_stream):
                            obs_in = self._prepare_live_obs_locked(obs_rgb, session_id)
                            chunk, chunk_std, _ = self.infer_model.sample_chunks(
                                obs_in,
                                state_t,
                                task_id=task_id,
                                num_candidates=k_cand,
                                eta=ddim_eta,
                                generator=generator,
                            )
                        self._infer_stream.synchronize()
                    else:
                        obs_in = self._prepare_live_obs_locked(obs_rgb, session_id)
                        chunk, chunk_std, _ = self.infer_model.sample_chunks(
                            obs_in,
                            state_t,
                            task_id=task_id,
                            num_candidates=k_cand,
                            eta=ddim_eta,
                            generator=generator,
                        )
        finally:
            self._infer_requested.clear()

        lat_ms = (time.perf_counter() - t0) * 1000.0
        self._infer_latencies_ms.append(lat_ms)
        if not self._pause_training.is_set() and self._policy_version > 0:
            self._weight_ages_ms.append(age_ms)
        out: dict[str, Any] = {
            "action_chunk": chunk.astype(np.float32),
            "chunk_std": float(chunk_std),
            "policy_version": int(ver),
            "weight_age_ms": float(age_ms),
            "infer_ms": float(lat_ms),
        }
        if step_info:
            out["kv_retained_frac"] = float(step_info["kv_retained_frac"])
            out["per_layer_kv_frac"] = list(step_info["per_layer_kv_frac"])
            out["cache_step"] = int(step_info["cache_step"])
            out["carried_scalars"] = carried
        return out

    def commit_episode(self, req: dict[str, Any]) -> dict[str, Any]:
        """Ingest one completed episode; in `batch` mode trigger a retraining round on schedule."""
        ep = EpisodePayload(
            frames=np.asarray(req["frames"], dtype=np.uint8),
            states=np.asarray(req["states"], dtype=np.float32),
            actions=np.asarray(req["actions"], dtype=np.float32),
            intervened=np.asarray(req["intervened"], dtype=np.bool_),
            success=bool(req["success"]),
            task_id=int(req.get("task_id", 0)),
            is_offline=self.cfg.update_mode == "offline" or bool(req.get("is_offline", False)),
        )
        ep_feats: torch.Tensor | None = None
        if self.vision_extractor is not None:
            with self._gpu_lock:
                ep_feats = self.vision_extractor.encode_episode(
                    ep.frames,
                    batch_size=self.cfg.vision_encode_batch_size,
                    out_device=self.buffer.feature_device,
                )
        added = self.buffer.add_episode(ep, features=ep_feats)
        batch_trained = 0
        if self.cfg.update_mode == "batch" and not ep.is_offline:
            self._episodes_since_batch_train += 1
            if (
                self._episodes_since_batch_train >= self.cfg.batch_collect_episodes
                and self.buffer.imitation_size >= self.cfg.min_imitation_steps
            ):
                res = self.train_steps(self.cfg.batch_train_steps)
                batch_trained = int(res["steps_run"])
                self._episodes_since_batch_train = 0
        return {**added, "batch_steps_trained": batch_trained, "policy_version": self._policy_version}

    def status(self) -> dict[str, Any]:
        self._check_training()
        buf = self.buffer.stats()
        med_step_s = float(np.median(self._step_times)) if self._step_times else 0.0
        out: dict[str, Any] = {
            **buf,
            "policy_type": self.cfg.policy_type,
            "backbone": self.cfg.model.backbone,
            "uses_frozen_vision": self.vision_extractor is not None,
            "feature_cache_device": str(self.buffer.feature_device) if self.buffer.has_features else None,
            "update_mode": self.cfg.update_mode,
            "device": str(self.device),
            "grad_steps": self._grad_steps,
            "policy_version": self._policy_version,
            "train_loss": None if np.isnan(self._last_loss) else float(self._last_loss),
            "steps_per_sec": (1.0 / med_step_s) if med_step_s > 0.0 else 0.0,
            "median_infer_ms": float(np.median(self._infer_latencies_ms)) if self._infer_latencies_ms else 0.0,
            "median_weight_age_ms": float(np.median(self._weight_ages_ms)) if self._weight_ages_ms else 0.0,
            "wall_seconds": time.monotonic() - self._start_monotonic,
            "paused": self._pause_training.is_set(),
        }
        if self.cfg.policy_type == "ark":
            out["ark_routing_mode"] = self.cfg.ark.routing_mode
            out["target_linear_frac"] = float(self.cfg.ark.target_linear_frac)
            out["ark_async_shift"] = int(self.cfg.ark.async_shift)
            out["ark_async_mode"] = str(self.cfg.ark.async_mode)
            if self._last_ark_metrics:
                out["ark"] = dict(self._last_ark_metrics)
        return out

    def save_checkpoint(self, path: str | Path, *, include_buffer: bool = True) -> Path:
        """Atomically persist full resumable training state (weights + optimizer + optional buffer)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + f".tmp.{os.getpid()}")
        with self._gpu_lock:
            payload: dict[str, Any] = {
                "policy_type": self.cfg.policy_type,
                "model_cfg": self.cfg.model.to_dict(),
                "model_state": portable_state(
                    {k: v.detach().to("cpu", copy=True) for k, v in self.train_model.state_dict().items()}
                ),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
                "episodes_since_batch_train": self._episodes_since_batch_train,
                "optimizer_state": copy.deepcopy(self.optimizer.state_dict()),
                "grad_steps": self._grad_steps,
                "policy_version": self._policy_version,
                "last_loss": self._last_loss,
                "wall_seconds": time.monotonic() - self._start_monotonic,
            }
            if isinstance(self.train_model, ArkTemporalDiffusionPolicy):
                payload["ark_policy_cfg"] = self.train_model.cfg.to_dict()
                payload["last_ark_metrics"] = dict(self._last_ark_metrics)
        # Serialize replay buffer outside `_gpu_lock` (buffer holds its own lock) so inference never stalls
        if include_buffer:
            payload["buffer"] = self.buffer.state_dict()
        torch.save(payload, tmp)
        os.replace(tmp, out)
        return out

    @classmethod
    def frozen_checkpoint(cls, path: str | Path, *, device: str = "cpu") -> LiveLearnerEngine:
        """Restore only the evaluated architecture and weights. No optimizer, RNG or replay restore."""
        saved = torch.load(path, map_location="cpu", weights_only=True)
        kind = saved["policy_type"]
        settings = LiveLearnerConfig(
            model=LiveDiffusionConfig.from_dict(saved["model_cfg"]),
            policy_type=kind,
            update_mode="offline",
            device=device,
            buffer_capacity=128,
            checkpoint_every_steps=0,
        )
        if kind == "ark":
            cfg = ArkTemporalDiffusionConfig.from_dict(saved["ark_policy_cfg"])
            if cfg.vision != settings.model:
                raise ValueError("Saved vision and memory configurations disagree")
            settings.ark = cfg.ark
            settings.seq_len = cfg.seq_len
            settings.include_prev_action = cfg.include_prev_action
            settings.ark_include_state = cfg.ark_include_state
            settings.use_current_vis_skip = cfg.use_current_vis_skip
        engine = cls(settings)
        engine.pause()
        load_policy_state(engine.train_model, saved["model_state"])
        load_policy_state(engine.infer_model, saved["model_state"])
        engine._policy_version = int(saved["policy_version"])
        engine._grad_steps = engine._published_step = int(saved["grad_steps"])
        if engine._infer_stream is not None:
            engine._infer_stream.wait_stream(torch.cuda.current_stream(engine.device))
        return engine

    def load_checkpoint(self, path: str | Path, *, load_buffer: bool = True) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        with self._gpu_lock:
            load_policy_state(self.train_model, ckpt["model_state"])
            load_policy_state(self.infer_model, ckpt["model_state"])
            if "optimizer_state" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer_state"])
            self._grad_steps = int(ckpt.get("grad_steps", 0))
            self._published_step = self._grad_steps
            self._episodes_since_batch_train = int(ckpt.get("episodes_since_batch_train", 0))
            if "torch_rng" in ckpt:
                torch.set_rng_state(ckpt["torch_rng"])
            if self.device.type == "cuda" and ckpt.get("cuda_rng") is not None:
                torch.cuda.set_rng_state(ckpt["cuda_rng"], self.device)
            self._policy_version = int(ckpt.get("policy_version", 0))
            self._last_loss = float(ckpt.get("last_loss", float("nan")))
            if "last_ark_metrics" in ckpt:
                self._last_ark_metrics = dict(ckpt["last_ark_metrics"])
            self._caches.clear()
            self._frame_histories.clear()
            self._last_publish_monotonic = time.monotonic()
        if load_buffer and "buffer" in ckpt:
            self.buffer.load_state_dict(ckpt["buffer"])
            if self.vision_extractor is not None:
                with self._gpu_lock:
                    extractor = self.vision_extractor
                    self.buffer.reencode_features(
                        lambda f: extractor.encode_episode(
                            f,
                            batch_size=self.cfg.vision_encode_batch_size,
                            out_device=self.buffer.feature_device,
                        )
                    )
        return {"grad_steps": self._grad_steps, "policy_version": self._policy_version}


def make_live_learner_handler(engine: LiveLearnerEngine):
    """Build an RPC handler exposing `infer`, `commit_episode`, `train_steps`, `status`, and checkpointing."""

    def handle(req: dict[str, Any]) -> dict[str, Any]:
        mtype = req.get("type", "infer")
        if mtype == "ping":
            return {"ok": True, "type": "ping"}
        if mtype == "reset_episode":
            return {"ok": True, "type": "reset_episode", **engine.reset_episode(str(req.get("session_id", "default")))}
        if mtype == "observe_step":
            out = engine.observe_step(
                req["obs_rgb"],
                req["obs_state"],
                session_id=str(req.get("session_id", "default")),
                prev_action=req.get("prev_action"),
                task_id=int(req.get("task_id", 0)),
                routing_override=req.get("routing_override"),
            )
            return {"ok": True, "type": "observe_step", **out}
        if mtype == "infer":
            out = engine.infer(
                req["obs_rgb"],
                req["obs_state"],
                task_id=int(req.get("task_id", 0)),
                num_candidates=req.get("num_candidates"),
                eta=req.get("eta"),
                sample_seed=req.get("sample_seed"),
                session_id=str(req.get("session_id", "default")),
                prev_action=req.get("prev_action"),
                routing_override=req.get("routing_override"),
            )
            return {"ok": True, "type": "infer", **out}
        if mtype == "commit_episode":
            return {"ok": True, "type": "commit_episode", **engine.commit_episode(req)}
        if mtype == "train_steps":
            return {"ok": True, "type": "train_steps", **engine.train_steps(int(req["steps"]))}
        if mtype == "status":
            return {"ok": True, "type": "status", **engine.status()}
        if mtype == "pause":
            engine.pause()
            return {"ok": True, "type": "pause", "paused": True}
        if mtype == "resume":
            engine.resume()
            return {"ok": True, "type": "resume", "paused": False}
        if mtype == "checkpoint":
            saved = engine.save_checkpoint(req["path"], include_buffer=bool(req.get("include_buffer", True)))
            return {"ok": True, "type": "checkpoint", "path": str(saved), "grad_steps": engine._grad_steps}
        if mtype == "load_checkpoint":
            res = engine.load_checkpoint(req["path"], load_buffer=bool(req.get("load_buffer", True)))
            return {"ok": True, "type": "load_checkpoint", **res}
        raise ValueError(f"Unsupported live_learner RPC type: {mtype!r}")

    return handle


def run_benchmark(cfg: LiveLearnerConfig, *, steps: int = 50, infer_queries: int = 20) -> dict[str, float]:
    """Measure training step throughput and concurrent inference latency on synthetic data."""
    engine = LiveLearnerEngine(cfg)
    rng = np.random.default_rng(cfg.seed)
    c, h = cfg.model.in_channels, cfg.model.image_size
    for _ in range(4):
        t = max(40, cfg.seq_len if cfg.policy_type == "ark" else 40)
        engine.commit_episode(
            {
                "frames": rng.integers(0, 255, size=(t, c, h, h), dtype=np.uint8),
                "states": rng.standard_normal((t, 8)).astype(np.float32) * 0.1,
                "actions": rng.standard_normal((t, 7)).astype(np.float32) * 0.01,
                "intervened": np.ones(t, dtype=np.bool_),
                "success": True,
            }
        )
    # Warmup compile/cuDNN
    engine.train_steps(5)
    t0 = time.perf_counter()
    engine.train_steps(steps)
    train_s = time.perf_counter() - t0
    obs_rgb = rng.integers(0, 255, size=(c, h, h), dtype=np.uint8)
    obs_state = np.zeros(8, dtype=np.float32)
    if cfg.policy_type == "ark":
        engine.reset_episode("bench")
    lats = [engine.infer(obs_rgb, obs_state, session_id="bench")["infer_ms"] for _ in range(infer_queries)]
    out: dict[str, float] = {
        "train_steps_per_sec": steps / max(train_s, 1e-6),
        "ms_per_train_step": 1000.0 * train_s / max(steps, 1),
        "median_infer_ms": float(np.median(lats)),
        "p95_infer_ms": float(np.percentile(lats, 95)),
    }
    if cfg.policy_type == "ark" and engine._last_ark_metrics:
        out["realized_linear_frac"] = float(engine._last_ark_metrics["realized_linear_frac"])
    return out


def build_argparser() -> argparse.ArgumentParser:
    p = add_rpc_args(
        argparse.ArgumentParser(description="Concurrent Human-Free Live Imitation learner & RPC server"),
        default_port=10099,
        batch=False,
        idle_timeout=3600,
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--policy-type", default="markov", choices=["markov", "ark"])
    p.add_argument("--backbone", default="resnet34", choices=list(ALL_BACKBONES))
    p.add_argument("--vision-model-id", default=None)
    p.add_argument("--spatial-keypoint-channels", type=int, default=96)
    p.add_argument("--feat-noise-std", type=float, default=0.02)
    p.add_argument("--patch-dropout", type=float, default=0.05)
    p.add_argument("--feature-cache-device", default="auto")
    p.add_argument("--vision-encode-batch-size", type=int, default=32)
    p.add_argument("--in-channels", type=int, default=3)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--chunk-horizon", type=int, default=5)
    p.add_argument("--execute-steps", type=int, default=3)
    p.add_argument("--num-tasks", type=int, default=1)
    p.add_argument("--seq-len", type=int, default=32)
    p.add_argument("--iid-batch-size", type=int, default=128)
    p.add_argument("--iid-loss-weight", type=float, default=0.5)
    p.add_argument("--ark-d-model", type=int, default=256)
    p.add_argument("--ark-layers", type=int, default=3)
    p.add_argument("--ark-heads", type=int, default=8)
    p.add_argument("--ark-kv-groups", type=int, default=2)
    p.add_argument("--ark-lora-rank", type=int, default=16)
    p.add_argument(
        "--ark-routing-mode",
        default="learned",
        choices=["learned", "all_kv", "all_linear", "random_budget", "periodic_budget"],
    )
    p.add_argument("--ark-target-linear-frac", type=float, default=0.85)
    p.add_argument("--ark-approx-weight", type=float, default=2.0)
    p.add_argument("--ark-budget-lr", type=float, default=0.05)
    p.add_argument("--ark-async-shift", type=int, default=0)
    p.add_argument("--ark-async-mode", default="exp_only", choices=["exp_only", "full_mixer"])
    p.add_argument("--ark-async-layers", type=int, nargs="*", default=None)
    p.add_argument("--include-prev-action", action="store_true")
    p.add_argument("--ark-include-state", action="store_true")
    p.add_argument("--state-noise-std", type=float, default=0.02)
    p.add_argument("--mem-lag-max", type=int, default=32)
    p.add_argument("--mem-lag-prob", type=float, default=0.75)
    p.add_argument("--mem-dropout", type=float, default=0.1)
    p.add_argument("--no-current-vis-skip", action="store_true")
    p.add_argument("--grad-checkpoint-vision", action="store_true")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--steps-per-block", type=int, default=5)
    p.add_argument("--min-imitation-steps", type=int, default=16)
    p.add_argument("--buffer-capacity", type=int, default=50_000)
    p.add_argument("--new-data-ratio", type=float, default=None)
    p.add_argument("--update-mode", default="live", choices=["live", "batch", "offline"])
    p.add_argument("--batch-collect-episodes", type=int, default=10)
    p.add_argument("--batch-train-steps", type=int, default=250)
    p.add_argument("--use-bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--checkpoint-every-steps", type=int, default=2000)
    p.add_argument("--resume-from", default=None)
    p.add_argument("--start-paused", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--benchmark", action="store_true")
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_argparser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, force=True)
    enable_tf32(args.tf32)

    cfg = LiveLearnerConfig(
        model=LiveDiffusionConfig(
            image_size=args.image_size,
            in_channels=args.in_channels,
            chunk_horizon=args.chunk_horizon,
            execute_steps=args.execute_steps,
            backbone=args.backbone,
            num_tasks=args.num_tasks,
            vision_model_id=args.vision_model_id,
            spatial_keypoint_channels=args.spatial_keypoint_channels,
            feat_noise_std=args.feat_noise_std,
            patch_dropout=args.patch_dropout,
        ),
        policy_type=args.policy_type,
        ark=ArkConfig(
            d_model=args.ark_d_model,
            num_layers=args.ark_layers,
            num_heads=args.ark_heads,
            num_kv_groups=args.ark_kv_groups,
            lora_rank=args.ark_lora_rank,
            routing_mode=args.ark_routing_mode,
            target_linear_frac=args.ark_target_linear_frac,
            approx_loss_weight=args.ark_approx_weight,
            budget_lr=args.ark_budget_lr,
            async_shift=args.ark_async_shift,
            async_mode=args.ark_async_mode,
            async_layers=tuple(args.ark_async_layers) if args.ark_async_layers is not None else None,
        ),
        seq_len=args.seq_len,
        iid_batch_size=args.iid_batch_size,
        iid_loss_weight=args.iid_loss_weight,
        include_prev_action=args.include_prev_action,
        ark_include_state=args.ark_include_state,
        state_noise_std=args.state_noise_std,
        mem_lag_max=args.mem_lag_max,
        mem_lag_prob=args.mem_lag_prob,
        mem_dropout=args.mem_dropout,
        use_current_vis_skip=not args.no_current_vis_skip,
        grad_checkpoint_vision=args.grad_checkpoint_vision,
        device=args.device,
        use_bf16=args.use_bf16,
        compile_model=args.compile,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        steps_per_block=args.steps_per_block,
        min_imitation_steps=args.min_imitation_steps,
        buffer_capacity=args.buffer_capacity,
        new_data_ratio=args.new_data_ratio,
        update_mode=args.update_mode,
        batch_collect_episodes=args.batch_collect_episodes,
        batch_train_steps=args.batch_train_steps,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every_steps=args.checkpoint_every_steps,
        feature_cache_device=args.feature_cache_device,
        vision_encode_batch_size=args.vision_encode_batch_size,
        seed=args.seed,
    )
    if args.benchmark:
        res = run_benchmark(cfg)
        extra = f", lin={res['realized_linear_frac'] * 100:.1f}%" if "realized_linear_frac" in res else ""
        print(
            f"LiveLearner benchmark ({cfg.policy_type}/{cfg.model.backbone}, bs={cfg.batch_size}, "
            f"seq={cfg.seq_len if cfg.policy_type == 'ark' else 1}, device={cfg.device}): "
            f"{res['train_steps_per_sec']:.1f} steps/s ({res['ms_per_train_step']:.1f} ms/step), "
            f"infer median={res['median_infer_ms']:.2f} ms, p95={res['p95_infer_ms']:.2f} ms{extra}"
        )
        return

    engine = LiveLearnerEngine(cfg)
    if args.resume_from:
        info = engine.load_checkpoint(args.resume_from)
        logging.info("Resumed LiveLearnerEngine from %s (%s)", args.resume_from, info)
    if args.start_paused:
        engine.pause()
    engine.start()
    try:
        RpcServer(
            handler=make_live_learner_handler(engine),
            host=args.host,
            port=args.port,
            unix_socket=args.unix_socket,
            use_shm=False if args.no_shm else None,
            metadata={"service": "live_learner", "update_mode": cfg.update_mode, "model": cfg.model.to_dict()},
            idle_timeout=args.idle_timeout,
        ).serve_forever()
    finally:
        engine.stop()


if __name__ == "__main__":
    main()
