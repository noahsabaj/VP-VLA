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
from typing import Any

import numpy as np
import torch

from vpvla.live.buffer import EpisodePayload, LiveReplayBuffer
from vpvla.live.network import LiveDiffusionConfig, LiveDiffusionPolicy
from vpvla.services.rpc import RpcServer, add_rpc_args, enable_tf32


@dataclass
class LiveLearnerConfig:
    """Training, concurrency, and ablation settings for `LiveLearnerEngine`."""

    model: LiveDiffusionConfig = field(default_factory=LiveDiffusionConfig)
    device: str = "cuda"
    use_bf16: bool = True
    compile_model: bool = False
    batch_size: int = 256
    lr: float = 3e-4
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
    checkpoint_every_steps: int = 500
    seed: int = 0


class LiveLearnerEngine:
    """Owns the live training model, inference model snapshot, replay buffer, and learner thread."""

    def __init__(self, cfg: LiveLearnerConfig) -> None:
        if cfg.update_mode not in ("live", "batch", "offline"):
            raise ValueError(f"Unsupported update_mode {cfg.update_mode!r}; expected live | batch | offline")
        self.cfg = cfg
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.device = torch.device(cfg.device if (cfg.device != "cuda" or torch.cuda.is_available()) else "cpu")
        self.use_amp = bool(cfg.use_bf16 and self.device.type == "cuda")

        self.train_model = LiveDiffusionPolicy(cfg.model).to(self.device)
        self.infer_model = copy.deepcopy(self.train_model).to(self.device).eval()
        for p in self.infer_model.parameters():
            p.requires_grad_(False)

        if cfg.compile_model and self.device.type == "cuda":
            self.train_model.encoder = torch.compile(self.train_model.encoder)  # type: ignore[assignment]
            self.infer_model.encoder = torch.compile(self.infer_model.encoder)  # type: ignore[assignment]

        self.optimizer = torch.optim.Adam(self.train_model.parameters(), lr=cfg.lr)
        self.buffer = LiveReplayBuffer(
            capacity_steps=cfg.buffer_capacity,
            image_channels=cfg.model.in_channels,
            image_size=cfg.model.image_size,
            state_dim=cfg.model.state_dim,
            action_dim=cfg.model.action_dim,
            chunk_horizon=cfg.model.chunk_horizon,
            seed=cfg.seed,
        )

        self._gpu_lock = threading.Lock()
        self._infer_requested = threading.Event()
        self._stop_event = threading.Event()
        self._pause_training = threading.Event()
        self._thread: threading.Thread | None = None
        self._infer_stream = torch.cuda.Stream(device=self.device, priority=-1) if self.device.type == "cuda" else None

        self._start_monotonic = time.monotonic()
        self._last_publish_monotonic = self._start_monotonic
        self._policy_version = 0
        self._grad_steps = 0
        self._last_loss = float("nan")
        self._episodes_since_batch_train = 0
        self._infer_latencies_ms: collections.deque[float] = collections.deque(maxlen=256)
        self._weight_ages_ms: collections.deque[float] = collections.deque(maxlen=256)
        self._step_times: collections.deque[float] = collections.deque(maxlen=128)
        self._ckpt_dir = Path(cfg.checkpoint_dir) if cfg.checkpoint_dir else None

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
            self._policy_version += 1
            self._last_publish_monotonic = time.monotonic()

    def _train_one_step(self) -> float | None:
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
            with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=self.use_amp):
                loss = self.train_model.compute_loss(
                    batch["obs_rgb"],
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
            loss_val = float(loss.detach().item())
            self._grad_steps += 1
            self._last_loss = loss_val
        self._step_times.append(time.perf_counter() - t0)
        return loss_val

    def train_steps(self, num_steps: int, *, publish_every: int | None = None) -> dict[str, Any]:
        """Run `num_steps` synchronous gradient steps (used by batch/offline modes and unit tests)."""
        every = publish_every or self.cfg.steps_per_block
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

    def _train_loop(self) -> None:
        block_steps = 0
        while not self._stop_event.is_set():
            if self._pause_training.is_set() or self.buffer.imitation_size < self.cfg.min_imitation_steps:
                time.sleep(0.01)
                continue
            # Yield cleanly whenever an inference call is waiting so inference latency stays low
            if self._infer_requested.is_set():
                time.sleep(0.001)
                continue
            loss = self._train_one_step()
            if loss is None:
                time.sleep(0.01)
                continue
            block_steps += 1
            if block_steps >= self.cfg.steps_per_block:
                self._publish_weights()
                block_steps = 0
                if self._ckpt_dir is not None and self.cfg.checkpoint_every_steps > 0:
                    if self._grad_steps % self.cfg.checkpoint_every_steps == 0:
                        self.save_checkpoint(self._ckpt_dir / "latest.pt")

    def infer(
        self,
        obs_rgb: np.ndarray,
        obs_state: np.ndarray,
        *,
        task_id: int = 0,
        num_candidates: int | None = None,
        eta: float | None = None,
    ) -> dict[str, Any]:
        """Serve one policy query using the latest published weights with high-priority preemption."""
        t0 = time.perf_counter()
        self._infer_requested.set()
        try:
            rgb_t = torch.from_numpy(np.ascontiguousarray(obs_rgb, dtype=np.uint8))
            state_t = torch.from_numpy(np.ascontiguousarray(obs_state, dtype=np.float32))
            with self._gpu_lock:
                ver = self._policy_version
                age_ms = (time.monotonic() - self._last_publish_monotonic) * 1000.0
                if self._infer_stream is not None:
                    with torch.cuda.stream(self._infer_stream):
                        chunk, chunk_std, _ = self.infer_model.sample_chunks(
                            rgb_t,
                            state_t,
                            task_id=task_id,
                            num_candidates=num_candidates or self.cfg.num_candidates,
                            eta=self.cfg.ddim_eta if eta is None else float(eta),
                        )
                    self._infer_stream.synchronize()
                else:
                    chunk, chunk_std, _ = self.infer_model.sample_chunks(
                        rgb_t,
                        state_t,
                        task_id=task_id,
                        num_candidates=num_candidates or self.cfg.num_candidates,
                        eta=self.cfg.ddim_eta if eta is None else float(eta),
                    )
        finally:
            self._infer_requested.clear()

        lat_ms = (time.perf_counter() - t0) * 1000.0
        self._infer_latencies_ms.append(lat_ms)
        if not self._pause_training.is_set() and self._policy_version > 0:
            self._weight_ages_ms.append(age_ms)
        return {
            "action_chunk": chunk.astype(np.float32),
            "chunk_std": float(chunk_std),
            "policy_version": int(ver),
            "weight_age_ms": float(age_ms),
            "infer_ms": float(lat_ms),
        }

    def commit_episode(self, req: dict[str, Any]) -> dict[str, Any]:
        """Ingest one completed episode; in `batch` mode trigger a retraining round on schedule."""
        ep = EpisodePayload(
            frames=np.asarray(req["frames"], dtype=np.uint8),
            states=np.asarray(req["states"], dtype=np.float32),
            actions=np.asarray(req["actions"], dtype=np.float32),
            intervened=np.asarray(req["intervened"], dtype=np.bool_),
            success=bool(req["success"]),
            task_id=int(req.get("task_id", 0)),
            is_offline=bool(req.get("is_offline", False)),
        )
        added = self.buffer.add_episode(ep)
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
        buf = self.buffer.stats()
        med_step_s = float(np.median(self._step_times)) if self._step_times else 0.0
        return {
            **buf,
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

    def save_checkpoint(self, path: str | Path, *, include_buffer: bool = True) -> Path:
        """Atomically persist full resumable training state (weights + optimizer + optional buffer)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + f".tmp.{os.getpid()}")
        with self._gpu_lock:
            payload: dict[str, Any] = {
                "model_cfg": self.cfg.model.to_dict(),
                "model_state": {k: v.detach().cpu() for k, v in self.train_model.state_dict().items()},
                "optimizer_state": self.optimizer.state_dict(),
                "grad_steps": self._grad_steps,
                "policy_version": self._policy_version,
                "last_loss": self._last_loss,
                "wall_seconds": time.monotonic() - self._start_monotonic,
            }
            if include_buffer:
                payload["buffer"] = self.buffer.state_dict()
        torch.save(payload, tmp)
        os.replace(tmp, out)
        return out

    def load_checkpoint(self, path: str | Path, *, load_buffer: bool = True) -> dict[str, Any]:
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        with self._gpu_lock:
            self.train_model.load_state_dict(ckpt["model_state"])
            self.infer_model.load_state_dict(ckpt["model_state"])
            if "optimizer_state" in ckpt:
                self.optimizer.load_state_dict(ckpt["optimizer_state"])
            self._grad_steps = int(ckpt.get("grad_steps", 0))
            self._policy_version = int(ckpt.get("policy_version", 0))
            self._last_loss = float(ckpt.get("last_loss", float("nan")))
            self._last_publish_monotonic = time.monotonic()
        if load_buffer and "buffer" in ckpt:
            self.buffer.load_state_dict(ckpt["buffer"])
        return {"grad_steps": self._grad_steps, "policy_version": self._policy_version}


def make_live_learner_handler(engine: LiveLearnerEngine):
    """Build an RPC handler exposing `infer`, `commit_episode`, `train_steps`, `status`, and checkpointing."""

    def handle(req: dict[str, Any]) -> dict[str, Any]:
        mtype = req.get("type", "infer")
        if mtype == "ping":
            return {"ok": True, "type": "ping"}
        if mtype == "infer":
            out = engine.infer(
                req["obs_rgb"],
                req["obs_state"],
                task_id=int(req.get("task_id", 0)),
                num_candidates=req.get("num_candidates"),
                eta=req.get("eta"),
            )
            return {"ok": True, "type": "infer", **out}
        if mtype == "commit_episode":
            return {"ok": True, "type": "commit_episode", **engine.commit_episode(req)}
        if mtype == "train_steps":
            return {"ok": True, "type": "train_steps", **engine.train_steps(int(req["steps"]))}
        if mtype == "status":
            return {"ok": True, "type": "status", **engine.status()}
        if mtype == "pause":
            engine._pause_training.set()
            return {"ok": True, "type": "pause", "paused": True}
        if mtype == "resume":
            engine._pause_training.clear()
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
        t = 40
        engine.buffer.add_episode(
            EpisodePayload(
                frames=rng.integers(0, 255, size=(t, c, h, h), dtype=np.uint8),
                states=rng.standard_normal((t, 8)).astype(np.float32) * 0.1,
                actions=rng.standard_normal((t, 7)).astype(np.float32) * 0.01,
                intervened=np.ones(t, dtype=np.bool_),
                success=True,
            )
        )
    # Warmup compile/cuDNN
    engine.train_steps(5)
    t0 = time.perf_counter()
    engine.train_steps(steps)
    train_s = time.perf_counter() - t0
    obs_rgb = rng.integers(0, 255, size=(c, h, h), dtype=np.uint8)
    obs_state = np.zeros(8, dtype=np.float32)
    lats = [engine.infer(obs_rgb, obs_state)["infer_ms"] for _ in range(infer_queries)]
    return {
        "train_steps_per_sec": steps / max(train_s, 1e-6),
        "ms_per_train_step": 1000.0 * train_s / max(steps, 1),
        "median_infer_ms": float(np.median(lats)),
        "p95_infer_ms": float(np.percentile(lats, 95)),
    }


def build_argparser() -> argparse.ArgumentParser:
    p = add_rpc_args(
        argparse.ArgumentParser(description="Concurrent Human-Free Live Imitation learner & RPC server"),
        default_port=10099,
        batch=False,
        idle_timeout=3600,
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--backbone", default="resnet34", choices=["tiny", "resnet18", "resnet34"])
    p.add_argument("--in-channels", type=int, default=3)
    p.add_argument("--image-size", type=int, default=128)
    p.add_argument("--chunk-horizon", type=int, default=5)
    p.add_argument("--execute-steps", type=int, default=3)
    p.add_argument("--num-tasks", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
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
    p.add_argument("--checkpoint-every-steps", type=int, default=500)
    p.add_argument("--resume-from", default=None)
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
        ),
        device=args.device,
        use_bf16=args.use_bf16,
        compile_model=args.compile,
        batch_size=args.batch_size,
        lr=args.lr,
        steps_per_block=args.steps_per_block,
        min_imitation_steps=args.min_imitation_steps,
        buffer_capacity=args.buffer_capacity,
        new_data_ratio=args.new_data_ratio,
        update_mode=args.update_mode,
        batch_collect_episodes=args.batch_collect_episodes,
        batch_train_steps=args.batch_train_steps,
        checkpoint_dir=args.checkpoint_dir,
        checkpoint_every_steps=args.checkpoint_every_steps,
        seed=args.seed,
    )
    if args.benchmark:
        res = run_benchmark(cfg)
        print(
            f"LiveLearner benchmark ({cfg.model.backbone}, bs={cfg.batch_size}, device={cfg.device}): "
            f"{res['train_steps_per_sec']:.1f} steps/s ({res['ms_per_train_step']:.1f} ms/step), "
            f"infer median={res['median_infer_ms']:.2f} ms, p95={res['p95_infer_ms']:.2f} ms"
        )
        return

    engine = LiveLearnerEngine(cfg)
    if args.resume_from:
        info = engine.load_checkpoint(args.resume_from)
        logging.info("Resumed LiveLearnerEngine from %s (%s)", args.resume_from, info)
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
