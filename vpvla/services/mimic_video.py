"""mimic-video policy RPC server and client with T5 prompt caching, dynamic batching, and SHM/Unix IPC.

Wraps mimic-video's `VAMInference` class with per-episode sessions sharing one loaded backbone:
- Caches T5-XXL `encode_prompt()` embeddings per prompt string on GPU (eliminating repeated
  11B CPU<->GPU offloads + gc.collect() on every 5-step action chunk — bit-for-bit identical!).
- Dynamically micro-batches concurrent `new_chunk` calls from K workers into one batched
  `Video2World2ActionPipeline` forward pass when `B > 1` is supported (falling back cleanly to
  per-session `step()` otherwise), while serving buffered chunk steps immediately on CPU.
- Exposes `--execute`, `--action-steps` (updating both `num_denoising_steps` and `dt`),
  `--tf32`, `--compile`, `--unix-socket`, and `--max-batch-size`.
"""

from __future__ import annotations

import argparse
import collections
import copy
import logging
import os
import time
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from vpvla.sim.timing import METER, ModelMeter

from .rpc import RpcClient, RpcServer

VIDEO_MODEL = "v2w_bridge_lora_rank256_lr1.778e-04_bsz64_iter_000070043_fused"
EXPERIMENT = f"w2a_bridge_{VIDEO_MODEL}_lr1.000e-04_layer20_bsz256"
ACTION_ITERATION = "iter_000014112"
ACTION_KEYS = ("world_vector", "rot_axangle", "gripper", "terminate_episode")
CONTROL_MODE = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"
GRIPPER_CLOSED, GRIPPER_OPEN = 0.015, 0.037


def scale_gripper_opening(finger_mean: float) -> float:
    """Scale WidowX finger mean joint position into mimic-video's [0, 1] gripper opening."""
    return float((finger_mean - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED))


def install_prompt_cache(loaded: Any, max_entries: int = 256) -> dict[str, Any]:
    """Wrap `video2world_pipeline.encode_prompt` with a bounded LRU cache to skip repeated T5-XXL runs."""
    model = getattr(loaded, "model", None)
    v2w = getattr(model, "video2world_pipeline", None)
    if v2w is None or not hasattr(v2w, "encode_prompt"):
        return {"installed": False}
    orig_encode = v2w.encode_prompt
    cache: collections.OrderedDict[tuple[Any, Any, bool], Any] = collections.OrderedDict()
    stats = {"installed": True, "hits": 0, "misses": 0}

    def cached_encode_prompt(prompts: str | list[str], max_length: int | None = None, return_mask: bool = False) -> Any:
        key_prompts = tuple(prompts) if isinstance(prompts, list) else prompts
        key = (key_prompts, max_length, bool(return_mask))
        if key in cache:
            cache.move_to_end(key)
            stats["hits"] += 1
            return cache[key]
        stats["misses"] += 1
        emb = orig_encode(prompts, max_length=max_length, return_mask=return_mask)
        cache[key] = emb
        while len(cache) > max_entries:
            cache.popitem(last=False)
        return emb

    v2w.encode_prompt = cached_encode_prompt
    v2w._vpvla_prompt_cache = cache
    v2w._vpvla_prompt_cache_stats = stats
    return stats


def configure_action_steps(loaded: Any, action_steps: int) -> None:
    """Override mimic-video's world2action BetaScheduler step count AND matching `dt = -1/steps`."""
    if action_steps <= 0:
        raise ValueError(f"action_steps must be positive, got {action_steps}")
    w2a = loaded.model.world2action_pipeline
    w2a.scheduler.num_denoising_steps = int(action_steps)
    w2a.scheduler.dt = -1.0 / float(action_steps)
    logging.info("mimic-video action scheduler: num_denoising_steps=%d, dt=%.6f", action_steps, w2a.scheduler.dt)


def _trim_eval_buffers(policy: Any) -> None:
    """Prevent unused plotting history arrays from growing unbounded during long evals."""
    viz = getattr(policy, "_viz_records", None)
    if isinstance(viz, list) and len(viz) > 2:
        del viz[:-1]
    obs_hist = getattr(policy, "_obs_hist", None)
    if isinstance(obs_hist, list) and len(obs_hist) > 2:
        del obs_hist[:-1]


def _fast_process_image(policy: Any, image: np.ndarray) -> np.ndarray:
    """Avoid PIL round-trip when frame is already (480, 640, 3) uint8; delegate otherwise."""
    if image.ndim == 3 and image.shape == (480, 640, 3) and image.dtype == np.uint8:
        arr = np.transpose(image, (2, 0, 1))[:, None, :, :].astype(np.float32)
        return arr * (2.0 / 255.0) - 1.0
    return policy._process_image(image)


def _batched_chunk_inference(
    pending: list[tuple[Any, dict[str, Any], np.ndarray, np.ndarray]],
) -> list[np.ndarray]:
    """Run one batched `Video2World2ActionPipeline` forward pass across `len(pending)` sessions."""
    import torch

    first_policy = pending[0][0]
    model = first_policy.model
    v2w = getattr(model, "video2world_pipeline", None)
    dtype = getattr(v2w, "torch_dtype", torch.bfloat16)

    vids = np.stack([item[2] for item in pending], axis=0)  # (B, C, T, H, W)
    lowdims = np.stack([item[3] for item in pending], axis=0)  # (B, HO, 10)
    prompts = [str(item[1]["task"]) for item in pending]

    prompt_emb = None
    if v2w is not None and hasattr(v2w, "encode_prompt"):
        embs = [v2w.encode_prompt(p).to(dtype=dtype) for p in prompts]
        prompt_emb = torch.cat(embs, dim=0)

    pred_actions = model(
        input_vid=torch.from_numpy(vids).cuda().to(dtype=dtype),
        state_B_HO_O=torch.from_numpy(lowdims).cuda().to(dtype=dtype),
        prompt=prompts[0],
        prompt_embedding=prompt_emb,
        num_sampling_step=35,
        stop_after_step=first_policy.stop_video_denoising_step,
        use_cuda_graphs=False,
    )
    arr = pred_actions.float().cpu().numpy()  # (B, HA, 10)
    return [arr[i] for i in range(len(pending))]


def _prepare_session_for_chunk(policy: Any, req: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Update a VAMInference session's history buffers and return `(images, lowdims)` for chunk inference."""
    from scipy.spatial.transform import Rotation

    image = req["image"]
    task = req["task"]
    pose = SimpleNamespace(p=req["ee_p"], q=req["ee_q"])
    gripper = req["gripper"]

    proc = _fast_process_image(policy, image)
    policy._add_image_to_history(proc)
    if task != policy.task_description:
        policy.reset(task)
        policy._add_image_to_history(proc)

    cur_rot = Rotation.from_quat(pose.q, scalar_first=True)
    cur_pos = np.asarray(pose.p, dtype=np.float64)
    ee_rot = cur_rot.as_matrix()[:2].reshape(6)
    lowdim_concat = np.concatenate((cur_pos, ee_rot, [gripper]))
    policy._add_lowdim_to_history(lowdim_concat)

    if len(policy._image_history) == policy._image_horizon:
        images = np.concatenate(policy._image_history, axis=1)
    else:
        images = np.repeat(policy._image_history[-1], policy._image_horizon, axis=1)
    lowdims = np.stack(policy._lowdim_history, axis=0)
    return images, lowdims


def _finish_session_step_from_buffer(
    policy: Any, req: dict[str, Any], pred_chunk: np.ndarray, lowdims: np.ndarray
) -> dict[str, np.ndarray]:
    """Populate `policy.action_buffer` from batched `pred_chunk` and compute the current step action."""
    from scipy.spatial.transform import Rotation

    pose = SimpleNamespace(p=req["ee_p"], q=req["ee_q"])
    policy.action_buffer = pred_chunk
    policy.action_buffer_idx = 0

    obs_T = policy._pose_from_lowdim(lowdims[-1].astype(np.float64))
    pred_Ts_delta = [policy._pose_from_lowdim(a.astype(np.float64)) for a in policy.action_buffer]
    policy._plan_abs_Ts = np.stack([obs_T @ Td for Td in pred_Ts_delta], axis=0)

    if policy._last_target_p is None:
        policy._last_target_p = pose.p

    T_target = policy._plan_abs_Ts[policy.action_buffer_idx]
    current_gripper_action = policy.action_buffer[policy.action_buffer_idx][9]
    policy.action_buffer_idx += 1
    if policy.action_buffer_idx >= policy.num_execute_actions:
        policy.action_buffer = None
    policy._global_step += 1

    p_tgt = T_target[:3, 3]
    R_tgt = T_target[:3, :3]
    R_cur = Rotation.from_quat(pose.q, scalar_first=True).as_matrix().astype(np.float32)
    R_err = R_tgt @ R_cur.T
    omega = Rotation.from_matrix(R_err).as_rotvec().astype(np.float32)
    u_r = omega / np.float32(np.pi / 2)
    n = np.linalg.norm(u_r)
    if n > 1.0:
        u_r /= n
    R_applied = Rotation.from_rotvec(np.float32(np.pi / 2) * u_r).as_matrix()
    p_cur = np.asarray(pose.p, dtype=np.float32)
    p_prev = policy._last_target_p
    t_cmd = p_tgt - R_applied @ p_prev + (R_applied - np.eye(3, dtype=np.float32)) @ p_cur
    policy._last_target_p = R_applied @ p_prev + p_cur + t_cmd - R_applied @ p_cur

    return {
        "world_vector": t_cmd,
        "rot_axangle": u_r,
        "gripper": 2.0 * current_gripper_action[None] - 1.0,
        "terminate_episode": np.array([0.0], dtype=np.float32),
    }


class MimicSessions:
    """Manages bounded per-episode VAMInference sessions sharing one loaded backbone with optional batching."""

    def __init__(
        self,
        make: Callable[[], Any],
        limit: int = 64,
        *,
        batch_chunk_fn: Callable[[list[tuple[Any, dict[str, Any], np.ndarray, np.ndarray]]], list[np.ndarray]]
        | None = None,
        enable_batching: bool = True,
    ) -> None:
        self._make = make
        self._limit = limit
        self._sessions: OrderedDict[str, Any] = OrderedDict()
        self._batch_chunk_fn = batch_chunk_fn or _batched_chunk_inference
        self._enable_batching = bool(enable_batching)
        self._batch_failed_once = False

    def __len__(self) -> int:
        return len(self._sessions)

    def handle(self, req: dict[str, Any]) -> dict[str, Any]:
        op = req.get("op")
        session = req.get("session")
        if not isinstance(session, str):
            raise ValueError("Missing string 'session' in mimic-video request")
        if op == "reset":
            policy = self._make()
            policy.reset(req["task"])
            self._sessions.pop(session, None)
            self._sessions[session] = policy
            while len(self._sessions) > self._limit:
                self._sessions.popitem(last=False)
            return {}
        if op == "end":
            self._sessions.pop(session, None)
            return {}
        if op != "step":
            raise ValueError(f"Unknown mimic-video op: {op!r}")
        if session not in self._sessions:
            raise KeyError(f"No mimic-video session {session!r}; reset must come first")
        policy = self._sessions[session]
        new_chunk = policy.action_buffer is None
        pose = SimpleNamespace(p=req["ee_p"], q=req["ee_q"])
        t0 = time.perf_counter()
        action = policy.step(req["image"], req["task"], pose, req["gripper"])
        seconds = time.perf_counter() - t0
        _trim_eval_buffers(policy)
        if new_chunk:
            logging.info("session %s: new action chunk in %.2f s", session[:8], seconds)
        return {**{k: np.asarray(action[k]) for k in ACTION_KEYS}, "new_chunk": new_chunk, "seconds": seconds}

    def handle_batch(self, reqs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Coalesce concurrent `new_chunk` steps across sessions into one batched GPU forward pass."""
        if len(reqs) <= 1 or not self._enable_batching or self._batch_failed_once:
            return [self.handle(r) for r in reqs]

        results: list[dict[str, Any] | None] = [None] * len(reqs)
        chunk_indices: list[int] = []

        for idx, req in enumerate(reqs):
            op = req.get("op")
            session = req.get("session")
            if op != "step" or not isinstance(session, str) or session not in self._sessions:
                results[idx] = self.handle(req)
                continue
            policy = self._sessions[session]
            can_batch = (
                policy.action_buffer is None
                and hasattr(policy, "model")
                and hasattr(policy, "_add_image_to_history")
                and hasattr(policy, "_pose_from_lowdim")
                and not getattr(policy, "is_hil", False)
            )
            if can_batch:
                chunk_indices.append(idx)
            else:
                results[idx] = self.handle(req)

        if len(chunk_indices) <= 1:
            for idx in chunk_indices:
                results[idx] = self.handle(reqs[idx])
            return [r if r is not None else {} for r in results]

        # Snapshot pre-step histories so fallback never double-appends on OOM/error
        snapshots: list[tuple[Any, list[Any], list[Any], Any]] = []
        prepared: list[tuple[int, Any, dict[str, Any], np.ndarray, np.ndarray]] = []
        t0 = time.perf_counter()
        try:
            for idx in chunk_indices:
                req = reqs[idx]
                policy = self._sessions[req["session"]]
                snapshots.append(
                    (
                        policy,
                        list(getattr(policy, "_image_history", [])),
                        list(getattr(policy, "_lowdim_history", [])),
                        getattr(policy, "task_description", None),
                    )
                )
                images, lowdims = _prepare_session_for_chunk(policy, req)
                prepared.append((idx, policy, req, images, lowdims))
            chunks = self._batch_chunk_fn([(p, r, im, ld) for _, p, r, im, ld in prepared])
            elapsed = time.perf_counter() - t0
            per_item_s = elapsed / len(prepared)
            logging.info("batched %d mimic-video chunks in %.2f s (%.2f s/chunk)", len(prepared), elapsed, per_item_s)
            for (idx, policy, req, _, lowdims), pred_chunk in zip(prepared, chunks, strict=True):
                action = _finish_session_step_from_buffer(policy, req, pred_chunk, lowdims)
                _trim_eval_buffers(policy)
                results[idx] = {
                    **{k: np.asarray(action[k]) for k in ACTION_KEYS},
                    "new_chunk": True,
                    "seconds": per_item_s,
                }
        except Exception as exc:
            logging.warning("mimic-video batched chunk inference failed (%s); falling back to sequential chunks", exc)
            self._batch_failed_once = True
            for policy, img_hist, ld_hist, task_desc in snapshots:
                if hasattr(policy, "_image_history"):
                    policy._image_history = img_hist
                if hasattr(policy, "_lowdim_history"):
                    policy._lowdim_history = ld_hist
                if hasattr(policy, "task_description"):
                    policy.task_description = task_desc
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            for idx in chunk_indices:
                results[idx] = self.handle(reqs[idx])

        return [r if r is not None else {} for r in results]


def checkpoint_files(
    checkpoints: Path,
    experiment: str = EXPERIMENT,
    video_model: str | Path | None = None,
    action_model: str | Path | None = None,
    stats: str | Path | None = None,
) -> dict[str, Path]:
    files = {
        "video_model": Path(video_model or checkpoints / "video_backbone" / f"{VIDEO_MODEL}.pt"),
        "action_model": Path(action_model or checkpoints / "action_decoder" / f"{experiment}_{ACTION_ITERATION}.pt"),
        "stats": Path(stats or checkpoints / "dataset_statistics" / "bridge.json"),
    }
    missing = [str(f) for f in files.values() if not f.is_file()]
    if missing:
        raise FileNotFoundError("mimic-video missing checkpoint files: " + ", ".join(missing))
    return files


class MimicRpcClient:
    """Thin RPC client for the mimic-video server (TCP or Unix domain socket + SHM)."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10093,
        *,
        unix_socket: str | Path | None = None,
        use_shm: bool | None = None,
        meter: ModelMeter = METER,
        rpc: RpcClient | None = None,
    ) -> None:
        self._rpc = rpc or RpcClient(
            host,
            port,
            unix_socket=unix_socket,
            use_shm=use_shm,
            meter_kind="vla",
            meter=meter,
        )
        self.server_metadata = self._rpc.server_metadata

    def reset_session(self, session: str, task: str) -> None:
        self._rpc.call({"op": "reset", "session": session, "task": task})

    def end_session(self, session: str) -> None:
        self._rpc.call({"op": "end", "session": session})

    def step_session(
        self,
        session: str,
        image: np.ndarray,
        task: str,
        ee_p: np.ndarray,
        ee_q: np.ndarray,
        gripper: float,
    ) -> dict[str, Any]:
        return self._rpc.call(
            {
                "op": "step",
                "session": session,
                "image": np.ascontiguousarray(image),
                "task": task,
                "ee_p": np.asarray(ee_p),
                "ee_q": np.asarray(ee_q),
                "gripper": float(gripper),
            }
        )

    def close(self) -> None:
        self._rpc.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="mimic-video policy RPC server")
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--unix-socket", type=str, default=None)
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--video-model", default=None)
    parser.add_argument("--action-model", default=None)
    parser.add_argument("--stats", default=None)
    parser.add_argument("--img-horizon", type=int, default=5)
    parser.add_argument("--lowdim-horizon", type=int, default=1)
    parser.add_argument("--stop-step", type=int, default=0)
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--action-steps", type=int, default=None, help="Override action decoder denoising steps")
    parser.add_argument("--tf32", action="store_true", help="Enable TF32 matmul/cudnn")
    parser.add_argument("--compile", action="store_true", help="torch.compile action decoder DiT")
    parser.add_argument("--max-batch-size", type=int, default=1)
    parser.add_argument("--batch-wait-ms", type=float, default=8.0)
    parser.add_argument("--no-shm", action="store_true")
    parser.add_argument("--idle-timeout", type=int, default=1800)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, force=True)
    if args.tf32:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    files = checkpoint_files(args.checkpoints, args.experiment, args.video_model, args.action_model, args.stats)
    os.environ.setdefault("COSMOS_PREDICT2_ARGS", f"--checkpoints {args.checkpoints}")

    from simpler_env.policies.vam.video_action_model import VAMInference

    t0 = time.perf_counter()
    loaded = VAMInference(
        args.experiment,
        str(files["video_model"]),
        str(files["action_model"]),
        files["stats"],
        args.img_horizon,
        args.lowdim_horizon,
        args.stop_step,
        args.execute,
        is_hil=False,
    )
    cache_stats = install_prompt_cache(loaded)
    logging.info("mimic-video T5 prompt cache installed=%s", cache_stats.get("installed"))

    if args.action_steps is not None:
        configure_action_steps(loaded, args.action_steps)

    if args.compile:
        import torch

        w2a_dit = loaded.model.world2action_pipeline.dit
        w2a_dit.forward = torch.compile(w2a_dit.forward, dynamic=True)
        logging.info("Compiled mimic-video world2action DiT")

    logging.info(
        "mimic-video %s loaded in %.0f s on port %d (execute=%d, action_steps=%s, max_batch=%d)",
        args.experiment,
        time.perf_counter() - t0,
        args.port,
        args.execute,
        args.action_steps,
        args.max_batch_size,
    )
    # Cosmos-Predict2 2B + B=1 CUDA graphs already occupy ~42 GiB; only enable multi-B chunk
    # batching on >=60 GiB GPUs (e.g. A100/H100 80 GB) to avoid OOM on 48 GB GPUs.
    can_batch_chunks = args.max_batch_size > 1
    if can_batch_chunks:
        try:
            import torch

            if torch.cuda.is_available():
                total_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                if total_gib < 60.0:
                    logging.info(
                        "Disabling mimic-video multi-B chunk batching on %.1f GiB GPU (<60 GiB); "
                        "using B=1 CUDA graphs + T5 prompt cache",
                        total_gib,
                    )
                    can_batch_chunks = False
        except Exception:
            pass
    sessions = MimicSessions(lambda: copy.copy(loaded), enable_batching=can_batch_chunks)
    RpcServer(
        handler=sessions.handle,
        batch_handler=sessions.handle_batch,
        max_batch_size=args.max_batch_size,
        batch_wait_ms=args.batch_wait_ms,
        host=args.host,
        port=args.port,
        unix_socket=args.unix_socket,
        use_shm=False if args.no_shm else None,
        metadata={"service": "mimic_video", "model": args.experiment},
        idle_timeout=args.idle_timeout,
    ).serve_forever()


if __name__ == "__main__":
    main()
