"""mimic-video policy RPC server and client.

Wraps mimic-video's own `VAMInference` class with per-episode sessions sharing one loaded
model, over the shared `vpvla.services.rpc` WebSocket/msgpack transport.
"""

from __future__ import annotations

import argparse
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


class MimicSessions:
    """Manages bounded per-episode VAMInference sessions sharing one loaded backbone."""

    def __init__(self, make: Callable[[], Any], limit: int = 64) -> None:
        self._make = make
        self._limit = limit
        self._sessions: OrderedDict[str, Any] = OrderedDict()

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
        if new_chunk:
            logging.info("session %s: new action chunk in %.2f s", session[:8], seconds)
        return {**{k: np.asarray(action[k]) for k in ACTION_KEYS}, "new_chunk": new_chunk, "seconds": seconds}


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
    """Thin RPC client for the mimic-video server."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 10093,
        *,
        meter: ModelMeter = METER,
        rpc: RpcClient | None = None,
    ) -> None:
        self._rpc = rpc or RpcClient(host, port, meter_kind="vla", meter=meter)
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
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--video-model", default=None)
    parser.add_argument("--action-model", default=None)
    parser.add_argument("--stats", default=None)
    parser.add_argument("--img-horizon", type=int, default=5)
    parser.add_argument("--lowdim-horizon", type=int, default=1)
    parser.add_argument("--stop-step", type=int, default=0)
    parser.add_argument("--execute", type=int, default=5)
    parser.add_argument("--idle-timeout", type=int, default=1800)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, force=True)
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
    logging.info("mimic-video %s loaded in %.0f s on port %d", args.experiment, time.perf_counter() - t0, args.port)
    sessions = MimicSessions(lambda: copy.copy(loaded))
    RpcServer(
        handler=sessions.handle,
        host=args.host,
        port=args.port,
        metadata={"service": "mimic_video", "model": args.experiment},
        idle_timeout=args.idle_timeout,
    ).serve_forever()


if __name__ == "__main__":
    main()
