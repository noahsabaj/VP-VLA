"""Synthetic observations, run folders and an in-process RPC server, shared by the test files."""

from __future__ import annotations

import asyncio
import contextlib
import json
import tempfile
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.config import EvalConfig
from vpvla.controllers import CameraObservation, Observation, RobotState, SimTruth
from vpvla.policy_io import CONFIG, CONFIG_FILE, STATISTICS_FILE, run_file
from vpvla.schema import EpisodeRecord, RunManifest, make_episode_key, write_manifest
from vpvla.services.mimic_video import CONTROL_MODE
from vpvla.services.rpc import RpcServer


def make_obs(
    instruction: str = "put the spoon on the towel",
    *,
    size: int = 32,
    focal: float = 50.0,
    camera_x: float = 0.2,
    gray: int = 100,
    ee_xyz: tuple[float, float, float] = (0.1, 0.0, 0.2),
    ee_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    finger_mean: float = 0.037,
    actor_seg: np.ndarray | None = None,
    sim_truth: SimTruth | None = None,
) -> Observation:
    """A flat gray scene at 0.5 m, seen by a square camera with its principal point in the center."""
    rgb = np.full((size, size, 3), gray, dtype=np.uint8)
    base_from_cam = np.eye(4)
    base_from_cam[0, 3] = camera_x
    pose = np.array([*ee_xyz, *ee_quat], dtype=np.float64)
    return Observation(
        rgb=rgb,
        camera=CameraObservation(
            rgb=rgb,
            depth=np.full((size, size), 0.5),
            intrinsic=np.array([[focal, 0.0, size / 2], [0.0, focal, size / 2], [0.0, 0.0, 1.0]]),
            base_from_cam=base_from_cam,
            actor_seg=actor_seg,
        ),
        robot=RobotState(
            qpos=np.array([0.0] * 6 + [finger_mean] * 2),
            target_pose=pose.copy(),
            ee_pose=pose.copy(),
            finger_mean=finger_mean,
            control_mode=CONTROL_MODE,
        ),
        instruction=instruction,
        sim_truth=sim_truth,
    )


def policy_config(changes: dict[str, Any] | None = None) -> dict[str, Any]:
    """A config.yaml that agrees with `vpvla.policy_io`, except for `changes` by dotted name."""
    config: dict[str, Any] = {}
    for path, value in {**CONFIG, **(changes or {})}.items():
        *sections, key = path.split(".")
        section = config
        for name in sections:
            section = section.setdefault(name, {})
        section[key] = value
    return config


def write_checkpoint(run: Path, weights: bytes = b"weights") -> Path:
    """The files of a training run that an evaluation reads before it starts, and the path of its checkpoint."""
    checkpoint = run / "checkpoints/steps_1_pytorch_model.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(weights)
    run_file(checkpoint, CONFIG_FILE).write_text(json.dumps(policy_config()))  # JSON is YAML
    run_file(checkpoint, STATISTICS_FILE).write_text("{}")
    return checkpoint


def make_trial(task: str, index: int, seed: int, **values: Any) -> EpisodeRecord:
    """A finished trial on a measured per-episode layout, with a different command for every task."""
    defaults = {
        "instruction": f"move {task}",
        "success": True,
        "steps": 2,
        "wall_seconds": 0.3,
        "layout_truth": {"source_xy": [index, seed]},
    }
    return EpisodeRecord(make_episode_key(task, seed, True, index), task, index, seed, True, **{**defaults, **values})


def write_run(folder: Path, cfg: EvalConfig, records: Iterable[EpisodeRecord], inputs: dict[str, str]) -> None:
    """Write the run folder of a clean checkout. `inputs` maps each recorded input to its digest."""
    provenance = {
        "commit": "abc",
        "dirty": False,
        "source_sha256": "runtime",
        "simulator": {"commit": "def", "dirty": False, "source_sha256": "sim"},
        "inputs": {name: {"sha256": digest} for name, digest in inputs.items()},
    }
    write_manifest(folder, RunManifest(cfg.name, cfg.to_dict(), git_commit="abc", provenance=provenance))
    (folder / "episodes.jsonl").write_text("".join(json.dumps(r.to_dict()) + "\n" for r in records))


@contextlib.contextmanager
def serve_in_thread(server: RpcServer) -> Iterator[threading.Thread]:
    """Run `server` in a thread, which ends when the server stops by itself or the block is left."""
    loop = asyncio.new_event_loop()
    task = loop.create_task(server.run())

    def serve() -> None:
        asyncio.set_event_loop(loop)
        with contextlib.suppress(asyncio.CancelledError):
            loop.run_until_complete(task)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    try:
        yield thread
    finally:
        loop.call_soon_threadsafe(task.cancel)
        thread.join(timeout=5.0)
        loop.close()


@contextlib.contextmanager
def socket_path() -> Iterator[Path]:
    """A Unix socket path. These are limited to about 100 bytes, which pytest's tmp_path can exceed."""
    with tempfile.TemporaryDirectory(prefix="vpvla_t_", dir="/tmp") as folder:
        yield Path(folder) / "rpc.sock"


@contextlib.contextmanager
def rpc_server(handler: Callable[..., Any]) -> Iterator[Path]:
    """Serve `handler` from a thread, and yield its Unix socket once it accepts connections."""
    with (
        socket_path() as sock_path,
        serve_in_thread(RpcServer(handler=handler, unix_socket=sock_path)),
    ):
        deadline = time.monotonic() + 10.0
        while not sock_path.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sock_path.exists()
        yield sock_path
