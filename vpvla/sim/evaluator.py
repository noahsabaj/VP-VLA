"""Run one episode, and write its record, its video and its demonstration."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.controllers.base import Controller
from vpvla.policy_io import FPS
from vpvla.scenes import instruction_for
from vpvla.schema import EpisodeRecord, append_episode, make_episode_key
from vpvla.sim.adapter import EpisodeCameras, SimplerAdapter
from vpvla.sim.energy import GPUEnergy
from vpvla.sim.timing import METER
from vpvla.spec import EvalSpec, IidLayouts
from vpvla.training.demos import DemoRecorder


def _write_video(path: Path, frames: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    from simpler_env.utils.visualization import write_video

    write_video(str(path), frames, fps=FPS)


def evaluate_episode(
    adapter: SimplerAdapter,
    controller: Controller,
    spec: EvalSpec,
    episode_id: int,
    out: Path,
    *,
    bank: Path | None,
    recorder: DemoRecorder | None,
    energy: GPUEnergy | None,
) -> EpisodeRecord:
    """Run one episode of the adapter's task, append its record to `out`, and return it."""
    task = adapter.spec.name
    seed = spec.layouts.seed if isinstance(spec.layouts, IidLayouts) else None
    layout = {"layout_seed": seed, "layout_per_episode": seed is not None}
    key = make_episode_key(task, **layout, episode_id=episode_id)
    cameras = EpisodeCameras(spec, bank, key)
    instruction = instruction_for(spec.instructions, task)
    episode = adapter.reset(episode_id, key, seed, instruction, cameras)
    frame = episode.first
    pictures = [frame.rgb]

    METER.reset()
    t0, joules = time.perf_counter(), energy and energy.joules()
    with METER.controller():
        session = controller.start(episode)
    if recorder is not None:
        recorder.start_from_adapter(key, adapter, env_name=task, episode_id=episode_id, **layout)

    ended = False
    while not ended:
        with METER.controller():
            action = session.step(frame)
        if recorder is not None:
            recorder.add_from_adapter(frame, action, episode.instruction, adapter)
        frame, done, truncated, info = adapter.step(action)
        ended = action.terminate or truncated
        if spec.save_videos:
            pictures.append(frame.rgb)

    wall_seconds, model_calls = time.perf_counter() - t0, METER.snapshot()
    used = None if energy is None else energy.joules() - joules
    stats: dict[str, Any] = info.get("episode_stats") or {}
    stats = {name: bool(value) if isinstance(value, np.bool_) else value for name, value in stats.items()}
    if recorder is not None:
        recorder.finish(done, episode_stats=stats)
    result = session.result()
    record = EpisodeRecord(
        episode_key=key,
        task=task,
        episode_id=episode_id,
        **layout,
        instruction=episode.instruction,
        success=done,
        steps=frame.step,
        wall_seconds=wall_seconds,
        controller_seconds=METER.controller_seconds,
        controller_cpu_seconds=METER.controller_cpu_seconds,
        gpu_energy_joules=used,
        model_calls=model_calls,
        episode_stats=stats,
        layout_truth=adapter.layout_truth(episode_id),
        depth_faults=cameras.record,
        controller=result if "sessions" in result else {"sessions": [result]},  # a policy that drives alone
    )

    if spec.save_videos:
        outcome, other = ("success", "failure") if done else ("failure", "success")
        videos = out / "videos" / task
        # An interrupted attempt at this episode may have ended the other way.
        (videos / f"ep_{episode_id:04d}_{other}.mp4").unlink(missing_ok=True)
        _write_video(videos / f"ep_{episode_id:04d}_{outcome}.mp4", pictures)

    # An episode with a record is complete, and --resume skips it, so the record comes last.
    append_episode(out, record)
    return record
