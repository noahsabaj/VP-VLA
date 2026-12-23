"""Clean episode evaluation loop writing unified `EpisodeRecord`s, flat videos, and optional demos."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from vpvla.controllers.base import Controller, Observation, StepAction
from vpvla.scenes import RGBNoise, instruction_for
from vpvla.schema import EpisodeRecord, append_episode, make_episode_key
from vpvla.sim.timing import METER, ModelMeter


def _plain_stats(episode_stats: dict[str, Any]) -> dict[str, Any]:
    return {k: bool(v) if isinstance(v, (bool, np.bool_)) else v for k, v in episode_stats.items()}


def _write_video(path: Path, frames: list[np.ndarray], fps: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    from simpler_env.utils.visualization import write_video

    write_video(str(path), frames, fps=fps)


def evaluate_episode(
    adapter: Any,
    controller: Controller,
    task_name: str,
    episode_id: int,
    run_dir: str | Path,
    *,
    layout_seed: int | None = None,
    layout_per_episode: bool = False,
    instruction_set: str = "default",
    rgb_noise: RGBNoise | None = None,
    save_video: bool = True,
    demo_recorder: Any | None = None,
    meter: ModelMeter = METER,
    video_writer: Any | None = None,
    gpu_energy: Any | None = None,
) -> EpisodeRecord:
    """Run one episode through `adapter` and `controller`, persist its `EpisodeRecord`, and return it."""
    ep_key = make_episode_key(task_name, layout_seed, layout_per_episode, episode_id)
    inst_override = instruction_for(instruction_set, task_name)

    obs: Observation = adapter.reset(
        episode_id,
        layout_seed=layout_seed,
        layout_per_episode=layout_per_episode,
        instruction_override=inst_override,
        rgb_noise=rgb_noise,
        episode_key=ep_key,
    )
    frames = [obs.rgb] if save_video else []

    meter.reset()
    t0 = time.perf_counter()
    energy_start = gpu_energy.joules() if gpu_energy is not None else None
    with meter.controller():
        controller.reset(ep_key, obs.instruction)

    if demo_recorder is not None:
        demo_recorder.start_from_adapter(
            ep_key,
            adapter,
            env_name=task_name,
            episode_id=episode_id,
            layout_seed=layout_seed,
            layout_per_episode=layout_per_episode,
        )

    steps = 0
    done = False
    truncated = False
    terminated_by_ctrl = False
    last_info: dict[str, Any] = {}

    while not (terminated_by_ctrl or truncated):
        with meter.controller():
            action: StepAction = controller.step(obs)

        terminated_by_ctrl = bool(action.terminate)
        if demo_recorder is not None:
            demo_recorder.add_from_adapter(obs, action, adapter)

        obs, done, truncated, last_info = adapter.step(
            action,
            instruction_override=inst_override,
            current_instruction=obs.instruction,
            rgb_noise=rgb_noise,
        )
        if save_video:
            frames.append(obs.rgb)
        steps += 1

    wall_seconds = time.perf_counter() - t0
    gpu_energy_joules = (
        (gpu_energy.joules() - energy_start) if (gpu_energy is not None and energy_start is not None) else None
    )
    model_calls = meter.snapshot()
    success = bool(done)
    ep_stats = _plain_stats(last_info.get("episode_stats") or {})
    layout_truth = adapter.layout_truth(episode_id)

    ctrl_payload = controller.finish_episode(
        success,
        {
            "task": task_name,
            "episode_id": episode_id,
            "layout_seed": layout_seed,
            "layout_per_episode": layout_per_episode,
            "steps": steps,
            "episode_stats": ep_stats,
            "layout_truth": layout_truth,
        },
    )

    if demo_recorder is not None:
        demo_extra = controller.demo_metadata() if hasattr(controller, "demo_metadata") else {}
        demo_recorder.finish(success, episode_stats=ep_stats, **demo_extra)

    record = EpisodeRecord(
        episode_key=ep_key,
        task=task_name,
        episode_id=episode_id,
        layout_seed=layout_seed,
        layout_per_episode=layout_per_episode,
        instruction=obs.instruction,
        success=success,
        steps=steps,
        wall_seconds=wall_seconds,
        controller_seconds=meter.controller_seconds,
        controller_cpu_seconds=meter.controller_cpu_seconds,
        gpu_energy_joules=gpu_energy_joules,
        model_calls=model_calls,
        episode_stats=ep_stats,
        layout_truth=layout_truth,
        controller=ctrl_payload,
    )

    if save_video:
        outcome, other = ("success", "failure") if success else ("failure", "success")
        videos = Path(run_dir) / "videos" / task_name
        # An interrupted attempt at this episode may have ended the other way.
        (videos / f"ep_{episode_id:04d}_{other}.mp4").unlink(missing_ok=True)
        (video_writer or _write_video)(videos / f"ep_{episode_id:04d}_{outcome}.mp4", frames, 5)

    # An episode with a record is complete, and --resume skips it, so the record comes last.
    append_episode(run_dir, record)
    return record
