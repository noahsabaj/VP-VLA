"""mimic-video action chunks: a server that keeps nothing between requests, and its client.

`MimicPolicyController` keeps the frames, the current chunk and the last target of its episode. The server turns one
request into one chunk through the vendor's own `VAMInference.step`, on a copy that it then drops, so the histories,
image scaling and pose arithmetic stay the vendor's.
"""

from __future__ import annotations

import copy
import logging
import os
import shlex
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from vpvla.processes import exit_with_launcher

from .cache import LruCache
from .rpc import ServiceClient, enable_tf32, serve, service_parser

VIDEO_MODEL = "v2w_bridge_lora_rank256_lr1.778e-04_bsz64_iter_000070043_fused"
EXPERIMENT = f"w2a_bridge_{VIDEO_MODEL}_lr1.000e-04_layer20_bsz256"
ACTION_ITERATION = "iter_000014112"
IMAGE_HORIZON = 5
CONTROL_MODE = "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos"


def use_checkpoints(folder: Path) -> None:
    """Tell the vendor's packages where the released models are, T5 included. They read their arguments from here."""
    os.environ["COSMOS_PREDICT2_ARGS"] = f"--checkpoints {shlex.quote(str(folder))}"


def cache_prompts(video_model: Any, max_entries: int = 256) -> None:
    """Keep the T5-XXL embedding of each prompt. Upstream moves the encoder to the GPU and back for every chunk."""
    encode, cache = video_model.encode_prompt, LruCache(max_entries)

    def cached(prompts: str | list[str], max_length: int | None = None, return_mask: bool = False) -> Any:
        key = (tuple(prompts) if isinstance(prompts, list) else prompts, max_length, return_mask)
        return cache.get_or_compute(key, lambda: encode(prompts, max_length=max_length, return_mask=return_mask))

    video_model.encode_prompt = cached


def configure_action_steps(loaded: Any, action_steps: int) -> None:
    """Override mimic-video's world2action BetaScheduler step count AND matching `dt = -1/steps`."""
    w2a = loaded.model.world2action_pipeline
    w2a.scheduler.num_denoising_steps = action_steps
    w2a.scheduler.dt = -1.0 / action_steps
    logging.info("mimic-video action scheduler: num_denoising_steps=%d, dt=%.6f", action_steps, w2a.scheduler.dt)


def make_mimic_handler(loaded: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Answer (images, hand pose, gripper opening, prompt) with the hand targets and gripper openings of one chunk."""

    def infer(req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        policy = copy.copy(loaded)  # shares the model
        policy.reset(req["prompt"])
        policy.num_execute_actions = 2  # the vendor drops a chunk once it is executed, and this copy takes one step
        policy._viz_records, policy._obs_hist = [], []  # its plots, which would keep every frame
        for image in req["images"][:-1]:
            policy._add_image_to_history(policy._process_image(image))
        pose = SimpleNamespace(p=req["position"], q=req["quaternion"])
        policy.step(req["images"][-1], req["prompt"], pose, req["gripper"])
        logging.info("new action chunk in %.2f s", time.perf_counter() - t0)
        return {"targets": policy._plan_abs_Ts, "gripper": policy.action_buffer[:, 9]}

    return infer


def checkpoint_files(
    checkpoints: Path,
    experiment: str = EXPERIMENT,
    action_model: str | Path | None = None,
    stats: str | Path | None = None,
) -> dict[str, Path]:
    files = {
        "video_model": checkpoints / "video_backbone" / f"{VIDEO_MODEL}.pt",
        "action_model": Path(action_model or checkpoints / "action_decoder" / f"{experiment}_{ACTION_ITERATION}.pt"),
        "stats": Path(stats or checkpoints / "dataset_statistics" / "bridge.json"),
    }
    missing = [str(f) for f in files.values() if not f.is_file()]
    if missing:
        raise FileNotFoundError("mimic-video missing checkpoint files: " + ", ".join(missing))
    return files


class MimicClient(ServiceClient):
    KIND = "vla"

    def infer(
        self, images: np.ndarray, position: np.ndarray, quaternion: np.ndarray, gripper: float, prompt: str
    ) -> tuple[np.ndarray, np.ndarray]:
        """Hand targets (steps, 4, 4) in the robot's frame and gripper openings (steps,) of the next chunk."""
        reply = self._rpc.call(
            {"images": images, "position": position, "quaternion": quaternion, "gripper": gripper, "prompt": prompt}
        )
        return reply["targets"], reply["gripper"]


def main() -> None:
    parser = service_parser()
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--action-model", default=None)
    parser.add_argument("--stats", default=None)
    parser.add_argument("--execute", type=int, required=True)
    parser.add_argument("--action-steps", type=int, default=None, help="Override action decoder denoising steps")
    args = parser.parse_args()
    enable_tf32()

    files = checkpoint_files(args.checkpoints, args.experiment, args.action_model, args.stats)
    use_checkpoints(args.checkpoints)

    from simpler_env.policies.vam.video_action_model import VAMInference

    t0 = time.perf_counter()
    loaded = VAMInference(
        args.experiment,
        str(files["video_model"]),
        str(files["action_model"]),
        files["stats"],
        IMAGE_HORIZON,
        1,  # hand poses in the history
        0,  # the video model stops before its first denoising step
        args.execute,
        is_hil=False,
    )
    cache_prompts(loaded.model.video2world_pipeline)
    if args.action_steps is not None:
        configure_action_steps(loaded, args.action_steps)
    logging.info("mimic-video %s loaded in %.0f s", args.experiment, time.perf_counter() - t0)
    serve(args.socket, make_mimic_handler(loaded))


if __name__ == "__main__":
    exit_with_launcher()
    main()
