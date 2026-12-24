"""What one evaluation or fine-tune does, and what the launcher of an evaluation resolved. Standard library only.

A setting exists only in the class that reads it. A name that a registry defines, such as a task or a noise level, is
a plain string here, and `vpvla.resolve` checks it against that registry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from vpvla.codec import flat

SCHEMA = 3


def _positive(owner: Any, *names: str) -> None:
    for name in names:
        value = getattr(owner, name)
        if value is not None and value <= 0:
            raise ValueError(f"{name} must be positive, got {value}")


def _not_negative(owner: Any, *names: str) -> None:
    for name in names:
        if (value := getattr(owner, name)) < 0:
            raise ValueError(f"{name} must not be negative, got {value}")


@dataclass(frozen=True, kw_only=True)
class Planner:
    """MPlib with targets from SAM 3.1. `plan` names the moves by grammar rules or by one Qwen3-VL query."""

    plan: Literal["rule", "vlm"]
    planning_time: float = 2.0  # seconds for each RRT query
    screw_precheck: bool = True
    depth_noise: str = "none"
    missing_depth: str = "none"
    completion: Literal["monocular", "target_plane", "second_view", "second_shared"] | None = None

    def __post_init__(self) -> None:
        _positive(self, "planning_time")


@dataclass(frozen=True, kw_only=True)
class VpVla:
    """VP-VLA. Its config.yaml and dataset_statistics.json are in the folder above `ckpt`'s."""

    ckpt: Path
    action_stride: int = 1  # control steps for each query
    aggregation: Literal["legacy", "direct", "aligned", "gripper"] = "legacy"
    sam_refresh_every: int = 1  # queries for each SAM request

    def __post_init__(self) -> None:
        _positive(self, "action_stride", "sam_refresh_every")


@dataclass(frozen=True, kw_only=True)
class MimicWeights:
    """A fine-tuned action decoder with the network config and the statistics that belong to it."""

    experiment: str
    action_model: Path
    stats: Path


@dataclass(frozen=True, kw_only=True)
class MimicVideo:
    """mimic-video. Without `weights` it is the released decoder in the machine's mimic_checkpoints."""

    weights: MimicWeights | None = None
    execute: int = 5  # control steps for each chunk
    denoising_steps: int | None = None  # None keeps the number that the network config sets

    def __post_init__(self) -> None:
        _positive(self, "execute", "denoising_steps")


@dataclass(frozen=True, kw_only=True)
class EpisodeSelector:
    """One choice between planner and policy for the whole episode, from the planner's first look."""

    planner: Planner
    policy: VpVla | MimicVideo
    model: Path
    share_first_look: bool = False  # start VP-VLA from the VLM plan of the first look


@dataclass(frozen=True, kw_only=True)
class MoveSelector:
    """A choice before every move, which only VP-VLA can start from."""

    planner: Planner
    policy: VpVla
    model: Path
    prompt: Literal["atomic", "episode"] = "atomic"


@dataclass(frozen=True, kw_only=True)
class Idle:
    """Steps the simulator without a controller, for the energy baseline."""


@dataclass(frozen=True, kw_only=True)
class PaperLayouts:
    """The layouts that SimplerEnv fixes for a task."""


@dataclass(frozen=True, kw_only=True)
class IidLayouts:
    """One random layout for each episode."""

    seed: int
    episodes: int

    def __post_init__(self) -> None:
        _positive(self, "episodes")
        _not_negative(self, "seed")


@dataclass(frozen=True, kw_only=True)
class Parallel:
    """Workers that share the GPU. They change how long a trial takes, but not which trials there are."""

    workers: int = 4
    spread_tasks: bool = False  # balance each task over the workers

    def __post_init__(self) -> None:
        _positive(self, "workers")


@dataclass(frozen=True, kw_only=True)
class MeasureEnergy:
    """One worker alone on the GPU, so that a reading belongs to one episode."""

    workers = 1
    spread_tasks = False


@dataclass(frozen=True, kw_only=True)
class EvalSpec:
    name: str  # run folder below the machine's runs_dir
    controller: Planner | VpVla | MimicVideo | EpisodeSelector | MoveSelector | Idle
    tasks: tuple[str, ...]  # a suite stands for its tasks until the launcher resolves it
    layouts: PaperLayouts | IidLayouts
    instructions: str = "default"
    rgb_noise: str = "none"
    episode_steps: int | None = None  # None keeps the limit of each task
    execution: Parallel | MeasureEnergy = Parallel()
    save_videos: bool = True
    record_demos: bool = False

    def __post_init__(self) -> None:
        _positive(self, "episode_steps")

    @property
    def planner(self) -> Planner | None:
        return self.controller if isinstance(self.controller, Planner) else getattr(self.controller, "planner", None)

    @property
    def policy(self) -> VpVla | MimicVideo | None:
        own = isinstance(self.controller, (VpVla, MimicVideo))
        return self.controller if own else getattr(self.controller, "policy", None)


@dataclass(frozen=True, kw_only=True)
class Input:
    """A model file or folder, identified by the bytes of its files and not by its place."""

    path: Path
    sha256: dict[str, str]  # by file name
    revision: str | None = None  # of a Hugging Face snapshot


@dataclass(frozen=True, kw_only=True)
class Source:
    commit: str
    dirty: bool | None  # None when git cannot read the folder
    sha256: str

    @property
    def clean(self) -> bool:
        return self.dirty is False and self.commit != "unknown"


@dataclass(frozen=True, kw_only=True)
class Manifest:
    """run.json: the resolved spec and everything that the launcher found out for it."""

    schema: Literal[3] = SCHEMA
    created: str
    spec: EvalSpec
    gpu: int
    simulator: Path
    store: Path  # derived data of this host
    inputs: dict[str, Input]
    code: Source
    simulator_code: Source
    environment: dict[str, dict[str, str]]  # package versions of each interpreter

    def identity(self) -> dict[str, Any]:
        """What every attempt of a run shares. Inputs count by their bytes, and docs-only commits do not count."""
        free = {"created", "code.commit", "code.dirty"}
        if isinstance(self.spec.execution, Parallel):
            free |= {"gpu", "spec.execution.workers"}
        return {name: value for name, value in flat(self).items() if name not in free and not isinstance(value, Path)}


@dataclass(frozen=True, kw_only=True)
class Validation:
    """Demonstrations on other layouts, in folders of the same names, for a probe that no training step uses."""

    data_root: Path
    vp_dir: Path


@dataclass(frozen=True, kw_only=True)
class TrainSpec:
    """A fine-tune of VP-VLA from `ckpt`, whose config.yaml has all other settings, such as the learning rates."""

    name: str  # run folder below the machine's runs_dir
    data_mix: str  # which folders of `data_root` and `vp_dir`, see starVLA/dataloader/gr00t_lerobot/mixtures.py
    data_root: Path
    vp_dir: Path  # visual prompts
    ckpt: Path
    base_vlm: str | None = None  # hub id or folder, instead of the one in the config.yaml of `ckpt`
    validation: Validation | None = None
    max_steps: int = 20000
    warmup_steps: int = 1000
    batch_size: int = 16
    frozen_layers: int = 24  # the lowest of the 36 language-model layers
    loader_workers: int = 4

    def __post_init__(self) -> None:
        _positive(self, "max_steps", "batch_size")
        _not_negative(self, "warmup_steps", "loader_workers")
        if not 0 <= self.frozen_layers <= 36:
            raise ValueError(f"frozen_layers must be 0 to 36, got {self.frozen_layers}")
