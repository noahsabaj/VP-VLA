"""Typed configuration dataclasses for machine environments and evaluation runs.

Supports YAML (when PyYAML is installed), TOML (Python 3.11+), and JSON files plus
programmatic / CLI overrides, with upfront validation before starting any GPU server.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from .scenes import INSTRUCTION_NAMES, SUITES, TASKS, DepthNoise, MissingDepth, RGBNoise, get_task, suite_tasks

ControllerKind = Literal["vla", "planner", "selector", "takeover", "null"]
PolicyKind = Literal["vpvla", "mimic"]
TaskSourceKind = Literal["rule", "vlm", "vp"]
TargetSourceKind = Literal["camera", "sim"]
LayoutMode = Literal["paper", "seed", "iid"]
ActionInstructionKind = Literal["task", "subtask"]

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VPVLA_CKPT = str(
    REPO_ROOT / "playground" / "Checkpoints" / "VP-VLA-OXE" / "checkpoints" / "steps_70000_pytorch_model.pt"
)


def _load_structured_file(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("Reading YAML configs requires PyYAML (`pip install pyyaml`)") from exc
        data = yaml.safe_load(text) or {}
    elif suffix == ".toml":
        import tomllib

        data = tomllib.loads(text)
    else:
        raise ValueError(f"Unsupported config extension {suffix!r}; use .yaml, .yml, .toml, or .json")
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a top-level mapping")
    return data


@dataclass
class MachineConfig:
    """Host-specific conda Python paths and directories (resolved from env vars or machine config file)."""

    conda_envs_root: str = ""
    starvla_python: str = ""
    sam31_python: str = ""
    vlm_python: str = ""
    simpler_python: str = ""
    mimic_python: str = ""
    simplerenv_path: str = ""
    mimic_checkpoints: str = ""
    runs_dir: str = ""
    default_ckpt: str = DEFAULT_VPVLA_CKPT
    off_limits_gpus: list[int] = field(default_factory=list)

    @classmethod
    def resolve(cls, config_file: str | Path | None = None, env: dict[str, str] | None = None) -> MachineConfig:
        """Resolve paths: explicit env vars > machine config file > CONDA_ENVS_ROOT defaults."""
        environ = dict(os.environ) if env is None else dict(env)
        file_vals: dict[str, Any] = {}
        cfg_path = config_file or environ.get("VPVLA_MACHINE_CONFIG")
        if cfg_path:
            file_vals = _load_structured_file(Path(cfg_path))

        def pick(env_key: str, file_key: str, default: str = "") -> str:
            if env_key in environ and environ[env_key] != "":
                return environ[env_key]
            val = file_vals.get(file_key)
            return str(val) if val not in (None, "") else default

        conda_root = pick("CONDA_ENVS_ROOT", "conda_envs_root", str(Path.home() / "miniconda3" / "envs"))

        def py_path(env_key: str, file_key: str, env_name: str) -> str:
            return pick(env_key, file_key, os.path.join(conda_root, env_name, "bin", "python"))

        raw_off = pick("OFF_LIMITS_GPUS", "off_limits_gpus", "")
        if isinstance(file_vals.get("off_limits_gpus"), list) and "OFF_LIMITS_GPUS" not in environ:
            off_limits = [int(i) for i in file_vals["off_limits_gpus"]]
        elif raw_off:
            off_limits = [int(part.strip()) for part in raw_off.split(",") if part.strip()]
        else:
            off_limits = []

        vlm_py = pick(
            "VLM_PYTHON",
            "vlm_python",
            pick("SAM3_PYTHON", "sam3_python", os.path.join(conda_root, "sam3", "bin", "python")),
        )

        return cls(
            conda_envs_root=conda_root,
            starvla_python=py_path("STARVLA_PYTHON", "starvla_python", "starVLA"),
            sam31_python=py_path("SAM31_PYTHON", "sam31_python", "sam31"),
            vlm_python=vlm_py,
            simpler_python=py_path("SIMPLER_PYTHON", "simpler_python", "simpler_env"),
            mimic_python=pick("MIMIC_PYTHON", "mimic_python", ""),
            simplerenv_path=pick("SIMPLERENV_PATH", "simplerenv_path", str(Path.home() / "Development" / "SimplerEnv")),
            mimic_checkpoints=pick("MIMIC_CHECKPOINTS", "mimic_checkpoints", ""),
            runs_dir=pick("RUNS_DIR", "runs_dir", str(REPO_ROOT / "runs")),
            default_ckpt=pick("CKPT", "default_ckpt", DEFAULT_VPVLA_CKPT),
            off_limits_gpus=off_limits,
        )

    def run_dir(self, name: str) -> Path:
        p = Path(name)
        return p if p.is_absolute() else Path(self.runs_dir) / p


@dataclass
class LayoutConfig:
    """Episode layout specification: paper (fixed), seed (48 random 12x4), or iid (one random layout per episode)."""

    mode: LayoutMode = "paper"
    seed: int | None = None
    episodes: int | None = None

    @property
    def per_episode(self) -> bool:
        return self.mode == "iid"

    @property
    def name(self) -> str:
        if self.mode == "paper":
            return "paper"
        if self.mode == "seed":
            return f"seed{self.seed}"
        return f"iid{self.seed}"

    @classmethod
    def parse(cls, spec: str, episodes: int | None = None) -> LayoutConfig:
        if spec == "paper":
            return cls(mode="paper", seed=None, episodes=episodes)
        if spec == "heldout":
            return cls(mode="seed", seed=1, episodes=episodes)
        m_seed = re.fullmatch(r"seed(\d+)", spec)
        if m_seed:
            return cls(mode="seed", seed=int(m_seed.group(1)), episodes=episodes)
        m_iid = re.fullmatch(r"iid(\d+)", spec)
        if m_iid:
            return cls(mode="iid", seed=int(m_iid.group(1)), episodes=episodes)
        raise ValueError(f"Layout spec must be paper, heldout, seedN, or iidN, not {spec!r}")

    def episodes_for(self, task_name: str) -> int:
        if self.episodes is not None:
            return self.episodes
        spec = get_task(task_name)
        if self.mode == "paper":
            if spec.fixed_episodes is None:
                raise ValueError(f"Task {task_name!r} has no fixed ('paper') layouts; use iidN")
            return spec.fixed_episodes
        if self.mode == "seed":
            return 48
        return 100

    def validate(self, tasks: list[str]) -> None:
        if self.mode not in ("paper", "seed", "iid"):
            raise ValueError(f"Invalid layout mode {self.mode!r}")
        if self.mode in ("seed", "iid") and self.seed is None:
            raise ValueError(f"Layout mode {self.mode!r} requires a non-None seed")
        if self.mode == "paper" and self.seed is not None:
            raise ValueError("Layout mode 'paper' cannot have a seed")
        if self.episodes is not None and self.episodes <= 0:
            raise ValueError(f"episodes must be positive, got {self.episodes}")
        for name in tasks:
            spec = get_task(name)
            if self.mode == "paper" and not spec.has_fixed_layouts:
                raise ValueError(f"Task {name!r} ({spec.suite} suite) requires iidN layouts, not 'paper'")
            if self.mode == "seed" and spec.custom:
                raise ValueError(f"Custom task {name!r} requires iidN (per-episode) random layouts, not seedN")


@dataclass
class NoiseConfig:
    """Depth, RGB, and missing-depth noise levels plus shared base seed."""

    depth: str = "none"
    rgb: str = "none"
    missing_depth: str = "none"
    seed: int = 0

    def validate(self) -> None:
        if self.depth not in DepthNoise.LEVELS:
            raise ValueError(f"Unknown depth noise {self.depth!r}; valid: {', '.join(DepthNoise.LEVELS)}")
        if self.rgb == "same":
            if self.depth not in RGBNoise.LEVELS:
                raise ValueError(
                    f"rgb='same' cannot mirror depth={self.depth!r} (valid RGB: {', '.join(RGBNoise.LEVELS)})"
                )
        elif self.rgb not in RGBNoise.LEVELS:
            raise ValueError(f"Unknown RGB noise {self.rgb!r}; valid: {', '.join(RGBNoise.LEVELS)}")
        if self.missing_depth not in MissingDepth.MODES:
            raise ValueError(f"Unknown missing_depth {self.missing_depth!r}; valid: {', '.join(MissingDepth.MODES)}")

    @property
    def resolved_rgb(self) -> str:
        return self.depth if self.rgb == "same" else self.rgb


@dataclass
class PlannerConfig:
    """Configuration for the MPlib pick-and-place planner."""

    task_source: TaskSourceKind = "rule"
    target_source: TargetSourceKind = "camera"
    planner_seed: int | None = 0
    pregrasp_height: float = 0.06
    place_height: float = 0.05
    vlm_plan_min_score: float = 0.0
    planning_time: float = 2.0
    cloud_voxel: float = 0.01
    use_screw_precheck: bool = True
    fast: bool = True
    retry_perturb_m: float = 0.015
    retry_lower_z_m: float = 0.005
    depth_completion: Literal["none", "monocular"] = "none"
    depth_completion_threshold: float = 0.3
    depth_model: str = "depth-anything/Depth-Anything-V2-Small-hf"
    sam_extra_args: list[str] = field(default_factory=list)

    def validate(self, controller: ControllerKind) -> None:
        if self.task_source not in ("rule", "vlm", "vp"):
            raise ValueError(f"task_source must be rule, vlm, or vp, not {self.task_source!r}")
        if self.target_source not in ("camera", "sim"):
            raise ValueError(f"target_source must be camera or sim, not {self.target_source!r}")
        if self.task_source in ("vlm", "vp") and self.target_source != "camera":
            raise ValueError(f"task_source={self.task_source!r} requires target_source='camera'")
        if self.vlm_plan_min_score and self.task_source != "vlm":
            raise ValueError("vlm_plan_min_score is only valid with task_source='vlm'")
        if self.planning_time <= 0:
            raise ValueError(f"planning_time must be positive, got {self.planning_time}")
        if self.cloud_voxel <= 0:
            raise ValueError(f"cloud_voxel must be positive, got {self.cloud_voxel}")
        if self.depth_completion not in ("none", "monocular"):
            raise ValueError(f"depth_completion must be 'none' or 'monocular', not {self.depth_completion!r}")
        if not 0.0 < self.depth_completion_threshold <= 1.0:
            raise ValueError(f"depth_completion_threshold must be in (0, 1], got {self.depth_completion_threshold}")


@dataclass
class PolicyConfig:
    """Configuration for the learned policy (VP-VLA or mimic-video)."""

    kind: PolicyKind = "vpvla"
    ckpt_path: str | None = None
    action_instruction: ActionInstructionKind = "task"
    fast: bool = True
    vlm_seed_offset: int = 0
    action_stride: int = 1
    sam_refresh_every: int = 1
    handoff_first_look: bool = True
    mimic_execute: int | None = None
    mimic_action_steps: int | None = None
    mimic_compile: bool = False
    mimic_visual_prompts: bool = False
    policy_extra_args: list[str] = field(default_factory=list)
    sam_extra_args: list[str] = field(default_factory=list)
    vlm_extra_args: list[str] = field(default_factory=list)

    def validate(self) -> None:
        if self.kind not in ("vpvla", "mimic"):
            raise ValueError(f"policy.kind must be 'vpvla' or 'mimic', not {self.kind!r}")
        if self.action_instruction not in ("task", "subtask"):
            raise ValueError(f"action_instruction must be 'task' or 'subtask', not {self.action_instruction!r}")
        if self.kind == "mimic" and self.action_instruction != "task":
            raise ValueError("policy.kind='mimic' does not support action_instruction='subtask'")
        if self.action_stride <= 0:
            raise ValueError(f"action_stride must be positive, got {self.action_stride}")
        if self.sam_refresh_every <= 0:
            raise ValueError(f"sam_refresh_every must be positive, got {self.sam_refresh_every}")
        if self.mimic_execute is not None and self.mimic_execute <= 0:
            raise ValueError(f"mimic_execute must be positive, got {self.mimic_execute}")
        if self.mimic_action_steps is not None and self.mimic_action_steps <= 0:
            raise ValueError(f"mimic_action_steps must be positive, got {self.mimic_action_steps}")


@dataclass
class EvalConfig:
    """Complete, validated specification for one evaluation run."""

    name: str
    controller: ControllerKind = "planner"
    suite: str = "simpler"
    tasks: list[str] | None = None
    layouts: LayoutConfig = field(default_factory=LayoutConfig)
    instruction_set: str = "default"
    noise: NoiseConfig = field(default_factory=NoiseConfig)
    planner: PlannerConfig = field(default_factory=PlannerConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    selector_path: str | None = None
    energy_lambda: float = 0.0
    escalate_on_failure: bool = False
    escalate_margin: float = 0.25
    per_subtask_routing: bool = False
    vla_confidence_probe: bool = False
    takeover_steps: tuple[int, int] | None = None
    gpu: int = 0
    workers: int = 4
    mps: bool | None = None
    batch_wait_ms: float = 6.0
    use_unix_sockets: bool | None = None
    use_shm: bool | None = None
    episode_steps: int | None = None
    save_videos: bool = True
    record_demos: bool = False
    measure_energy: bool = False
    resume: bool = False
    episode_range: tuple[int, int] | None = None

    def resolved_tasks(self) -> list[str]:
        if self.tasks:
            return list(self.tasks)
        return list(suite_tasks(self.suite))

    def needs_policy_server(self) -> bool:
        return self.controller in ("vla", "selector", "takeover")

    def needs_vp_servers(self) -> bool:
        return self.needs_policy_server() and (self.policy.kind == "vpvla" or self.policy.mimic_visual_prompts)

    def needs_planner_sam(self) -> bool:
        return self.controller in ("planner", "selector", "takeover") and self.planner.target_source == "camera"

    def needs_planner_vlm(self) -> bool:
        return self.controller in ("planner", "selector") and self.planner.task_source in ("vlm", "vp")

    def needs_depth_server(self) -> bool:
        return (
            self.controller in ("planner", "selector", "takeover")
            and self.planner.target_source == "camera"
            and self.planner.depth_completion == "monocular"
        )

    def resolved_mps(self) -> bool:
        if self.mps is not None:
            return self.mps
        return self.needs_vp_servers()

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("EvalConfig.name must be non-empty")
        if self.controller not in ("vla", "planner", "selector", "takeover", "null"):
            raise ValueError(f"Unknown controller {self.controller!r}")
        if self.tasks:
            for t in self.tasks:
                if t not in TASKS:
                    raise ValueError(f"Unknown task {t!r}")
        elif self.suite not in SUITES:
            raise ValueError(f"Unknown suite {self.suite!r}; valid: {', '.join(SUITES)}")
        tasks = self.resolved_tasks()
        self.layouts.validate(tasks)
        if self.instruction_set not in INSTRUCTION_NAMES:
            raise ValueError(f"Unknown instruction_set {self.instruction_set!r}; valid: {', '.join(INSTRUCTION_NAMES)}")
        if self.instruction_set != "default":
            for t in tasks:
                if get_task(t).suite != "simpler":
                    raise ValueError(f"instruction_set={self.instruction_set!r} only applies to suite='simpler'")
        self.noise.validate()
        if self.controller in ("planner", "selector", "takeover"):
            self.planner.validate(self.controller)
        if self.needs_policy_server():
            self.policy.validate()
        if self.controller == "selector":
            if not self.selector_path:
                raise ValueError("controller='selector' requires selector_path")
            if self.policy.kind == "mimic" and self.planner.task_source == "vp":
                raise ValueError("policy.kind='mimic' starts no VP VLM server; use planner.task_source='rule' or 'vlm'")
        if self.controller == "takeover":
            if self.takeover_steps is None or len(self.takeover_steps) != 2:
                raise ValueError("controller='takeover' requires takeover_steps=(lo, hi)")
            lo, hi = self.takeover_steps
            if not 1 <= lo <= hi:
                raise ValueError(f"takeover_steps must satisfy 1 <= lo <= hi, got {self.takeover_steps}")
            if self.planner.task_source != "rule":
                raise ValueError("controller='takeover' only supports planner.task_source='rule'")
        elif self.takeover_steps is not None:
            raise ValueError("takeover_steps is only valid with controller='takeover'")
        if self.workers <= 0:
            raise ValueError(f"workers must be positive, got {self.workers}")
        if self.measure_energy and self.workers != 1:
            raise ValueError("measure_energy=True requires workers=1 for exclusive per-episode GPU readings")
        if self.episode_steps is not None and self.episode_steps <= 0:
            raise ValueError(f"episode_steps must be positive, got {self.episode_steps}")
        if self.episode_range is not None:
            lo, hi = self.episode_range
            if lo < 0 or hi <= lo:
                raise ValueError(f"episode_range must satisfy 0 <= start < end, got {self.episode_range}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalConfig:
        raw = dict(data)
        layouts_val = raw.get("layouts", "paper")
        if isinstance(layouts_val, str):
            layouts = LayoutConfig.parse(layouts_val)
        elif isinstance(layouts_val, dict):
            layouts = LayoutConfig(**layouts_val)
        elif isinstance(layouts_val, LayoutConfig):
            layouts = layouts_val
        else:
            raise ValueError(f"Invalid layouts value: {layouts_val!r}")

        def sub(key: str, typ: type):
            v = raw.get(key)
            if v is None:
                return typ()
            return v if isinstance(v, typ) else typ(**v)

        takeover = raw.get("takeover_steps")
        if takeover is not None:
            takeover = (int(takeover[0]), int(takeover[1]))
        ep_range = raw.get("episode_range")
        if ep_range is not None:
            ep_range = (int(ep_range[0]), int(ep_range[1]))

        return cls(
            name=raw["name"],
            controller=raw.get("controller", "planner"),
            suite=raw.get("suite", "simpler"),
            tasks=list(raw["tasks"]) if raw.get("tasks") is not None else None,
            layouts=layouts,
            instruction_set=raw.get("instruction_set", "default"),
            noise=sub("noise", NoiseConfig),
            planner=sub("planner", PlannerConfig),
            policy=sub("policy", PolicyConfig),
            selector_path=raw.get("selector_path"),
            energy_lambda=float(raw.get("energy_lambda", 0.0)),
            escalate_on_failure=bool(raw.get("escalate_on_failure", False)),
            escalate_margin=float(raw.get("escalate_margin", 0.25)),
            per_subtask_routing=bool(raw.get("per_subtask_routing", False)),
            vla_confidence_probe=bool(raw.get("vla_confidence_probe", False)),
            takeover_steps=takeover,
            gpu=int(raw.get("gpu", 0)),
            workers=int(raw.get("workers", 4)),
            mps=raw.get("mps"),
            batch_wait_ms=float(raw.get("batch_wait_ms", 6.0)),
            use_unix_sockets=raw.get("use_unix_sockets"),
            use_shm=raw.get("use_shm"),
            episode_steps=raw.get("episode_steps"),
            save_videos=bool(raw.get("save_videos", True)),
            record_demos=bool(raw.get("record_demos", False)),
            measure_energy=bool(raw.get("measure_energy", False)),
            resume=bool(raw.get("resume", False)),
            episode_range=ep_range,
        )

    @classmethod
    def load(cls, path: str | Path) -> EvalConfig:
        return cls.from_dict(_load_structured_file(Path(path)))
