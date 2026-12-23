"""Typed configuration dataclasses for machine environments and evaluation runs."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Collection
from dataclasses import asdict, dataclass, field, fields
from functools import reduce
from pathlib import Path
from typing import Any, Literal

from .scenes import (
    INSTRUCTION_NAMES,
    SUITES,
    TASKS,
    DepthNoise,
    MissingDepth,
    RGBNoise,
    get_task,
    measured_depth,
    suite_tasks,
)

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
DEFAULT_DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
SEED_LAYOUTS = 48  # seedN draws 12 positions x 4 orientations once for the whole run


def _check_in(val: Any, valid: Any, label: str) -> None:
    if val not in valid:
        raise ValueError(f"Unknown {label} {val!r}; valid: {', '.join(map(str, valid))}")


def _check_pos(val: float | int | None, label: str) -> None:
    if val is not None and val <= 0:
        raise ValueError(f"{label} must be positive, got {val}")


def checkpoint_sidecar(ckpt: Path, name: str) -> Path | None:
    """Find a file saved with a checkpoint, in the training run's folder or next to the weights."""
    return next((p for folder in (ckpt.parent.parent, ckpt.parent) if (p := folder / name).is_file()), None)


def _load_structured_file(path: Path) -> dict[str, Any]:
    text, suffix = path.read_text(encoding="utf-8"), path.suffix.lower()
    if suffix == ".json":
        data = json.loads(text)
    elif suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("Reading YAML configs requires PyYAML (`pip install pyyaml`)") from exc
        data = yaml.safe_load(text) or {}
    elif suffix == ".toml":
        try:
            import tomllib
        except ImportError:  # Python 3.10
            import tomli as tomllib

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
        cfg_path = config_file or environ.get("VPVLA_MACHINE_CONFIG")
        file_vals = _load_structured_file(Path(cfg_path)) if cfg_path else {}
        valid_keys = {f.name for f in fields(cls)} | {"sam3_python"}
        if unknown := set(file_vals) - valid_keys:
            raise ValueError(
                f"Unknown machine option(s) in {cfg_path}: {', '.join(sorted(map(str, unknown)))}; "
                f"valid (lower case): {', '.join(sorted(valid_keys))}"
            )

        def pick(env_key: str, file_key: str, default: str = "") -> str:
            return os.path.expanduser(str(environ.get(env_key) or file_vals.get(file_key) or default))

        conda_root = pick("CONDA_ENVS_ROOT", "conda_envs_root", str(Path.home() / "miniconda3" / "envs"))

        def py_path(env_key: str, file_key: str, env_name: str) -> str:
            return pick(env_key, file_key, os.path.join(conda_root, env_name, "bin", "python"))

        # A plain 0 in the file is a GPU index, so only None means unset there.
        raw_off = environ.get("OFF_LIMITS_GPUS") or file_vals.get("off_limits_gpus")
        gpus = raw_off if isinstance(raw_off, list) else [] if raw_off is None else str(raw_off).split(",")
        try:
            off_limits = [int(str(i)) for i in gpus if str(i).strip()]
        except ValueError as exc:
            raise ValueError(f"off_limits_gpus must be nvidia-smi GPU indices, got {raw_off!r}") from exc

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

    @classmethod
    def parse(cls, spec: str, episodes: int | None = None) -> LayoutConfig:
        if spec == "paper":
            return cls(mode="paper", seed=None, episodes=episodes)
        if spec == "heldout":
            return cls(mode="seed", seed=1, episodes=episodes)
        if m := re.fullmatch(r"(seed|iid)(\d+)", spec):
            return cls(mode=m.group(1), seed=int(m.group(2)), episodes=episodes)  # type: ignore[arg-type]
        raise ValueError(f"Layout spec must be paper, heldout, seedN, or iidN, not {spec!r}")

    def episodes_for(self, task_name: str) -> int:
        if self.episodes is not None:
            return self.episodes
        if self.mode == "paper":
            spec = get_task(task_name)
            if spec.fixed_episodes is None:
                raise ValueError(f"Task {task_name!r} has no fixed ('paper') layouts; use iidN")
            return spec.fixed_episodes
        return SEED_LAYOUTS if self.mode == "seed" else 100

    def validate(self, tasks: list[str]) -> None:
        _check_in(self.mode, ("paper", "seed", "iid"), "layout mode")
        if self.mode in ("seed", "iid") and self.seed is None:
            raise ValueError(f"Layout mode {self.mode!r} requires a non-None seed")
        if self.mode == "paper" and self.seed is not None:
            raise ValueError("Layout mode 'paper' cannot have a seed")
        _check_pos(self.episodes, "episodes")
        for name in tasks:
            spec = get_task(name)
            if self.mode == "paper" and not spec.has_fixed_layouts:
                raise ValueError(f"Task {name!r} ({spec.suite} suite) requires iidN layouts, not 'paper'")
            if self.mode == "seed" and spec.custom:
                raise ValueError(f"Custom task {name!r} requires iidN (per-episode) random layouts, not seedN")
            limit = {"paper": spec.fixed_episodes, "seed": SEED_LAYOUTS}.get(self.mode)
            if self.episodes is not None and limit is not None and self.episodes > limit:
                raise ValueError(
                    f"Task {name!r} has only {limit} distinct {self.mode!r} layouts, so {self.episodes} episodes "
                    "would repeat scenes; use iidN for more"
                )


@dataclass
class NoiseConfig:
    """Depth, RGB, and missing-depth noise levels plus shared base seed."""

    depth: str = "none"
    rgb: str = "none"
    missing_depth: str = "none"
    seed: int = 0

    def validate(self) -> None:
        _check_in(self.depth, DepthNoise.LEVELS, "depth noise")
        if self.rgb == "same":
            _check_in(self.depth, RGBNoise.LEVELS, "RGB noise (for rgb='same')")
        else:
            _check_in(self.rgb, RGBNoise.LEVELS, "RGB noise")
        _check_in(self.missing_depth, MissingDepth.MODES, "missing_depth")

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
    depth_completion: Literal["none", "monocular", "target_plane", "second_view", "second_shared"] = "none"
    depth_completion_threshold: float = 0.3
    depth_model: str = DEFAULT_DEPTH_MODEL
    sam_extra_args: list[str] = field(default_factory=list)

    def validate(self) -> None:
        _check_in(self.task_source, ("rule", "vlm", "vp"), "task_source")
        _check_in(self.target_source, ("camera", "sim"), "target_source")
        if self.task_source in ("vlm", "vp") and self.target_source != "camera":
            raise ValueError(f"task_source={self.task_source!r} requires target_source='camera'")
        if self.vlm_plan_min_score and self.task_source != "vlm":
            raise ValueError("vlm_plan_min_score is only valid with task_source='vlm'")
        _check_pos(self.planning_time, "planning_time")
        _check_pos(self.cloud_voxel, "cloud_voxel")
        _check_in(
            self.depth_completion,
            ("none", "monocular", "target_plane", "second_view", "second_shared"),
            "depth_completion",
        )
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
    action_aggregation: str = "legacy"

    def validate(self) -> None:
        _check_in(self.kind, ("vpvla", "mimic"), "policy.kind")
        _check_in(self.action_instruction, ("task", "subtask"), "action_instruction")
        _check_in(self.action_aggregation, ("legacy", "direct", "aligned", "gripper"), "action_aggregation")
        if self.kind != "vpvla" and self.action_aggregation != "legacy":
            raise ValueError("Temporal aggregation applies only to VP-VLA")
        if self.action_aggregation in ("aligned", "gripper") and self.action_stride > 7:
            raise ValueError("The aligned forecast horizon is seven control steps")
        # argparse in the server also accepts abbreviations such as --ckpt.
        if self.kind == "vpvla" and any(arg.partition("=")[0].startswith("--ck") for arg in self.policy_extra_args):
            raise ValueError("Set the checkpoint with policy.ckpt_path (--ckpt), not in policy_extra_args")
        for attr in ("action_stride", "sam_refresh_every", "mimic_execute", "mimic_action_steps"):
            _check_pos(getattr(self, attr), attr)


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
    subtask_prompt: Literal["atomic", "episode"] = "atomic"
    subtask_vla_max_steps: int = 55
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
    spread_tasks: bool = False

    def resolved_tasks(self) -> list[str]:
        return list(self.tasks if self.tasks is not None else suite_tasks(self.suite))

    def checkpoint(self, machine: MachineConfig) -> Path:
        """VP-VLA weights for this run. Relative paths start at the repository, where every server runs."""
        return REPO_ROOT / (self.policy.ckpt_path or machine.default_ckpt)

    def needs_policy_server(self) -> bool:
        return self.controller in ("vla", "selector", "takeover")

    def needs_planner(self) -> bool:
        return self.controller in ("planner", "selector", "takeover")

    def needs_vp_servers(self) -> bool:
        return self.needs_policy_server() and (self.policy.kind == "vpvla" or self.policy.mimic_visual_prompts)

    def needs_planner_sam(self) -> bool:
        return self.needs_planner() and self.planner.target_source == "camera"

    def needs_planner_vlm(self) -> bool:
        return self.controller in ("planner", "selector") and self.planner.task_source in ("vlm", "vp")

    def needs_depth_server(self) -> bool:
        return self.needs_planner_sam() and self.planner.depth_completion == "monocular"

    def resolved_mps(self) -> bool:
        return self.mps if self.mps is not None else self.needs_vp_servers()

    def validate(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("EvalConfig.name must be non-empty")
        _check_in(self.controller, ("vla", "planner", "selector", "takeover", "null"), "controller")
        if self.tasks is not None:
            if not self.tasks:
                raise ValueError("tasks is empty; name at least one task or omit it to use the suite")
            if len(set(self.tasks)) != len(self.tasks):
                raise ValueError("tasks contains duplicates")
            for t in self.tasks:
                _check_in(t, TASKS, "task")
        else:
            _check_in(self.suite, SUITES, "suite")
        tasks = self.resolved_tasks()
        self.layouts.validate(tasks)
        _check_in(self.instruction_set, INSTRUCTION_NAMES, "instruction_set")
        if self.instruction_set != "default" and any(get_task(t).suite != "simpler" for t in tasks):
            raise ValueError(f"instruction_set={self.instruction_set!r} only applies to suite='simpler'")
        self.noise.validate()
        self.reject_ignored_settings(allow=_RECORDED_UNREAD if self.controller == "vla" else ())
        if self.needs_planner():
            self.planner.validate()
            if self.planner.depth_completion.startswith("second_") and (
                self.noise.missing_depth != "target_mixed_80"
                or self.noise.depth != "none"
                or self.controller != "planner"
                or self.planner.target_source != "camera"
            ):
                raise ValueError("Paired second views require the camera planner and target_mixed_80 only")
        if self.needs_policy_server():
            self.policy.validate()
        _check_in(self.subtask_prompt, ("atomic", "episode"), "subtask_prompt")
        if self.per_subtask_routing and self.policy.kind != "vpvla":
            raise ValueError("per_subtask_routing requires a VP-VLA selector")
        if self.subtask_vla_max_steps < 1:
            raise ValueError("subtask_vla_max_steps must be positive")
        if self.controller == "selector":
            if not self.selector_path:
                raise ValueError("controller='selector' requires selector_path")
            if self.policy.kind == "mimic" and self.planner.task_source == "vp":
                raise ValueError(
                    "policy.kind='mimic' with planner.task_source='vp' has not been validated; "
                    "use planner.task_source='rule' or 'vlm'"
                )
        if self.controller == "takeover":
            if self.takeover_steps is None or len(self.takeover_steps) != 2:
                raise ValueError("controller='takeover' requires takeover_steps=(lo, hi)")
            lo, hi = self.takeover_steps
            if not 1 <= lo <= hi:
                raise ValueError(f"takeover_steps must satisfy 1 <= lo <= hi, got {self.takeover_steps}")
            if self.planner.task_source != "rule":
                raise ValueError("controller='takeover' only supports planner.task_source='rule'")
        _check_pos(self.workers, "workers")
        if not isinstance(self.spread_tasks, bool):
            raise ValueError("spread_tasks must be true or false")
        if self.measure_energy and self.workers != 1:
            raise ValueError("measure_energy=True requires workers=1 for exclusive per-episode GPU readings")
        _check_pos(self.episode_steps, "episode_steps")
        if self.episode_range is not None:
            lo, hi = self.episode_range
            if lo < 0 or hi <= lo:
                raise ValueError(f"episode_range must satisfy 0 <= start < end, got {self.episode_range}")
            if all(lo >= self.layouts.episodes_for(t) for t in tasks):
                raise ValueError(f"episode_range {self.episode_range} is outside all task layouts")

    def reads(self, name: str) -> bool:
        """Whether this run uses a setting, such as 'policy.fast'."""
        return all(is_read(self) for _, is_read, names in _READERS if name in names.split())

    def reject_ignored_settings(self, allow: Collection[str] = ()) -> None:
        """Raise when a changed setting would never be read by this run, except for the names in `allow`."""
        unchanged = EvalConfig(self.name)
        ignored = [
            f"{name}={value!r} (needs {reader})"
            for reader, is_read, names in _READERS
            if not is_read(self)
            for name in names.split()
            if name not in allow and (value := _setting(self, name)) != _setting(unchanged, name)
        ]
        if ignored:
            raise ValueError(f"This run would ignore {'; '.join(ignored)}")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Leave previously published configurations byte-for-byte compatible.
        if self.policy.action_aggregation == "legacy":
            data["policy"].pop("action_aggregation")
        if not self.spread_tasks:
            data.pop("spread_tasks")
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalConfig:
        valid_keys = {f.name for f in fields(cls)}
        if unknown := set(data) - valid_keys:
            raise ValueError(f"Unknown EvalConfig option(s): {', '.join(sorted(unknown))}")
        kw = dict(data)
        layouts_val = kw.get("layouts", "paper")
        if isinstance(layouts_val, str):
            kw["layouts"] = LayoutConfig.parse(layouts_val)
        elif isinstance(layouts_val, dict):
            kw["layouts"] = LayoutConfig(**layouts_val)
        elif not isinstance(layouts_val, LayoutConfig):
            raise ValueError(f"Invalid layouts value: {layouts_val!r}")
        for key, typ in (("noise", NoiseConfig), ("planner", PlannerConfig), ("policy", PolicyConfig)):
            v = kw.get(key)
            kw[key] = typ() if v is None else (v if isinstance(v, typ) else typ(**v))
        if kw.get("tasks") is not None:
            kw["tasks"] = list(kw["tasks"])
        for pair_key in ("takeover_steps", "episode_range"):
            if kw.get(pair_key) is not None:
                kw[pair_key] = (int(kw[pair_key][0]), int(kw[pair_key][1]))
        return cls(**kw)

    @classmethod
    def load(cls, path: str | Path) -> EvalConfig:
        return cls.from_dict(_load_structured_file(Path(path)))


def _setting(cfg: EvalConfig, name: str) -> Any:
    return reduce(getattr, name.split("."), cfg)


def _vpvla(cfg: EvalConfig) -> bool:
    return cfg.needs_policy_server() and cfg.policy.kind == "vpvla"


def _planner_fast_matters(cfg: EvalConfig) -> bool:
    """Whether planner.fast changes a server. The policy's servers, which a planner can share, follow policy.fast."""
    own_sam = cfg.needs_planner_sam() and not (
        cfg.needs_vp_servers() and cfg.planner.sam_extra_args in ([], cfg.policy.sam_extra_args)
    )
    own_vlm = cfg.needs_planner_vlm() and not cfg.needs_vp_servers()
    return own_sam or own_vlm or cfg.needs_depth_server() or (cfg.needs_planner_sam() and not cfg.policy.fast)


def _handoff_matters(cfg: EvalConfig) -> bool:
    """Whether handoff_first_look matters.

    It reuses a VLM plan for VP-VLA. A calibrated selector also requires False, and refuses escalation and energy
    weights.
    """
    may_be_calibrated = not (cfg.escalate_on_failure or cfg.energy_lambda)
    reuses_plan = _vpvla(cfg) and cfg.planner.task_source == "vlm"
    return cfg.controller == "selector" and not cfg.per_subtask_routing and (may_be_calibrated or reuses_plan)


# The archived transfer and sensor studies recorded these on policy runs, which never read them. Their scorers rebuild
# and validate that configuration, so validate() accepts it. `vpvla eval` does not.
_RECORDED_UNREAD = ("planner.task_source", "planner.planning_time", "policy.handoff_first_look")

# What reads each setting that some runs do not use. A changed setting is rejected in a run that would ignore it.
# Settings that are not listed are read by every run.
_READERS: tuple[tuple[str, Callable[[EvalConfig], bool], str], ...] = (
    ("a suite of tasks instead of a task list", lambda c: c.tasks is None, "suite"),
    (
        "a model server",
        lambda c: c.needs_policy_server() or c.needs_planner_sam() or c.needs_planner_vlm(),
        "mps use_unix_sockets use_shm",
    ),
    ("a policy or VLM server", lambda c: c.needs_policy_server() or c.needs_planner_vlm(), "batch_wait_ms"),
    ("a policy", EvalConfig.needs_policy_server, "policy.kind policy.fast policy.policy_extra_args"),
    (
        "a VP-VLA policy",
        _vpvla,
        "policy.ckpt_path policy.action_instruction policy.action_stride policy.action_aggregation",
    ),
    (
        "a mimic policy",
        lambda c: c.needs_policy_server() and c.policy.kind == "mimic",
        "policy.mimic_execute policy.mimic_action_steps policy.mimic_compile policy.mimic_visual_prompts",
    ),
    (
        "a policy with visual prompts",
        EvalConfig.needs_vp_servers,
        "policy.sam_refresh_every policy.sam_extra_args policy.vlm_extra_args",
    ),
    ("a VLM server", lambda c: c.needs_vp_servers() or c.needs_planner_vlm(), "policy.vlm_seed_offset"),
    (
        "a planner",
        EvalConfig.needs_planner,
        "planner.task_source planner.target_source planner.planner_seed planner.pregrasp_height planner.place_height "
        "planner.vlm_plan_min_score planner.planning_time planner.cloud_voxel planner.use_screw_precheck "
        "planner.retry_perturb_m planner.retry_lower_z_m noise.missing_depth",
    ),
    ("a planner, or noise.rgb='same'", lambda c: c.needs_planner() or c.noise.rgb == "same", "noise.depth"),
    (
        "random noise",
        lambda c: (
            {c.noise.depth, c.noise.resolved_rgb} != {"none"}
            or c.noise.missing_depth not in ("none", *measured_depth.MODES)
        ),
        "noise.seed",
    ),
    ("a planner that uses the camera", EvalConfig.needs_planner_sam, "planner.depth_completion planner.sam_extra_args"),
    (
        "planner.depth_completion='monocular'",
        EvalConfig.needs_depth_server,
        "planner.depth_completion_threshold planner.depth_model",
    ),
    ("a server that only the planner uses", _planner_fast_matters, "planner.fast"),
    (
        "controller='selector'",
        lambda c: c.controller == "selector",
        "selector_path energy_lambda escalate_on_failure per_subtask_routing",
    ),
    ("escalate_on_failure", lambda c: c.controller == "selector" and c.escalate_on_failure, "escalate_margin"),
    ("a selector with a VP-VLA policy", lambda c: c.controller == "selector" and _vpvla(c), "vla_confidence_probe"),
    ("a selector that can start the policy from the first look", _handoff_matters, "policy.handoff_first_look"),
    ("per_subtask_routing", lambda c: c.controller == "selector" and c.per_subtask_routing, "subtask_prompt"),
    (
        "per_subtask_routing and a plan of several moves",
        lambda c: c.controller == "selector" and c.per_subtask_routing and c.planner.task_source != "rule",
        "subtask_vla_max_steps",
    ),
    ("controller='takeover'", lambda c: c.controller == "takeover", "takeover_steps"),
)
