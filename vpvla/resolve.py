"""Turn a run file into what the processes of the run read: rules, tasks, model files and revisions.

Only launchers import this module. It downloads nothing.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vpvla.codec import SpecError, decode, override, read_json
from vpvla.environment import inventory
from vpvla.machine import Machine
from vpvla.policy_io import CONFIG_FILE, LOOKAHEAD, STATISTICS_FILE, check_config, run_file
from vpvla.provenance import read_source
from vpvla.scenes import INSTRUCTION_NAMES, SUITES, TASKS, DepthNoise, MissingDepth, RGBNoise, suite_tasks
from vpvla.scenes.measured_depth import MODES as MEASURED
from vpvla.services.mimic_video import ACTION_ITERATION, EXPERIMENT, VIDEO_MODEL
from vpvla.spec import EpisodeSelector, EvalSpec, Input, Manifest, MimicVideo, MoveSelector, PaperLayouts, VpVla
from vpvla.store import REPO_ROOT, file_digest

if TYPE_CHECKING:
    from omegaconf import DictConfig

VLM_MODEL, VLM_ID = "playground/Pretrained_models/Qwen3-VL-4B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"
DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
# The detector of the YiLab replication. Never advance to a new main in the middle of a study.
SAM_MODEL, SAM_REVISION = "facebook/sam3.1", "daa63191845a41281374e725f4c9e51c7a824460"
SAM_FILE, SAM_SHA256 = "sam3.1_multiplex.pt", "0567debeec80ba4ac6369540c6c248025283cb3ff2b92827509e57e2b3541cb6"
# The folders with the code of this repository and of the simulator
CODE = ("vpvla", "starVLA")
SIMULATOR = ("simpler_env", "ManiSkill2_real2sim/mani_skill2_real2sim")
WEIGHTS = {".safetensors", ".bin"}
MODEL_FILES = {*WEIGHTS, ".json", ".txt", ".model", ".jinja"}


def read_file(tp: Any, path: Path, overrides: Sequence[str]) -> Any:
    """A path in the file starts at the repository, and a path in an override at the current folder."""
    data = read_json(path)
    # An object comes before the settings in it, so the order on the command line does not matter.
    for assignment in sorted(overrides, key=lambda text: text.partition("=")[0].count(".")):
        override(tp, data, assignment, Path.cwd())
    spec = decode(tp, data, REPO_ROOT, at=str(path))
    folder = Path(spec.name)
    if not spec.name.strip() or folder.is_absolute() or {".", ".."} & {*folder.parts, spec.name}:
        raise SpecError(f"name must be a folder below the runs folder, not {spec.name!r}")
    return spec


def read_spec(path: Path, overrides: Sequence[str] = ()) -> EvalSpec:
    spec = read_file(EvalSpec, path, overrides)
    tasks = (suite_tasks(name) if name in SUITES else (name,) for name in spec.tasks)
    spec = replace(spec, tasks=tuple(task for group in tasks for task in group))
    if broken := list(broken_rules(spec)):
        raise SpecError("; ".join(broken))
    return spec


def broken_rules(spec: EvalSpec) -> Iterator[str]:
    """The rules that the types cannot say."""
    planner, policy, chosen = spec.planner, spec.policy, spec.controller
    known = [("instructions", spec.instructions, INSTRUCTION_NAMES), ("rgb_noise", spec.rgb_noise, RGBNoise.LEVELS)]
    known += [("tasks", task, [*SUITES, *TASKS]) for task in spec.tasks]
    if planner:
        at = "controller" if planner is chosen else "controller.planner"
        known.append((f"{at}.depth_noise", planner.depth_noise, DepthNoise.LEVELS))
        known.append((f"{at}.missing_depth", planner.missing_depth, MissingDepth.MODES))
    unknown = [(name, value, names) for name, value, names in known if value not in names]
    for name, value, names in unknown:
        yield f"{name} has no {value!r}. Known: {', '.join(names)}"
    if unknown:
        return
    if not spec.tasks or len(set(spec.tasks)) != len(spec.tasks):
        yield "tasks must name at least one task, and each only once"
    if isinstance(spec.layouts, PaperLayouts) and (free := [t for t in spec.tasks if TASKS[t].fixed_episodes is None]):
        yield f"layouts cannot be PaperLayouts, which do not exist for {', '.join(free)}. Use IidLayouts"
    if spec.instructions != "default" and (other := [t for t in spec.tasks if TASKS[t].suite != "simpler"]):
        yield f"instructions={spec.instructions!r} has no text for {', '.join(other)}"
    if planner and (planner.completion or "").startswith("second_"):
        if planner is not chosen or (planner.missing_depth, planner.depth_noise) != ("target_mixed_80", "none"):
            yield f"completion={planner.completion!r} needs a Planner run with missing_depth='target_mixed_80' alone"
    if isinstance(policy, VpVla) and policy.aggregation in ("aligned", "gripper") and policy.action_stride > LOOKAHEAD:
        yield f"aggregation={policy.aggregation!r} averages {LOOKAHEAD} steps, so action_stride cannot be longer"
    if isinstance(chosen, EpisodeSelector) and chosen.share_first_look:
        if planner.plan != "vlm" or not isinstance(policy, VpVla):
            yield "share_first_look hands a VLM plan to VP-VLA, so it needs plan='vlm' and a VpVla policy"


def servers(spec: EvalSpec) -> dict[str, tuple[str, str]]:
    """The model servers of a run: for each, the environment that it runs in and its module."""
    planner, policy = spec.planner, spec.policy
    vpvla, mimic = isinstance(policy, VpVla), isinstance(policy, MimicVideo)
    table = (
        ("policy", "starvla", "vpvla.services.policy", vpvla),
        ("policy", "mimic", "vpvla.services.mimic_video", mimic),
        ("sam", "sam31", "vpvla.services.sam31", vpvla or planner),  # one for both
        ("vlm", "vlm", "vpvla.services.vlm", vpvla or (planner and planner.plan == "vlm")),
        ("depth", "vlm", "vpvla.services.depth", planner and planner.completion == "monocular"),
    )
    return {name: (role, module) for name, role, module, used in table if used}


def model_folder(name: str, machine: Machine, revision: str | None = None) -> tuple[Path, str | None]:
    """A local folder, or the snapshot of a hub id in the local cache and its revision. Nothing is downloaded."""
    if (folder := REPO_ROOT / name).is_dir():
        return folder, None
    if name.startswith((".", "/")) or name.count("/") != 1:
        fetch = f". Fetch it with: hf download {VLM_ID} --local-dir {folder}" if name == VLM_MODEL else ""
        raise SpecError(f"The model folder {folder} does not exist{fetch}")
    cache = machine.hf_home / "hub"
    repo = cache / f"models--{name.replace('/', '--')}"
    main = repo / "refs" / "main"
    revision = revision or (main.read_text(encoding="utf-8").strip() if main.is_file() else "main")
    if not (snapshot := repo / "snapshots" / revision).is_dir():
        raise _not_cached(name, revision, cache)
    return snapshot, revision


def _not_cached(name: str, revision: str, cache: Path) -> SpecError:
    fetch = f"hf download {name} --revision {revision} --cache-dir {cache}"
    return SpecError(f"{name} at revision {revision} is not in {cache}. Fetch it with: {fetch}")


def find_inputs(spec: EvalSpec, machine: Machine) -> dict[str, tuple[Path, str | None]]:
    """Every model file or folder that a process loads, except mimic-video's T5, with its Hugging Face revision."""
    policy, planner, found = spec.policy, spec.planner, {}
    if isinstance(policy, VpVla):
        found["policy"] = policy.ckpt, None
        found["policy_config"] = run_file(policy.ckpt, CONFIG_FILE), None
        found["policy_stats"] = run_file(policy.ckpt, STATISTICS_FILE), None
        found["policy_base"] = _base_model(policy, machine)
    if isinstance(policy, MimicVideo):
        if (released := machine.mimic_checkpoints) is None:
            raise SpecError("mimic-video needs mimic_checkpoints in the machine file, or MIMIC_CHECKPOINTS")
        own = policy.weights
        decoder = released / "action_decoder" / f"{EXPERIMENT}_{ACTION_ITERATION}.pt"
        found["policy"] = own.action_model if own else decoder, None
        found["policy_stats"] = own.stats if own else released / "dataset_statistics" / "bridge.json", None
        found["policy_video"] = released / "video_backbone" / f"{VIDEO_MODEL}.pt", None
    needed = servers(spec)
    if "sam" in needed and machine.sam31_checkpoint:
        found["sam"] = machine.sam31_checkpoint, None
    elif "sam" in needed:
        folder, revision = model_folder(SAM_MODEL, machine, SAM_REVISION)
        if not (folder / SAM_FILE).is_file():
            raise _not_cached(SAM_MODEL, revision, machine.hf_home / "hub")
        found["sam"] = folder / SAM_FILE, revision
    if "vlm" in needed:
        found["vlm"] = model_folder(VLM_MODEL, machine)
    if "depth" in needed:
        found["depth"] = model_folder(DEPTH_MODEL, machine)
    if planner and planner.missing_depth in MEASURED:
        if machine.depth_bank is None:
            raise SpecError(
                f"missing_depth={planner.missing_depth!r} needs depth_bank in the machine file, or VPVLA_DEPTH_BANK"
            )
        found["depth_bank"] = machine.depth_bank, None
    if isinstance(spec.controller, (EpisodeSelector, MoveSelector)):
        found["selector"] = spec.controller.model, None
    if missing := [f"{role} ({path})" for role, (path, _) in found.items() if not path.exists()]:
        raise SpecError(f"Model files that do not exist: {', '.join(missing)}")
    return found


def policy_config(ckpt: Path) -> DictConfig:
    """The config.yaml that a checkpoint of VP-VLA was trained with, if `vpvla.policy_io` describes the same policy."""
    from omegaconf import OmegaConf  # PyYAML alone would read 1e-05 as text

    path = run_file(ckpt, CONFIG_FILE)
    if missing := [str(file) for file in (ckpt, path) if not file.is_file()]:
        raise SpecError(f"VP-VLA needs files that do not exist: {', '.join(missing)}")
    config = OmegaConf.load(path)
    try:
        check_config(config)
    except ValueError as exc:
        raise SpecError(f"{path}: {exc}") from exc
    return config


def _base_model(policy: VpVla, machine: Machine) -> tuple[Path, str | None]:
    """The model whose tokenizer and settings a checkpoint of VP-VLA needs."""
    model = policy_config(policy.ckpt).framework
    chunk = 1 + model.action_model.future_action_window_size
    if policy.action_stride > chunk:
        raise SpecError(f"action_stride is {policy.action_stride}, but the policy predicts {chunk} actions")
    try:
        return model_folder(model.qwenvl.base_vlm, machine)
    except SpecError as exc:
        raise SpecError(f"{run_file(policy.ckpt, CONFIG_FILE)}: {exc}") from exc


def read_inputs(spec: EvalSpec, machine: Machine) -> dict[str, Input]:
    digests: dict[Path, str] = {}  # the policy's base model is often the VLM

    def identify(role: str, path: Path, revision: str | None) -> Input:
        # A checkpoint of VP-VLA replaces every weight of its base model, so only the other files of that count.
        suffixes = MODEL_FILES - WEIGHTS if role == "policy_base" else MODEL_FILES
        files = [p for p in sorted(path.glob("*")) if p.suffix in suffixes] if path.is_dir() else [path]
        if not files:
            raise SpecError(f"The folder of input {role} has no model files: {path}")
        for file in {f.resolve() for f in files} - digests.keys():
            digests[file] = file_digest(file)
        return Input(path=path, sha256={f.name: digests[f.resolve()] for f in files}, revision=revision)

    inputs = {role: identify(role, *place) for role, place in find_inputs(spec, machine).items()}
    if "sam" in inputs and inputs["sam"].revision and [*inputs["sam"].sha256.values()] != [SAM_SHA256]:
        raise SpecError(f"{inputs['sam'].path} is not the file of revision {SAM_REVISION}")
    if "selector" in inputs and "calibration" in read_json(inputs["selector"].path):
        if isinstance(spec.controller, MoveSelector) or spec.controller.share_first_look:
            raise SpecError("A calibrated selector needs independent controllers and one choice for each episode")
    return inputs


def make_manifest(spec: EvalSpec, machine: Machine, gpu: int) -> Manifest:
    environment = inventory(machine, {"simpler", *(role for role, _ in servers(spec).values())})
    if missing := [f"{role}_python ({machine.python(role)})" for role, found in environment.items() if not found]:
        raise SpecError(f"Interpreters that do not exist: {', '.join(missing)}")
    if not machine.simplerenv_path.is_dir():
        raise SpecError(f"simplerenv_path does not exist: {machine.simplerenv_path}")
    return Manifest(
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        spec=spec,
        gpu=gpu,
        simulator=machine.simplerenv_path,
        store=machine.store,
        inputs=read_inputs(spec, machine),
        code=read_source(REPO_ROOT, CODE),
        simulator_code=read_source(machine.simplerenv_path, SIMULATOR),
        environment=environment,
    )
