"""Fine-tune VP-VLA on one GPU: one resolved config.yaml, the training contract, and then the training."""

from __future__ import annotations

import json
import re
import runpy
import shlex
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from vpvla.codec import SpecError, encode
from vpvla.machine import Machine
from vpvla.policy_io import CONFIG_FILE
from vpvla.processes import Processes
from vpvla.provenance import read_source
from vpvla.resolve import model_folder, policy_config
from vpvla.runner.servers import child_env
from vpvla.spec import TrainSpec
from vpvla.store import REPO_ROOT

if TYPE_CHECKING:
    from omegaconf import DictConfig

MIXTURES = "starVLA/dataloader/gr00t_lerobot/mixtures.py"
ACCELERATE_CONFIG = "starVLA/config/deepseeds/deepspeed_zero2.yaml"
TRAINER = "starVLA/training/train_starvla_visual_prompt.py"
PORT = 29517
LANGUAGE_MODEL = "qwen_vl_interface.model.model.language_model"


def mixture_datasets(data_mix: str) -> list[str]:
    known = runpy.run_path(str(REPO_ROOT / MIXTURES))["DATASET_NAMED_MIXTURES"]  # its package would load torch
    if data_mix not in known:
        raise SpecError(f"data_mix has no {data_mix!r}. Known: {', '.join(known)}")
    return [name for name, _ in known[data_mix]]


def training_config(spec: TrainSpec, run_dir: Path, machine: Machine) -> DictConfig:
    """Everything that the trainer reads: the config.yaml of `ckpt` with the settings of `spec`.

    It is saved as <run_dir>/config.yaml, where an evaluation or another fine-tune of the new checkpoint finds it.
    """
    from omegaconf import OmegaConf

    if "${" in json.dumps(encode(TrainSpec, spec)):
        raise SpecError("No setting may have ${, which stands for another setting in config.yaml")
    config = policy_config(spec.ckpt)
    config.pop("run_root_dir", None)  # of the run that made the checkpoint
    base = spec.base_vlm or config.framework.qwenvl.base_vlm
    try:
        folder, revision = model_folder(base, machine)
    except SpecError as exc:
        raise SpecError(f"base_vlm: {exc}") from exc
    frozen = ["qwen_vl_interface.model.model.visual", f"{LANGUAGE_MODEL}.embed_tokens"]
    frozen += [f"{LANGUAGE_MODEL}.layers.{i}" for i in range(spec.frozen_layers)]
    held_out = spec.validation
    settings = {
        "run_id": spec.name,
        "output_dir": str(run_dir),
        "wandb_entity": None,
        "use_inline_vp": True,
        "framework": {"qwenvl": {"base_vlm": str(folder) if revision else base}},
        "datasets": {
            "vla_data": {
                "dataset_py": "visual_prompt_datasets_inline_vp",
                "data_root_dir": str(spec.data_root),
                "visual_prompt_dir": str(spec.vp_dir),
                "data_mix": spec.data_mix,
                "per_device_batch_size": spec.batch_size,
                "num_workers": spec.loader_workers,
                "store": str(machine.store),
            }
        },
        "trainer": {
            "pretrained_checkpoint": str(spec.ckpt),
            "freeze_modules": ",".join(frozen),
            "max_train_steps": spec.max_steps,
            "num_warmup_steps": spec.warmup_steps,
            "save_interval": spec.max_steps,
            "validation_root": str(held_out.data_root) if held_out else None,
            "validation_vp_dir": str(held_out.vp_dir) if held_out else None,
        },
    }
    return OmegaConf.merge(config, settings)


def _layout_groups(dataset: Path) -> set[tuple[str, int]]:
    """The layouts of a dataset, by seed and index. All wordings, controllers and tasks of one layout are one group."""
    groups: dict[int, tuple[str, int]] = {}
    sources, episodes = (
        [json.loads(line) for line in (dataset / "meta" / name).read_text(encoding="utf-8").splitlines()]
        for name in ("sources.jsonl", "episodes.jsonl")
    )
    for source in sources:
        match = re.fullmatch(r"[^/]+/(e?[0-9]+|None)/([0-9]+)", source["episode_key"])
        if match is None or source["episode_index"] in groups:
            raise SpecError(f"Invalid or repeated episode in {dataset}/meta/sources.jsonl: {source}")
        groups[source["episode_index"]] = match[1], int(match[2])
    if not groups or sorted(groups) != sorted(episode["episode_index"] for episode in episodes):
        raise SpecError(f"sources.jsonl and episodes.jsonl in {dataset}/meta list other episodes")
    return set(groups.values())


def _check_files(spec: TrainSpec, datasets: list[str], accelerate: Path) -> None:
    """Find now what would otherwise stop the trainer after minutes, or make its validation meaningless."""
    held_out = spec.validation
    needed = [accelerate]
    for part in filter(None, (spec, held_out)):
        for name in datasets:
            needed += [part.data_root / name / "meta" / "info.json", part.vp_dir / name]
            needed += [part.data_root / name / "meta" / "sources.jsonl"] if held_out else []
    if missing := [str(path) for path in needed if not path.exists()]:
        raise SpecError(f"Files or folders that do not exist: {', '.join(missing)}")
    if held_out is None:
        return
    if any((held_out.vp_dir / name).samefile(spec.vp_dir / name) for name in datasets):
        raise SpecError("validation.vp_dir must have other visual prompts than vp_dir")
    train, probe = (
        set().union(*(_layout_groups(part.data_root / name) for name in datasets)) for part in (spec, held_out)
    )
    if shared := train & probe:
        raise SpecError(f"The training and validation data share {len(shared)} layouts")


def launch_finetune(
    spec: TrainSpec, machine: Machine, *, gpu: int = 0, allow_busy_gpu: bool = False, dry_run: bool = False
) -> Path:
    """Run the fine-tune, or check its settings and files and show what would run."""
    from omegaconf import OmegaConf

    machine.check_gpu(gpu)
    run_dir, datasets = machine.run_dir(spec.name), mixture_datasets(spec.data_mix)
    if run_dir.exists():
        raise SpecError(f"{run_dir} already exists. Choose a new name")
    config = OmegaConf.to_yaml(training_config(spec, run_dir, machine))
    accelerate = machine.python("starvla").parent / "accelerate"
    _check_files(spec, datasets, accelerate)

    command = [accelerate, "launch", "--config_file", ACCELERATE_CONFIG, "--num_processes", "1"]
    command = [*map(str, [*command, "--main_process_port", PORT, TRAINER, run_dir / CONFIG_FILE])]
    # Two processes with one config. starVLA/training/contract.py says why the check is a process of its own.
    stages = {"contract": [*command, "--contract"], "train": command}
    launch = f"git {read_source(REPO_ROOT, []).commit}\nsets: {' '.join(datasets)}\n"
    launch += f"off-limits GPUs: {', '.join(map(str, machine.off_limits_gpus)) or 'none'}\n"
    for stage in stages.values():
        launch += f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} {shlex.join(stage)}\n"
    if dry_run:
        print(f"DRY RUN: {spec.name} -> {run_dir}\n{launch}\n{config}", end="")
        return run_dir

    if not allow_busy_gpu:
        query = ["nvidia-smi", "-i", str(gpu), "--query-compute-apps=pid", "--format=csv,noheader"]
        if pids := subprocess.check_output(query, text=True).split():
            raise SpecError(f"GPU {gpu} is busy (PIDs: {', '.join(pids)}). Pass --allow-busy-gpu to use it anyway")
    run_dir.mkdir(parents=True)
    (run_dir / CONFIG_FILE).write_text(config, encoding="utf-8")
    (run_dir / "launch.txt").write_text(launch, encoding="utf-8")
    env = {**child_env(gpu), "WANDB_MODE": "offline", "TOKENIZERS_PARALLELISM": "false"}
    with Processes(machine.off_limits_gpus) as children:
        for name, stage in stages.items():
            children.start(name, stage, run_dir / f"{name}.log", env)
            children.wait([name], echo=True)
    return run_dir
