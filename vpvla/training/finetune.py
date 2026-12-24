"""Pure-Python 1-GPU VP-VLA fine-tuning launcher (replaces legacy `run_finetune_1gpu.sh`)."""

from __future__ import annotations

import importlib.util
import json
import os
import shlex
import subprocess
from dataclasses import dataclass, replace
from pathlib import Path

from vpvla.config import MachineConfig, _load_structured_file
from vpvla.policy_io import CONFIG_FILE, check_config, run_file
from vpvla.runner.gpu_guard import wrap_command
from vpvla.runner.servers import child_env
from vpvla.schema import current_git_commit
from vpvla.store import REPO_ROOT

ACCELERATE_CONFIG = "starVLA/config/deepseeds/deepspeed_zero2.yaml"


@dataclass
class FinetuneConfig:
    run_id: str
    data_mix: str
    data_root: str
    vp_dir: str
    ckpt: str = ""
    config_yaml: str = ""
    run_root: str = ""
    base_vlm: str | None = None
    gpu: int = 0
    batch_size: int = 16
    frozen_layers: int = 24
    max_steps: int = 20000
    warmup_steps: int = 1000
    save_interval: int | None = None
    workers: int = 4
    port: int = 29517
    lr_action: float | None = None
    lr_vlm: float | None = None
    allow_busy_gpu: bool = False
    validation_root: str | None = None
    validation_vp_dir: str | None = None
    eval_interval: int | None = None


def lookup_mixture_datasets(data_mix: str) -> list[str]:
    """Load `starVLA/dataloader/gr00t_lerobot/mixtures.py` without importing heavy training deps."""
    mix_path = REPO_ROOT / "starVLA" / "dataloader" / "gr00t_lerobot" / "mixtures.py"
    spec = importlib.util.spec_from_file_location("_vpvla_mixtures", str(mix_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mix = mod.DATASET_NAMED_MIXTURES.get(data_mix)
    if mix is None:
        raise ValueError(f"Mixture {data_mix!r} not found in {mix_path}")
    return [str(name) for name, _ in mix]


def with_absolute_paths(cfg: FinetuneConfig, machine: MachineConfig) -> FinetuneConfig:
    """Fill in the default paths and make every path absolute, because the trainer runs from the repository root.

    Symlinks are kept: a checkpoint linked into a run folder must still find the config.yaml of that folder.
    """

    def absolute(path: str | Path) -> str:
        return str(Path(path).expanduser().absolute())

    ckpt = absolute(cfg.ckpt or REPO_ROOT / machine.default_ckpt)
    return replace(
        cfg,
        ckpt=ckpt,
        config_yaml=absolute(cfg.config_yaml or run_file(ckpt, CONFIG_FILE)),
        run_root=absolute(cfg.run_root or REPO_ROOT / "playground" / "Checkpoints"),
        data_root=absolute(cfg.data_root),
        vp_dir=absolute(cfg.vp_dir),
        validation_root=absolute(cfg.validation_root) if cfg.validation_root else None,
        validation_vp_dir=absolute(cfg.validation_vp_dir) if cfg.validation_vp_dir else None,
    )


def check_accelerate_config(path: Path) -> None:
    """The accelerate config names its DeepSpeed config relative to the repository root."""
    if not path.is_file():
        raise FileNotFoundError(f"Accelerate config not found: {path}")
    deepspeed = REPO_ROOT / _load_structured_file(path)["deepspeed_config"]["deepspeed_config_file"]
    if not deepspeed.is_file():
        raise FileNotFoundError(f"DeepSpeed config not found: {deepspeed}")


def build_finetune_command(cfg: FinetuneConfig, machine: MachineConfig) -> tuple[list[str], Path, list[str]]:
    """Validate settings and assemble the `accelerate launch` command without side effects."""
    save_interval = cfg.save_interval if cfg.save_interval is not None else cfg.max_steps
    if cfg.max_steps <= 0 or save_interval <= 0 or cfg.max_steps % save_interval != 0:
        raise ValueError(f"max_steps ({cfg.max_steps}) must be a positive multiple of save_interval ({save_interval})")
    if not 0 <= cfg.frozen_layers <= 36:
        raise ValueError(f"frozen_layers must be 0..36 (Qwen3-VL-4B has 36), got {cfg.frozen_layers}")
    if cfg.gpu < 0 or cfg.gpu in machine.off_limits_gpus:
        raise ValueError(f"GPU {cfg.gpu} is invalid or off limits")
    if bool(cfg.validation_root) != bool(cfg.validation_vp_dir):
        raise ValueError("Supply --validation-root and --validation-vp-dir together")
    if cfg.eval_interval is not None and cfg.eval_interval <= 0:
        raise ValueError("eval_interval must be positive")
    if cfg.run_id in ("", ".", "..") or "/" in cfg.run_id or "\\" in cfg.run_id or "${" in cfg.run_id:
        raise ValueError(f"run_id must be a plain folder name, got {cfg.run_id!r}")

    cfg = with_absolute_paths(cfg, machine)
    run_dir = Path(cfg.run_root) / cfg.run_id
    if run_dir.exists():
        raise FileExistsError(f"Fine-tune output {run_dir} already exists; choose a new run_id")

    datasets = lookup_mixture_datasets(cfg.data_mix)
    lm = "qwen_vl_interface.model.model.language_model"
    freeze_parts = ["qwen_vl_interface.model.model.visual", f"{lm}.embed_tokens"] + [
        f"{lm}.layers.{i}" for i in range(cfg.frozen_layers)
    ]

    accelerate = str(Path(machine.starvla_python).parent / "accelerate")
    cmd = [
        accelerate,
        "launch",
        "--config_file",
        ACCELERATE_CONFIG,
        "--num_processes",
        "1",
        "--main_process_port",
        str(cfg.port),
        "starVLA/training/train_starvla_visual_prompt.py",
        "--config_yaml",
        cfg.config_yaml,
        "--is_debug",
        "false",
        "--run_root_dir",
        cfg.run_root,
        "--run_id",
        json.dumps(cfg.run_id, ensure_ascii=False),  # the trainer parses values as YAML, where 001 or 1e3 is a number
        "--wandb_entity",
        "null",
        "--use_inline_vp",
        "true",
        "--datasets.vla_data.dataset_py",
        "visual_prompt_datasets_inline_vp",
        "--datasets.vla_data.data_root_dir",
        cfg.data_root,
        "--datasets.vla_data.visual_prompt_dir",
        cfg.vp_dir,
        "--datasets.vla_data.store",
        str(REPO_ROOT / machine.store),
        "--datasets.vla_data.data_mix",
        cfg.data_mix,
        "--datasets.vla_data.per_device_batch_size",
        str(cfg.batch_size),
        "--datasets.vla_data.num_workers",
        str(cfg.workers),
        "--trainer.pretrained_checkpoint",
        cfg.ckpt,
        "--trainer.reload_modules",
        "qwen_vl_interface,action_model",
        "--trainer.freeze_modules",
        ",".join(freeze_parts),
        "--trainer.max_train_steps",
        str(cfg.max_steps),
        "--trainer.num_warmup_steps",
        str(cfg.warmup_steps),
        "--trainer.save_interval",
        str(save_interval),
        "--trainer.validation_root",
        cfg.validation_root or "null",
        "--trainer.validation_vp_dir",
        cfg.validation_vp_dir or "null",
    ]
    if cfg.eval_interval is not None:
        cmd += ["--trainer.eval_interval", str(cfg.eval_interval)]
    if cfg.base_vlm:
        cmd += ["--framework.qwenvl.base_vlm", cfg.base_vlm]
    if cfg.lr_action is not None:
        cmd += ["--trainer.learning_rate.action_model", str(cfg.lr_action)]
    if cfg.lr_vlm is not None:
        cmd += ["--trainer.learning_rate.qwen_vl_interface", str(cfg.lr_vlm)]
    return cmd, run_dir, datasets


def _stages(cmd: list[str]) -> dict[str, list[str]]:
    """The two trainer processes, in order. starVLA/training/contract.py says why the check is a process of its own."""
    return {"The training contract": [*cmd, "--contract"], "Fine-tuning": cmd}


def _command_line(cmd: list[str], gpu: int) -> str:
    return f"CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES={gpu} {shlex.join(cmd)}"


def launch_finetune(cfg: FinetuneConfig, machine: MachineConfig, *, dry_run: bool = False) -> Path:
    """Validate inputs, check GPU availability and the training contract, and run 1-GPU VP-VLA fine-tuning."""
    cmd, run_dir, datasets = build_finetune_command(cfg, machine)
    if dry_run:
        print(f"DRY RUN finetune {cfg.run_id} (sets: {' '.join(datasets)})")
        for stage in _stages(cmd).values():
            print(_command_line(stage, cfg.gpu))
        return run_dir

    if not os.path.isfile(cmd[0]):
        raise FileNotFoundError(f"accelerate executable not found next to STARVLA_PYTHON: {cmd[0]}")
    check_accelerate_config(REPO_ROOT / ACCELERATE_CONFIG)
    cfg = with_absolute_paths(cfg, machine)
    if not os.path.isfile(cfg.ckpt):
        raise FileNotFoundError(f"Checkpoint not found: {cfg.ckpt}")
    if not os.path.isfile(cfg.config_yaml):
        raise FileNotFoundError(f"Training config.yaml not found: {cfg.config_yaml}")
    check_config(_load_structured_file(Path(cfg.config_yaml)))
    data_root, vp_dir = Path(cfg.data_root), Path(cfg.vp_dir)
    for ds in datasets:
        if not (data_root / ds / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"Missing LeRobot dataset {data_root / ds}")
        if not (vp_dir / ds).is_dir():
            raise FileNotFoundError(f"Missing visual prompts dir {vp_dir / ds}")
    if cfg.validation_root and cfg.validation_vp_dir:
        from starVLA.training.action_probe import validate_split

        validate_split(data_root, Path(cfg.validation_root), datasets, vp_dir, Path(cfg.validation_vp_dir))

    if not cfg.allow_busy_gpu:
        pids = subprocess.check_output(
            ["nvidia-smi", "-i", str(cfg.gpu), "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if pids:
            raise RuntimeError(f"GPU {cfg.gpu} is busy (PIDs: {pids}); pass --allow-busy-gpu to override")

    stages = _stages(wrap_command(cmd, machine.starvla_python, machine.off_limits_gpus))
    lines = "\n".join(_command_line(stage, cfg.gpu) for stage in stages.values())
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "launch.txt").write_text(
        f"git {current_git_commit(REPO_ROOT)}\nsets: {' '.join(datasets)}\n{lines}\n",
        encoding="utf-8",
    )
    env = {**child_env(machine, cfg.gpu), "WANDB_MODE": "offline"}

    with (run_dir / "train.log").open("w", encoding="utf-8") as log_fh:
        for name, stage in stages.items():
            proc = subprocess.Popen(
                stage, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log_fh.write(line)
            if rc := proc.wait():
                raise RuntimeError(f"{name} exited with code {rc}; see train.log and contract.json in {run_dir}")
    return run_dir
