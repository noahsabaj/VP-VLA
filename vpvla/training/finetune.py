"""Pure-Python 1-GPU VP-VLA fine-tuning launcher (replaces legacy `run_finetune_1gpu.sh`)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

from vpvla.config import REPO_ROOT, MachineConfig
from vpvla.runner.gpu_guard import wrap_command
from vpvla.schema import current_git_commit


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
    return [str(name) for name, _, _ in mix]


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

    ckpt = Path(cfg.ckpt or machine.default_ckpt)
    config_yaml = Path(cfg.config_yaml) if cfg.config_yaml else ckpt.parent.parent / "config.yaml"
    run_root = Path(cfg.run_root) if cfg.run_root else REPO_ROOT / "playground" / "Checkpoints"
    run_dir = run_root / cfg.run_id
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
        "starVLA/config/deepseeds/deepspeed_zero2.yaml",
        "--num_processes",
        "1",
        "--main_process_port",
        str(cfg.port),
        "starVLA/training/train_starvla_visual_prompt.py",
        "--config_yaml",
        str(config_yaml),
        "--is_debug",
        "false",
        "--run_root_dir",
        str(run_root),
        "--run_id",
        cfg.run_id,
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
        "--datasets.vla_data.data_mix",
        cfg.data_mix,
        "--datasets.vla_data.per_device_batch_size",
        str(cfg.batch_size),
        "--datasets.vla_data.num_workers",
        str(cfg.workers),
        "--trainer.pretrained_checkpoint",
        str(ckpt),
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
        str(Path(cfg.validation_root).resolve()) if cfg.validation_root else "null",
        "--trainer.validation_vp_dir",
        str(Path(cfg.validation_vp_dir).resolve()) if cfg.validation_vp_dir else "null",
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


def launch_finetune(cfg: FinetuneConfig, machine: MachineConfig, *, dry_run: bool = False) -> Path:
    """Validate inputs, check GPU availability, and run 1-GPU VP-VLA fine-tuning."""
    cmd, run_dir, datasets = build_finetune_command(cfg, machine)
    if dry_run:
        print(f"DRY RUN finetune {cfg.run_id} (sets: {' '.join(datasets)})")
        print(f"CUDA_VISIBLE_DEVICES={cfg.gpu} {' '.join(cmd)}")
        return run_dir

    if not os.path.isfile(cmd[0]):
        raise FileNotFoundError(f"accelerate executable not found next to STARVLA_PYTHON: {cmd[0]}")
    ckpt = Path(cfg.ckpt or machine.default_ckpt)
    config_yaml = Path(cfg.config_yaml) if cfg.config_yaml else ckpt.parent.parent / "config.yaml"
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    if not config_yaml.is_file():
        raise FileNotFoundError(f"Training config.yaml not found: {config_yaml}")
    for ds in datasets:
        if not (Path(cfg.data_root) / ds / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"Missing LeRobot dataset {Path(cfg.data_root) / ds}")
        if not (Path(cfg.vp_dir) / ds).is_dir():
            raise FileNotFoundError(f"Missing visual prompts dir {Path(cfg.vp_dir) / ds}")
    if cfg.validation_root and cfg.validation_vp_dir:
        from starVLA.training.action_probe import validate_split

        validate_split(Path(cfg.data_root), Path(cfg.validation_root), datasets)
        for ds in datasets:
            if not (Path(cfg.validation_vp_dir) / ds).is_dir():
                raise FileNotFoundError(f"Missing validation prompts dir {Path(cfg.validation_vp_dir) / ds}")
            if (Path(cfg.validation_vp_dir) / ds).samefile(Path(cfg.vp_dir) / ds):
                raise ValueError("Use separate visual prompts for validation")

    if not cfg.allow_busy_gpu:
        pids = subprocess.check_output(
            ["nvidia-smi", "-i", str(cfg.gpu), "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True,
        ).strip()
        if pids:
            raise RuntimeError(f"GPU {cfg.gpu} is busy (PIDs: {pids}); pass --allow-busy-gpu to override")

    cmd = wrap_command(cmd, machine.starvla_python, machine.off_limits_gpus)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "launch.txt").write_text(
        f"git {current_git_commit(REPO_ROOT)}\n"
        f"sets: {' '.join(datasets)}\n"
        f"CUDA_VISIBLE_DEVICES={cfg.gpu} {' '.join(cmd)}\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.gpu)
    if machine.off_limits_gpus:
        env["OFF_LIMITS_GPUS"] = ",".join(map(str, machine.off_limits_gpus))
    env["WANDB_MODE"] = "offline"
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{existing_pp}" if existing_pp else str(REPO_ROOT)

    with (run_dir / "train.log").open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd, cwd=str(REPO_ROOT), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
            log_fh.write(line)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Fine-tuning exited with code {rc}; see {run_dir / 'train.log'}")
    return run_dir
