"""StarVLA Visual Prompt Training Script (QwenOFT + inline VP prediction)."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import Accelerator, DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import get_scheduler

from starVLA.dataloader import build_dataloader
from starVLA.model.framework import build_framework
from starVLA.training.action_probe import action_errors, probe_digest, validation_batch
from starVLA.training.trainer_utils.trainer_tools import (
    TrainerUtils,
    build_param_lr_groups,
    normalize_dotlist_args,
)

os.environ["TOKENIZERS_PARALLELISM"] = "false"
logger = get_logger(__name__)


def setup_directories(cfg) -> Path:
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)
    if not dist.is_initialized() or dist.get_rank() == 0:
        (output_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    if dist.is_initialized():
        dist.barrier()
    return output_dir


def setup_optimizer_and_scheduler(model, cfg):
    optimizer = torch.optim.AdamW(
        build_param_lr_groups(model=model, cfg=cfg),
        lr=cfg.trainer.learning_rate.base,
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )
    if dist.is_initialized() and dist.get_rank() == 0:
        for group in optimizer.param_groups:
            logger.info(f"LR Group {group['name']}: lr={group['lr']}, num_params={len(group['params'])}")
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=cfg.trainer.num_warmup_steps,
        num_training_steps=cfg.trainer.max_train_steps,
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
    )
    return optimizer, lr_scheduler


class VisualPromptTrainer(TrainerUtils):
    """Unified VLA + Visual Prompt trainer (supports inline VP samples from the VLA batch)."""

    def __init__(
        self,
        cfg,
        model,
        vla_train_dataloader,
        optimizer,
        lr_scheduler,
        accelerator,
        *,
        vp_train_dataloader=None,
        inline_vp: bool = True,
    ):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.vp_train_dataloader = vp_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        self.inline_vp = inline_vp
        self.completed_steps = 0
        self.probes = {}
        self.probe_hashes = {}
        validation = validation_batch(cfg, vla_train_dataloader.dataset, inline_vp=inline_vp)
        if validation is not None:
            self.probes["validation"] = (validation, [])
            self.probe_hashes["validation"] = probe_digest(validation)
        self.vp_loss_scale = getattr(cfg.trainer.loss_scale, "visual_prompt", 0.1)
        self.vp_max_samples_per_batch = int(getattr(cfg.datasets.vla_data, "vp_max_samples_per_batch", 8))
        self.total_batch_size = (
            cfg.datasets.vla_data.per_device_batch_size
            * accelerator.num_processes
            * accelerator.gradient_accumulation_steps
        )

    def prepare_training(self):
        rank = dist.get_rank() if dist.is_initialized() else 0
        set_seed((self.config.seed + rank) if hasattr(self.config, "seed") else (rank + 3047))

        pretrained = getattr(self.config.trainer, "pretrained_checkpoint", None)
        if pretrained:
            self.model = self.load_pretrained_backbones(
                self.model, pretrained, reload_modules=getattr(self.config.trainer, "reload_modules", None)
            )
        self.model = self.freeze_backbones(
            self.model, freeze_modules=getattr(self.config.trainer, "freeze_modules", None)
        )
        self.print_trainable_parameters(self.model)

        if self.vp_train_dataloader is not None:
            self.model, self.optimizer, self.vla_train_dataloader, self.vp_train_dataloader = (
                self.setup_distributed_training(
                    self.accelerator, self.model, self.optimizer, self.vla_train_dataloader, self.vp_train_dataloader
                )
            )
        else:
            self.model, self.optimizer, self.vla_train_dataloader = self.setup_distributed_training(
                self.accelerator, self.model, self.optimizer, self.vla_train_dataloader
            )

        if self.accelerator.is_main_process:
            import wandb

            self.tracker = wandb.init(
                name=self.config.run_id,
                dir=os.path.join(self.config.output_dir, "wandb"),
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                group="vla-visual-prompt-train",
            )
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        if self.accelerator.is_main_process:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.accelerator.wait_for_everyone()

        if pretrained and getattr(self.config.trainer, "is_resume", False):
            self.accelerator.load_state(self.config.resume_from_checkpoint)
            self.accelerator.print(f"Resumed from checkpoint: {self.config.resume_from_checkpoint}")

    def _save_checkpoint(self):
        try:
            state_dict = self.accelerator.get_state_dict(self.model)
            if self.accelerator.is_main_process:
                ckpt_prefix = os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}")
                torch.save(state_dict, ckpt_prefix + "_pytorch_model.pt")
                with open(os.path.join(self.config.output_dir, "summary.jsonl"), "a") as f:
                    f.write(json.dumps({"steps": self.completed_steps}) + "\n")
                OmegaConf.save(self.config, Path(self.config.output_dir) / "config.yaml")
                self.accelerator.print(f"Checkpoint saved at {ckpt_prefix}")
        except Exception as exc:
            raise RuntimeError(f"Checkpoint saving failed at step {self.completed_steps}") from exc
        finally:
            self.accelerator.wait_for_everyone()

    def _next_from(self, attr_iter: str, attr_epoch: str, loader):
        try:
            return next(getattr(self, attr_iter))
        except StopIteration:
            it, ep = TrainerUtils._reset_dataloader(loader, getattr(self, attr_epoch, 0))
            setattr(self, attr_iter, it)
            setattr(self, attr_epoch, ep)
            return next(it)

    def _get_next_batch(self):
        batch_vla = self._next_from("vla_iter", "vla_epoch_count", self.vla_train_dataloader)
        batch_vp = (
            self._next_from("vp_iter", "vp_epoch_count", self.vp_train_dataloader)
            if self.vp_train_dataloader is not None
            else []
        )
        return batch_vla, batch_vp

    def _select_vp_samples(self, batch_vla, batch_vp, *, fixed=False):
        if not self.inline_vp:
            return batch_vp, len(batch_vp)
        vp = [s for s in batch_vla if s.get("has_vp", False)]
        if len(vp) > self.vp_max_samples_per_batch:
            vp = vp[: self.vp_max_samples_per_batch] if fixed else random.sample(vp, self.vp_max_samples_per_batch)
        cnt = torch.tensor([len(vp)], dtype=torch.int64, device=self.accelerator.device)
        if dist.is_initialized():
            dist.all_reduce(cnt, op=dist.ReduceOp.MIN)
        return vp, int(cnt.item())

    def _vp_forward_loss(self, vp_samples):
        if self.inline_vp:
            imgs = [[s["vp_image_overlayed"]] for s in vp_samples]
            insts = [f"{s['vp_instruction']}\nAnswer: {s['vp_answer']}" for s in vp_samples]
        else:
            imgs = [[s["image"]] for s in vp_samples]
            insts = [f"{s['instruction']}\nAnswer: {s['answer']}" for s in vp_samples]
        vp_inputs = self.model.qwen_vl_interface.build_qwenvl_inputs(images=imgs, instructions=insts)
        vp_inputs.setdefault("labels", vp_inputs["input_ids"].clone())
        return self.model.qwen_vl_interface(**vp_inputs).loss

    def _train_step(self, batch_vla, batch_vp):
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                action_loss = self.model.forward(batch_vla)["action_loss"]
                total_loss = action_loss * self.config.trainer.loss_scale.vla
            self.accelerator.backward(total_loss)

            vp_samples, min_vp = self._select_vp_samples(batch_vla, batch_vp)
            vp_loss = torch.tensor(0.0, device=self.accelerator.device)
            if min_vp > 0 and self.vp_loss_scale > 0:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    raw_vp = self._vp_forward_loss(vp_samples)
                    if raw_vp is not None:
                        vp_loss = raw_vp * self.vp_loss_scale
                if vp_loss.requires_grad:
                    self.accelerator.backward(vp_loss)

            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)
            self.optimizer.step()
            self.lr_scheduler.step()
            return {
                "action_dit_loss": action_loss.item(),
                "vp_loss": vp_loss.item(),
                "num_vp_samples": len(vp_samples),
                "min_vp_across_ranks": min_vp,
            }

    @torch.no_grad()
    def eval_action_model(self, step_metrics: dict | None = None) -> dict:
        """Probe fixed examples in evaluation mode. A failed probe never becomes a low loss."""
        step_metrics = {} if step_metrics is None else step_metrics
        metrics = {}
        was_training = self.model.training
        self.model.eval()
        try:
            model = self.accelerator.unwrap_model(self.model)
            horizon = self.config.framework.action_model.future_action_window_size + 1
            for split, (batch_vla, batch_vp) in self.probes.items():
                pred = model.predict_action(examples=batch_vla)["normalized_actions"]
                stats = action_errors(pred, batch_vla, horizon)
                vp_samples, min_vp = self._select_vp_samples(batch_vla, batch_vp, fixed=True)
                if min_vp > 0:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = self._vp_forward_loss(vp_samples)
                    if loss is not None:
                        stats.update(vp_loss=loss.item(), vp_samples=len(vp_samples))
                metrics.update({f"{split}_{k}": v for k, v in stats.items()})
            if self.accelerator.is_main_process:
                record = {"step": self.completed_steps, "probe_sha256": self.probe_hashes, **metrics}
                with (Path(self.config.output_dir) / "action_probes.jsonl").open("a") as f:
                    f.write(json.dumps(record, allow_nan=False) + "\n")
                step_metrics.update(metrics)
        finally:
            self.model.train(was_training)
        return step_metrics

    def train(self):
        if self.accelerator.is_main_process:
            logger.info(
                f"Training steps={self.config.trainer.max_train_steps}, total_bs={self.total_batch_size}, "
                f"vp_scale={self.vp_loss_scale}, inline_vp={self.inline_vp}"
            )
        self.vla_iter = iter(self.vla_train_dataloader)
        self.vp_iter = iter(self.vp_train_dataloader) if self.vp_train_dataloader is not None else None
        pbar = tqdm(range(self.config.trainer.max_train_steps), disable=not self.accelerator.is_local_main_process)

        while self.completed_steps < self.config.trainer.max_train_steps:
            t0 = time.perf_counter()
            batch_vla, batch_vp = self._get_next_batch()
            data_time = time.perf_counter() - t0
            if "train_probe" not in self.probes:
                self.probes["train_probe"] = (batch_vla, batch_vp)
                self.probe_hashes["train_probe"] = probe_digest(batch_vla)
                self.eval_action_model()
            t1 = time.perf_counter()
            metrics = self._train_step(batch_vla, batch_vp)
            t2 = time.perf_counter()

            if self.accelerator.sync_gradients:
                pbar.update(1)
                self.completed_steps += 1
            if self.accelerator.is_local_main_process:
                pbar.set_postfix({"data_times": f"{data_time:.3f}", "model_times": f"{t2 - t1:.3f}"})
            if not self.accelerator.sync_gradients:
                continue
            if self.completed_steps == self.config.trainer.max_train_steps or (
                self.completed_steps % self.config.trainer.eval_interval == 0
            ):
                metrics = self.eval_action_model(metrics)

            metrics["data_time"], metrics["model_time"] = data_time, t2 - t1
            if self.completed_steps % self.config.trainer.logging_frequency == 0 and self.accelerator.is_main_process:
                metrics["learning_rate"] = self.lr_scheduler.get_last_lr()[0]
                metrics["epoch"] = round(self.completed_steps / len(self.vla_train_dataloader), 2)
                self.tracker.log(metrics, step=self.completed_steps)
                logger.info(f"Step {self.completed_steps}, Metrics: {metrics}")
            if self.completed_steps > 0 and self.completed_steps % self.config.trainer.save_interval == 0:
                self._save_checkpoint()

        state_dict = self.accelerator.get_state_dict(self.model)
        if self.accelerator.is_main_process:
            final_dir = Path(self.config.output_dir) / "final_model"
            final_dir.mkdir(parents=True, exist_ok=True)
            torch.save(state_dict, final_dir / "pytorch_model.pt")
            self.tracker.finish()
        self.accelerator.wait_for_everyone()


class InlineVPTrainer(VisualPromptTrainer):
    """Compatibility subclass defaulting to `inline_vp=True`."""

    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        super().__init__(cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator, inline_vp=True)


def main(cfg) -> None:
    accelerator = Accelerator(deepspeed_plugin=DeepSpeedPlugin())
    accelerator.print(accelerator.state)
    setup_directories(cfg=cfg)
    set_seed(cfg.get("seed", 3047))
    vla = build_framework(cfg)
    vla_train_dataloader = build_dataloader(cfg=cfg, dataset_py=cfg.datasets.vla_data.dataset_py)
    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        dist.barrier()
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)
    use_inline_vp = bool(getattr(cfg, "use_inline_vp", True))
    trainer = VisualPromptTrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
        inline_vp=use_inline_vp,
    )
    trainer.prepare_training()
    trainer.train()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, required=True, help="Path to YAML config")
    args, clipargs = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config_yaml), OmegaConf.from_dotlist(normalize_dotlist_args(clipargs)))
    if cfg.is_debug and dist.is_initialized() and dist.get_rank() == 0:
        import debugpy

        debugpy.listen(("0.0.0.0", 10092))
        debugpy.wait_for_client()
    main(cfg)
