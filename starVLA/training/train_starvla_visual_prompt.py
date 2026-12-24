"""StarVLA Visual Prompt Training Script (QwenOFT + inline VP prediction)."""

from __future__ import annotations

import argparse
import json
import logging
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
from starVLA.training.contract import check_contract, config_digest, require_contract
from starVLA.training.trainer_utils.trainer_tools import (
    IGNORE_INDEX,
    TrainerUtils,
    build_param_lr_groups,
    is_main_process,
    normalize_dotlist_args,
)
from vpvla.processes import exit_with_launcher

os.environ["TOKENIZERS_PARALLELISM"] = "false"
logger = get_logger(__name__)


def validate_config(cfg) -> None:
    """Reject settings that this trainer does not support, before anything is loaded."""
    if cfg.trainer.get("is_resume", False):
        raise ValueError("trainer.is_resume is not supported; training only starts from trainer.pretrained_checkpoint")
    if (steps := cfg.trainer.get("gradient_accumulation_steps", 1)) != 1:
        raise ValueError(f"trainer.gradient_accumulation_steps must be 1, got {steps}")
    dataset_py = cfg.datasets.vla_data.dataset_py
    if not cfg.get("use_inline_vp", True) or dataset_py != "visual_prompt_datasets_inline_vp":
        raise ValueError(
            "The visual-prompt loss needs use_inline_vp=true and dataset_py=visual_prompt_datasets_inline_vp, "
            f"got use_inline_vp={cfg.get('use_inline_vp')} and dataset_py={dataset_py}"
        )


def _answer_span(tokens: list[int], answer: str, tokenizer) -> tuple[int, int]:
    """Find the shortest token span that spells `answer`, nearest to the end of the prompt."""

    def spells(start: int, end: int) -> bool:
        return answer in tokenizer.decode(tokens[start:end], clean_up_tokenization_spaces=False)

    start = next((i for i in reversed(range(len(tokens))) if spells(i, len(tokens))), None)
    if start is None:
        raise ValueError(f"The tokenized prompt does not contain the answer {answer!r}")
    return start, next(end for end in range(start + 1, len(tokens) + 1) if spells(start, end))


def answer_labels(input_ids: torch.Tensor, attention_mask: torch.Tensor, answers: list[str], tokenizer) -> torch.Tensor:
    """Supervise only the tokens of each row's answer, not padding, image tokens or the rest of the prompt."""
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    for row, answer in enumerate(answers):
        positions = attention_mask[row].nonzero().flatten()
        start, end = _answer_span(input_ids[row, positions].tolist(), answer, tokenizer)
        span = positions[start:end]
        labels[row, span] = input_ids[row, span]
    return labels


def setup_directories(cfg) -> Path:
    cfg.output_dir = os.path.join(cfg.run_root_dir, cfg.run_id)
    output_dir = Path(cfg.output_dir)
    if is_main_process():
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
    """Trains the action head and the visual-prompt answers, both from the samples of one VLA batch."""

    def __init__(self, cfg, model, vla_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.vla_train_dataloader = vla_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        self.completed_steps = 0
        self.probes = {}
        self.probe_hashes = {}
        validation = validation_batch(cfg, vla_train_dataloader.dataset)
        if validation is not None:
            self.probes["validation"] = validation
            self.probe_hashes["validation"] = probe_digest(validation)
        self.loss_weights = {
            "vla": cfg.trainer.loss_scale.vla,
            "visual_prompt": getattr(cfg.trainer.loss_scale, "visual_prompt", 0.1),
        }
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

        self.model, self.optimizer, self.vla_train_dataloader = self.accelerator.prepare(
            self.model, self.optimizer, self.vla_train_dataloader
        )
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        if self.accelerator.is_main_process:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.accelerator.wait_for_everyone()

    def start_tracking(self):
        if self.accelerator.is_main_process:
            import wandb

            self.tracker = wandb.init(
                name=self.config.run_id,
                dir=os.path.join(self.config.output_dir, "wandb"),
                project=self.config.wandb_project,
                entity=self.config.wandb_entity,
                group="vla-visual-prompt-train",
            )
        self.accelerator.wait_for_everyone()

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

    def _get_next_batch(self):
        try:
            return next(self.vla_iter)
        except StopIteration:
            # The prepared loader advances the dataset's epoch each time it is iterated.
            self.vla_iter = iter(self.vla_train_dataloader)
            return next(self.vla_iter)

    def _select_vp_samples(self, batch, *, fixed=False):
        vp = [s for s in batch if s.get("has_vp", False)]
        if len(vp) > self.vp_max_samples_per_batch:
            vp = vp[: self.vp_max_samples_per_batch] if fixed else random.sample(vp, self.vp_max_samples_per_batch)
        cnt = torch.tensor([len(vp)], dtype=torch.int64, device=self.accelerator.device)
        if dist.is_initialized():
            dist.all_reduce(cnt, op=dist.ReduceOp.MIN)
        return vp, int(cnt.item())

    def _vp_forward_loss(self, vp_samples):
        vlm = self.model.qwen_vl_interface
        answers = [s["vp_answer"] for s in vp_samples]
        vp_inputs = vlm.build_qwenvl_inputs(
            images=[[s["vp_image_overlayed"]] for s in vp_samples],
            instructions=[f"{s['vp_instruction']}\nAnswer: {s['vp_answer']}" for s in vp_samples],
        )
        labels = answer_labels(vp_inputs["input_ids"], vp_inputs["attention_mask"], answers, vlm.processor.tokenizer)
        return vlm(**vp_inputs, labels=labels, use_cache=False).loss

    def _backward(self, loss, *, last: bool):
        """Accumulate gradients. DeepSpeed updates the weights inside backward, so tell it which one is the last.

        Accelerate 1.5.2 leaves this boundary to the caller. Newer releases set it from `sync_gradients`.
        """
        sync = self.accelerator.sync_gradients
        self.accelerator.sync_gradients = boundary = last and sync
        if hasattr(self.model, "set_gradient_accumulation_boundary"):
            self.model.set_gradient_accumulation_boundary(boundary)
        self.accelerator.backward(loss)
        self.accelerator.sync_gradients = sync

    def _train_step(self, batch):
        with self.accelerator.accumulate(self.model):
            self.optimizer.zero_grad()
            vp_samples, min_vp = self._select_vp_samples(batch)
            has_vp = min_vp > 0 and self.loss_weights["visual_prompt"] > 0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                action_loss = self.model.forward(batch)["action_loss"]
                total_loss = action_loss * self.loss_weights["vla"]
            self._backward(total_loss, last=not has_vp)

            vp_loss = torch.tensor(0.0, device=self.accelerator.device)
            if has_vp:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    vp_loss = self._vp_forward_loss(vp_samples) * self.loss_weights["visual_prompt"]
                if not vp_loss.requires_grad:
                    raise RuntimeError("The visual-prompt loss reaches no trainable parameter; set its loss_scale to 0")
                self._backward(vp_loss, last=True)

            if self.config.trainer.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)
            self.optimizer.step()
            if self.accelerator.sync_gradients:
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
            for split, batch in self.probes.items():
                pred = model.predict_action(examples=batch)["normalized_actions"]
                stats = action_errors(pred, batch)
                vp_samples, min_vp = self._select_vp_samples(batch, fixed=True)
                if min_vp > 0:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        loss = self._vp_forward_loss(vp_samples)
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
                f"loss_weights={self.loss_weights}"
            )
        self.vla_iter = iter(self.vla_train_dataloader)
        pbar = tqdm(range(self.config.trainer.max_train_steps), disable=not self.accelerator.is_local_main_process)

        while self.completed_steps < self.config.trainer.max_train_steps:
            t0 = time.perf_counter()
            batch = self._get_next_batch()
            data_time = time.perf_counter() - t0
            if "train_probe" not in self.probes:
                self.probes["train_probe"] = batch
                self.probe_hashes["train_probe"] = probe_digest(batch)
                self.eval_action_model()
            t1 = time.perf_counter()
            metrics = self._train_step(batch)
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

        if self.completed_steps % self.config.trainer.save_interval != 0:
            self._save_checkpoint()
        if self.accelerator.is_main_process:
            self.tracker.finish()
        self.accelerator.wait_for_everyone()


def main(cfg, *, contract: bool = False) -> None:
    """Train, or with `contract` only check a few real steps. Training needs a passed contract for the same config."""
    started = time.perf_counter()
    logging.basicConfig(level=logging.INFO)
    validate_config(cfg)
    digest = config_digest(cfg)
    if not contract:
        require_contract(cfg, digest)
    accelerator = Accelerator(deepspeed_plugin=DeepSpeedPlugin())
    if accelerator.gradient_accumulation_steps != 1:
        raise ValueError(f"Gradient accumulation must be 1, got {accelerator.gradient_accumulation_steps}")
    if cfg.is_debug and accelerator.is_main_process:
        import debugpy

        debugpy.listen(("127.0.0.1", 10092))
        debugpy.wait_for_client()
    accelerator.print(accelerator.state)
    setup_directories(cfg=cfg)
    set_seed(cfg.get("seed", 3047))
    vla = build_framework(cfg)
    vla_train_dataloader = build_dataloader(cfg, vla.chunk_len)
    accelerator.dataloader_config.dispatch_batches = False
    if dist.is_initialized():
        dist.barrier()
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model=vla, cfg=cfg)
    trainer = VisualPromptTrainer(
        cfg=cfg,
        model=vla,
        vla_train_dataloader=vla_train_dataloader,
        optimizer=optimizer,
        lr_scheduler=lr_scheduler,
        accelerator=accelerator,
    )
    trainer.prepare_training()
    if contract:
        check_contract(trainer, digest, started)
    else:
        trainer.start_tracking()
        trainer.train()
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    exit_with_launcher()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_yaml", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--contract", action="store_true", help="Check the training steps, write contract.json and stop")
    args, clipargs = parser.parse_known_args()
    cfg = OmegaConf.merge(OmegaConf.load(args.config_yaml), OmegaConf.from_dotlist(normalize_dotlist_args(clipargs)))
    main(cfg, contract=args.contract)
