"""The checks that a fine-tune must pass on real training steps before it may start.

`vpvla finetune` starts the trainer twice with the same arguments. The first process also gets `--contract`. It builds
the model, engine, optimizer, scheduler and loader as training does, takes three real `_train_step`s, runs the checks
below, writes contract.json into the run folder and exits. The second process trains, and it refuses to start without a
passed contract.json for the same config and the same code.

The throwaway state is a separate process, not a snapshot that is restored. After three steps a snapshot would have to
cover the trainable weights, DeepSpeed's flat fp32 copies of them, the Adam moments and step counts, the counters of
the engine, scheduler, optimizer wrapper and loader, and the random states of Python, NumPy, torch and CUDA. An item
that is missed changes the run without a message, and only a GPU with DeepSpeed could show it. A process that has
exited shares nothing with the next one except files. It leaves contract.json and dataset_statistics.json, which
training writes again, and the statistics and step index cached beside the dataset, which depend only on the dataset.
So training starts from the same weights, random states and batches as without a contract, and GPU memory never holds
two models.

The price is a second start: the model, the checkpoint and the dataset load once more, the samples of two epochs are
listed without decoding them, and seven more steps run. We expect two to four minutes, but nobody has measured it on a
GPU yet. contract.json records the seconds.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf

from starVLA.dataloader import action_indices
from starVLA.training.trainer_utils.trainer_tools import IGNORE_INDEX
from vpvla.config import REPO_ROOT
from vpvla.controllers.vpvla_policy import load_action_norm_stats, unnormalize_actions
from vpvla.files import atomic_write
from vpvla.provenance import file_digest

logger = logging.getLogger(__name__)
STEPS = 3
PADDED_EXAMPLES = 8
PROBED_VALUES = 256
CHECKED_ACTIONS = 32


class ContractError(RuntimeError):
    """The training code does not do what the config and the dataset declare."""


def config_digest(cfg) -> str:
    return hashlib.sha256(OmegaConf.to_yaml(cfg).encode()).hexdigest()


def _path(cfg) -> Path:
    return Path(cfg.run_root_dir) / cfg.run_id / "contract.json"


def _sources() -> dict[str, str]:
    """Digest the files of this repository that the running process has imported."""
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    packages = [REPO_ROOT.resolve() / name for name in ("starVLA", "vpvla")]
    used = sorted(f for f in files if any(f.is_relative_to(package) for package in packages))
    return {f.relative_to(REPO_ROOT.resolve()).as_posix(): file_digest(f) for f in used}


def require_contract(cfg, digest: str) -> None:
    """Refuse to train without a passed contract for this config and this code."""
    path = _path(cfg)
    if not path.is_file():
        raise ContractError(f"{path} does not exist. Start fine-tuning with `vpvla finetune`, which checks it first")
    record = json.loads(path.read_text())
    if not record["passed"]:
        raise ContractError(f"The training contract failed: {'; '.join(record['failures'])}")
    if record["config_sha256"] != digest:
        raise ContractError(f"{path} belongs to another config")
    changed = [
        name
        for name, sha in record["sources"].items()
        if not (REPO_ROOT / name).is_file() or file_digest(REPO_ROOT / name) != sha
    ]
    if changed:
        raise ContractError(f"The code changed after {path} was written: {', '.join(changed)}")


def check_contract(trainer, digest: str, started: float) -> None:
    """Check a prepared trainer, write contract.json and raise unless everything holds. The trainer is used up."""
    ready = time.perf_counter()
    report: dict = {}
    failures: list[str] = []
    batches: list = []
    # Each check needs what the earlier ones established, so stop at the first that fails.
    for name, check in (
        ("weights", _check_weights),
        ("samples", _check_samples),
        ("statistics", _check_statistics),
        ("steps", partial(_check_steps, batches)),
        ("losses", partial(_check_losses, batches)),
        ("served_actions", partial(_check_served_actions, batches)),
        ("padding", _check_padding),
    ):
        try:
            report[name] = check(trainer, failures)
        except Exception as exc:
            logger.exception("The %s check of the training contract stopped", name)
            failures.append(f"The {name} check stopped with {type(exc).__name__}: {exc}")
        if dist.is_initialized():
            ranks: list = [None] * dist.get_world_size()
            dist.all_gather_object(ranks, failures)
            failures = [failure for rank in ranks for failure in rank]
        if failures:
            break
    record = {
        "passed": not failures,
        "failures": failures,
        "config_sha256": digest,
        "seconds": {"start": round(ready - started, 1), "checks": round(time.perf_counter() - ready, 1)},
        **report,
        "sources": _sources(),
    }
    if trainer.accelerator.is_main_process:
        atomic_write(_path(trainer.config), json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    if failures:
        raise ContractError(f"Training would not do what its config and dataset declare: {'; '.join(failures)}")
    logger.info(f"Training contract passed: {record['seconds']}")


def _prefixes(paths: str | None) -> tuple[str, ...]:
    """What the parameter names of these comma-separated modules start with."""
    return tuple(f"{path.strip()}." for path in (paths or "").split(",") if path.strip())


def _check_weights(trainer, failures) -> dict:
    """The model starts from the weights of the declared checkpoint. The first values of each tensor tell."""
    cfg = trainer.config.trainer
    if not (path := cfg.get("pretrained_checkpoint")):
        return {"checkpoint": None}
    saved = torch.load(path, map_location="cpu", mmap=True)
    parts = _prefixes(cfg.get("reload_modules"))
    names = [name for name in saved if not parts or name.startswith(parts)]
    held = trainer.accelerator.unwrap_model(trainer.model).state_dict()
    other = []
    for name in names:
        found = held[name].flatten()[:PROBED_VALUES].cpu()
        if not torch.equal(found, saved[name].flatten()[:PROBED_VALUES].to(found.dtype)):
            other.append(name)
    if other or not names:
        failures.append(f"{len(other)} of {len(names)} tensors do not come from {path}: {other[:3]}")
    return {"checkpoint": str(path), "tensors": len(names)}


def _sample_keys(dataset, indices) -> list[tuple]:
    """Name the frame behind each index, without reading it."""
    picked = [(index, *dataset.sample_step(index)) for index in indices]
    return [(index, ds.dataset_name, int(episode), int(step)) for index, ds, episode, step in picked]


def _epoch_keys(loader) -> list[tuple]:
    """Iterate one epoch of the real loader and its workers. PyTorch prefers `__getitems__` over decoding samples."""
    dataset = loader.dataset
    dataset.__getitems__ = partial(_sample_keys, dataset)
    try:
        return [tuple(key) for batch in loader for key in batch]
    finally:
        del dataset.__getitems__


def _check_samples(trainer, failures) -> dict:
    """A second epoch draws other samples than the first, and both stay inside the dataset."""
    loader = trainer.vla_train_dataloader
    lengths = {
        (ds.dataset_name, int(episode)): int(length)
        for ds in loader.dataset.datasets
        for episode, length in zip(ds.trajectory_ids, ds.trajectory_lengths, strict=True)
    }
    epochs = [_epoch_keys(loader) for _ in range(2)]
    frames = [Counter(key[1:] for key in epoch) for epoch in epochs]
    outside = [key for epoch in epochs for key in epoch if not 0 <= key[3] < lengths.get(key[1:3], 0)]
    if not all(epochs):
        failures.append("The loader returns no samples")
    if outside:
        failures.append(f"{len(outside)} samples lie outside the dataset, first {outside[0][1:]}")
    # An order without replacement also repeats its samples, but only because it uses every frame.
    if epochs[0] == epochs[1] or (frames[0] == frames[1] and len(frames[0]) < sum(lengths.values())):
        failures.append(f"The second epoch repeats the {len(epochs[0])} samples of the first")
    return {
        "frames": sum(lengths.values()),
        "samples_per_epoch": [len(epoch) for epoch in epochs],
        "distinct_frames": [len(f) for f in frames] + [len(frames[0] | frames[1])],
    }


def _check_statistics(trainer, failures) -> dict:
    """With the statistics that training saves, the policy client turns a target back into the recorded action."""
    dataset = trainer.vla_train_dataloader.dataset
    statistics = load_action_norm_stats(Path(trainer.checkpoint_dir) / "steps_0_pytorch_model.pt")
    lowest, highest = (unnormalize_actions(np.full((1, 7), end), statistics)[0] for end in (-1.0, 1.0))
    tolerance = 0.01 * np.abs(highest - lowest) + 1e-6
    checked = 0
    for index in range(min(len(dataset), CHECKED_ACTIONS)):
        ds, episode, step = dataset.sample_step(index)
        raw = ds.get_step_data(episode, step)
        recorded = np.concatenate([raw[key] for key in ds.modality_keys["action"]], axis=1)
        target = dataset[index]["action"]
        served = unnormalize_actions(target, statistics)
        # A target of 1 or -1 may stand for any value beyond the normalized range.
        wrong = (np.abs(target) < 1) & (np.abs(served - recorded) > tolerance)
        if wrong.any():
            row, column = np.argwhere(wrong)[0]
            failures.append(
                f"{ds.dataset_name} episode {episode} step {step + row}: value {column} of the action was recorded as "
                f"{recorded[row, column]:.4g}, but the policy client makes {served[row, column]:.4g} of its target"
            )
            break
        checked += 1
    return {"examples": checked}


def _updates(trainer) -> int:
    """Count the updates that the optimizer has applied."""
    engine = trainer.model
    if hasattr(engine, "global_steps"):  # DeepSpeed also counts the steps that it skips after an overflow
        return engine.global_steps - engine.skipped_steps
    return max((int(state["step"]) for state in trainer.optimizer.state.values()), default=0)


def _observe(trainer, batch) -> SimpleNamespace:
    """Run one real `_train_step` and record what it did. The hooks also see gradients that ZeRO moves away at once."""
    model = trainer.accelerator.unwrap_model(trainer.model)
    norms: dict[str, torch.Tensor] = {}
    late: set[str] = set()
    supervised: list[tuple[torch.Tensor, torch.Tensor]] = []
    updates, scheduled = _updates(trainer), trainer.lr_scheduler.last_epoch

    def gradient(name, grad):
        norms[name] = norms.get(name, 0) + torch.linalg.vector_norm(grad.detach(), dtype=torch.float32)
        if _updates(trainer) != updates:
            late.add(name)

    def inputs(module, args, kwargs):
        if kwargs.get("labels") is not None:
            supervised.append((kwargs["input_ids"].cpu(), kwargs["labels"].cpu()))

    hooks = [p.register_hook(partial(gradient, name)) for name, p in model.named_parameters() if p.requires_grad]
    hooks.append(model.qwen_vl_interface.register_forward_pre_hook(inputs, with_kwargs=True))
    try:
        trainer._train_step(batch)
    finally:
        for hook in hooks:
            hook.remove()
    return SimpleNamespace(
        updates=_updates(trainer) - updates,
        scheduled=trainer.lr_scheduler.last_epoch - scheduled,
        late=sorted(late),
        norms={name: float(norm) for name, norm in norms.items()},
        supervised=supervised,
    )


def _check_answers(trainer, batch, supervised, failures) -> list[dict]:
    """The supervised tokens of each row spell the answer to that row's prompt, and nothing else."""
    declared = [s for s in batch if s.get("has_vp", False)] if trainer.loss_weights["visual_prompt"] else []
    rows = [row for ids, labels in supervised for row in zip(ids, labels, strict=True)]
    expected = min(len(declared), trainer.vp_max_samples_per_batch)
    if len(rows) != expected:
        failures.append(f"{len(rows)} prompts are supervised instead of {expected}")
    tokenizer = trainer.accelerator.unwrap_model(trainer.model).qwen_vl_interface.processor.tokenizer
    decode = partial(tokenizer.decode, clean_up_tokenization_spaces=False)
    found = []
    for ids, labels in rows:
        kept = labels != IGNORE_INDEX
        prompt, text = decode(ids.tolist()), decode(labels[kept].tolist())
        # The tokenizer joins the space before an answer to its first token.
        matches = (i for i, s in enumerate(declared) if s["vp_answer"] == text.strip() and s["vp_instruction"] in prompt)
        match = next(matches, None)
        if match is None or not torch.equal(labels[kept], ids[kept]):
            failures.append(f"The supervised tokens spell {text[:200]!r}, which is not the declared answer")
            continue
        answer = declared.pop(match)["vp_answer"]
        found.append({"supervised_tokens": int(kept.sum()), "tokens": len(ids), "answer": answer})
    return found


def _check_steps(batches, trainer, failures) -> dict:
    """Each batch makes one update and one learning-rate step, supervises its answers and spares frozen parameters."""
    cfg = trainer.config.trainer
    frozen = _prefixes(cfg.get("freeze_modules"))
    names = [name for name, _ in trainer.accelerator.unwrap_model(trainer.model).named_parameters()]
    trainer.vla_train_dataloader.set_epoch(0)  # use the batches that training starts with
    trainer.vla_iter = iter(trainer.vla_train_dataloader)
    answers, reached = [], set()
    for number in range(1, STEPS + 1):
        batch = trainer._get_next_batch()
        batches.append(batch)
        step = _observe(trainer, batch)
        problems: list[str] = []
        if step.updates != 1:
            skipped = getattr(trainer.model, "skipped_steps", 0)
            problems.append(f"the optimizer made {step.updates} updates instead of 1 ({skipped} skipped so far)")
        if step.late:
            problems.append(f"gradients of {step.late[:3]} arrived after the update")
        if step.scheduled != step.updates:
            problems.append(f"{step.scheduled} learning-rate steps for {step.updates} updates")
        rates = [group["lr"] for group in trainer.optimizer.param_groups]
        if rates != trainer.lr_scheduler.get_last_lr():
            problems.append(f"the optimizer uses learning rates {rates}, not {trainer.lr_scheduler.get_last_lr()}")
        if touched := [name for name in step.norms if name.startswith(frozen)]:
            problems.append(f"frozen parameters get a gradient: {touched[:3]}")
        if broken := [name for name, norm in step.norms.items() if not math.isfinite(norm)]:
            problems.append(f"gradients are not finite: {broken[:3]}")
        answers += _check_answers(trainer, batch, step.supervised, problems)
        reached |= {name for name, norm in step.norms.items() if norm}
        failures += [f"Batch {number}: {problem}" for problem in problems]
    return {
        "batches": STEPS,
        "updates": _updates(trainer),
        "learning_rate_steps": trainer.lr_scheduler.last_epoch,
        "answers": answers,
        "parameters": {
            "frozen": sum(name.startswith(frozen) for name in names),
            "with_gradient": len(reached),
            "trainable_without_gradient": [n for n in names if n not in reached and not n.startswith(frozen)],
        },
    }


def _check_losses(batches, trainer, failures) -> dict:
    """Each weighted loss alone reaches a trainable parameter, and twice its weight gives twice its gradient."""
    weights = dict(trainer.loss_weights)
    prompted = [s for batch in batches for s in batch if s.get("has_vp", False)][: trainer.vp_max_samples_per_batch]
    if weights["visual_prompt"] and not prompted:
        failures.append(f"The visual_prompt loss has a weight, but the first {STEPS} batches have no visual prompt")
        return {}
    batch = prompted or batches[0]
    norms = {}
    for name in filter(weights.get, weights):
        norms[name] = []
        for factor in (1, 2):
            trainer.loss_weights = {other: factor * w if other == name else 0.0 for other, w in weights.items()}
            for group in trainer.optimizer.param_groups:
                group["lr"] = 0.0  # both runs must see the same weights
            norms[name].append(math.hypot(*_observe(trainer, batch).norms.values()))
        once, twice = norms[name]
        if not once:
            failures.append(f"The {name} loss has weight {weights[name]} but changes no gradient")
        elif not 1.8 < twice / once < 2.2:
            failures.append(f"Twice the weight of the {name} loss gives {twice / once:.3g} times its gradient")
    trainer.loss_weights = weights
    declared = trainer.config.trainer.loss_scale
    if unused := [name for name in declared if declared[name] and name not in weights]:
        logger.warning(f"trainer.loss_scale has weights for losses that this trainer does not have: {unused}")
    return {"weights": weights, "gradient_norms": norms, "weights_without_a_loss": unused}


def _check_served_actions(batches, trainer, failures) -> dict:
    """The policy serves the actions that the loss compares, as many as it was trained on and from the current step."""
    trained = {len(s["action"]) for s in batches[0]}
    trainer.model.eval()
    model = trainer.accelerator.unwrap_model(trainer.model)
    actions = model.predict_action(examples=batches[0])["normalized_actions"]
    served = actions.shape[1]
    first = action_indices(trainer.config)[0]
    if trained != {served}:
        failures.append(f"Training uses chunks of {sorted(trained)} actions, but the policy serves {served}")
    if first != 0:
        failures.append(f"Training chunks start at step {first}, but a served chunk starts at the current step")
    if failures:
        return {}
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        loss = float(model(batches[0])["action_loss"])
    distance = float(np.abs(actions - np.array([s["action"] for s in batches[0]])).mean())
    if not math.isclose(loss, distance, rel_tol=0.01):
        failures.append(f"The action loss is {loss:.4g}, but the served actions are {distance:.4g} from the targets")
    return {"trained": sorted(trained), "served": served, "loss": loss, "distance_to_targets": distance}


def _check_padding(trainer, failures) -> dict:
    """Rows outside an episode hold no motion for a declared delta and the nearest real value for an absolute one."""
    dataset = trainer.vla_train_dataloader.dataset
    offsets = np.array(action_indices(trainer.config))
    for ds in dataset.datasets:
        fields = {key: ds.lerobot_modality_meta.action[key.split(".", 1)[1]] for key in ds.modality_keys["action"]}
        if missing := [key for key, field in fields.items() if "absolute" not in field.model_fields_set]:
            failures.append(
                f"{ds.dataset_path / 'meta/modality.json'} does not say whether {', '.join(missing)} is absolute, "
                "so its padding is undefined. Export the dataset again, or add the 'absolute' flags"
            )
    checked: Counter = Counter()
    distinguishable = 0
    for index in range(len(dataset)):
        if failures or min(checked[ds.dataset_name] for ds in dataset.datasets) == PADDED_EXAMPLES:
            break
        ds, episode, step = dataset.sample_step(index)
        last = int(ds.trajectory_lengths[ds.get_trajectory_index(episode)]) - 1
        rows = offsets + int(step)
        outside = (rows < 0) | (rows > last)
        if not outside.any() or checked[ds.dataset_name] == PADDED_EXAMPLES:
            continue
        checked[ds.dataset_name] += 1
        chunk = np.asarray(dataset[index]["action"])
        repeated = chunk[np.clip(rows, 0, last) - rows[0]]
        raw = ds.get_step_data(episode, step)
        still = ds.transforms({key: np.zeros_like(raw[key][:1]) for key in ds.modality_keys["action"]})
        column = 0
        for key in ds.modality_keys["action"]:
            columns = slice(column, column + raw[key].shape[1])
            column = columns.stop
            delta = not ds.lerobot_modality_meta.action[key.split(".", 1)[1]].absolute
            motionless = np.broadcast_to(np.asarray(still[key], dtype=chunk.dtype), chunk[:, columns].shape)
            expected = motionless if delta else repeated[:, columns]
            distinguishable += delta and not np.allclose(motionless[outside], repeated[outside, columns], atol=1e-3)
            if not np.allclose(chunk[outside, columns], expected[outside], atol=1e-3):
                failures.append(
                    f"{ds.dataset_name} episode {episode} step {step}: {key} is {'relative' if delta else 'absolute'}, "
                    f"so rows outside the episode need {expected[outside][0].tolist()}, "
                    f"but they hold {chunk[outside, columns][0].tolist()}"
                )
    return {"examples": dict(checked), "deltas_where_the_last_motion_is_not_zero": distinguishable}
