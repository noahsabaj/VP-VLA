"""Idempotent, reversible performance patcher for the external `mimic-video` checkout on yilab.

Applies three changes to `/data2/noah/mimic-video`. The second and third make each action chunk faster:
1. `video2world.py:_get_data_batch_input`: fix hardcoded `self.batch_size = 1` -> `self.batch_size = _B`
   and per-batch `num_conditional_frames` so `Video2World2ActionPipeline` natively supports B > 1.
   Our server asks for one chunk at a time, so it does not use this.
2. `video2world.py:get_x0_fn_from_batch`: when `guidance == 0.0`, skip constructing the unused
   `uncondition` branch (saves conditioner work and GPU allocations on every chunk).
3. `video_action_model.py:_process_image`: skip PIL `Image.fromarray` + `Resize((480, 640))` when
   the frame is already `(480, 640, 3)` uint8 (~10x faster CPU prep). The scaled float32 values
   agree with the original within 1.2e-7 (one rounding step).

Both files are checked before either is written, so a changed upstream file stops the command with the
checkout untouched. `--revert` puts the original snippets back in place and keeps any other edits.
"""

from __future__ import annotations

import argparse
from pathlib import Path

VIDEO2WORLD_REL = Path("model/cosmos_predict2/pipelines/video2world.py")
VAM_REL = Path("eval/bridge/SimplerEnv/simpler_env/policies/vam/video_action_model.py")

V2W_BATCH_OLD = """        self.batch_size = 1
        data_batch = {
            "dataset_name": "video_data",
            "video_embedding" if is_video_embedding else "video": video,
            "obs/language_embedding": prompt_embedding
            if prompt_embedding is not None
            else self.encode_prompt(prompt).to(dtype=self.torch_dtype),
            "fps": torch.randint(16, 32, (self.batch_size,)),  # (might be used by model) (isnt)
            "padding_mask": torch.zeros(self.batch_size, 1, H, W),  # Padding mask (assumed no padding here)
            "num_conditional_frames": torch.tensor([num_latent_conditional_frames]),
            "is_preprocessed": video.dtype != torch.uint8 or is_video_embedding,
        }"""

V2W_BATCH_NEW = """        self.batch_size = _B  # [vpvla-fast] support dynamic B > 1 micro-batching
        data_batch = {
            "dataset_name": "video_data",
            "video_embedding" if is_video_embedding else "video": video,
            "obs/language_embedding": prompt_embedding
            if prompt_embedding is not None
            else self.encode_prompt(prompt).to(dtype=self.torch_dtype),
            "fps": torch.randint(16, 32, (self.batch_size,)),  # (might be used by model) (isnt)
            "padding_mask": torch.zeros(self.batch_size, 1, H, W),  # Padding mask (assumed no padding here)
            "num_conditional_frames": torch.full((self.batch_size,), num_latent_conditional_frames),
            "is_preprocessed": video.dtype != torch.uint8 or is_video_embedding,
        }"""

V2W_GUIDANCE_OLD = """        if is_negative_prompt:
            condition, uncondition = self.conditioner.get_condition_with_negative_prompt(data_batch)
        else:
            condition, uncondition = self.conditioner.get_condition_uncondition(data_batch)

        is_image_batch = self.is_image_batch(data_batch)
        condition = condition.edit_data_type(DataType.IMAGE if is_image_batch else DataType.VIDEO)
        uncondition = uncondition.edit_data_type(DataType.IMAGE if is_image_batch else DataType.VIDEO)
        x0, _ = self.get_data_and_condition(data_batch)
        # override condition with inference mode; num_conditional_frames used Here!
        condition = condition.set_video_condition(
            gt_frames=x0,
            random_min_num_conditional_frames=self.config.min_num_conditional_frames,
            random_max_num_conditional_frames=self.config.max_num_conditional_frames,
            num_conditional_frames=num_conditional_frames,
        )
        uncondition = uncondition.set_video_condition(
            gt_frames=x0,
            random_min_num_conditional_frames=self.config.min_num_conditional_frames,
            random_max_num_conditional_frames=self.config.max_num_conditional_frames,
            num_conditional_frames=num_conditional_frames,
        )
        condition = condition.edit_for_inference(is_cfg_conditional=True, num_conditional_frames=num_conditional_frames)
        uncondition = uncondition.edit_for_inference(
            is_cfg_conditional=False, num_conditional_frames=num_conditional_frames
        )
        _, condition, _, _ = self.broadcast_split_for_model_parallelsim(x0, condition, None, None)
        _, uncondition, _, _ = self.broadcast_split_for_model_parallelsim(x0, uncondition, None, None)"""

V2W_GUIDANCE_NEW = """        if is_negative_prompt:
            condition, uncondition = self.conditioner.get_condition_with_negative_prompt(data_batch)
        else:
            condition, uncondition = self.conditioner.get_condition_uncondition(data_batch)

        is_image_batch = self.is_image_batch(data_batch)
        condition = condition.edit_data_type(DataType.IMAGE if is_image_batch else DataType.VIDEO)
        x0, _ = self.get_data_and_condition(data_batch)
        # override condition with inference mode; num_conditional_frames used Here!
        condition = condition.set_video_condition(
            gt_frames=x0,
            random_min_num_conditional_frames=self.config.min_num_conditional_frames,
            random_max_num_conditional_frames=self.config.max_num_conditional_frames,
            num_conditional_frames=num_conditional_frames,
        )
        condition = condition.edit_for_inference(is_cfg_conditional=True, num_conditional_frames=num_conditional_frames)
        _, condition, _, _ = self.broadcast_split_for_model_parallelsim(x0, condition, None, None)
        if guidance != 0.0:  # [vpvla-fast] skip unused uncondition branch when guidance == 0
            uncondition = uncondition.edit_data_type(DataType.IMAGE if is_image_batch else DataType.VIDEO)
            uncondition = uncondition.set_video_condition(
                gt_frames=x0,
                random_min_num_conditional_frames=self.config.min_num_conditional_frames,
                random_max_num_conditional_frames=self.config.max_num_conditional_frames,
                num_conditional_frames=num_conditional_frames,
            )
            uncondition = uncondition.edit_for_inference(
                is_cfg_conditional=False, num_conditional_frames=num_conditional_frames
            )
            _, uncondition, _, _ = self.broadcast_split_for_model_parallelsim(x0, uncondition, None, None)"""

VAM_PROC_OLD = """    def _process_image(self, image: np.ndarray) -> np.ndarray:
        image = np.array(
            transforms.Resize((480, 640))(
                Image.fromarray(image, "RGB"),
            )
        )
        image = einops.rearrange(image, "h w c -> c h w")[:, None, :, :]
        return 2.0 * (image.astype(np.float32) / 255.0 - 0.5)"""

VAM_PROC_NEW = """    def _process_image(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3 and image.shape == (480, 640, 3) and image.dtype == np.uint8:  # [vpvla-fast]
            arr = np.transpose(image, (2, 0, 1))[:, None, :, :].astype(np.float32)
            return arr * (2.0 / 255.0) - 1.0
        image = np.array(
            transforms.Resize((480, 640))(
                Image.fromarray(image, "RGB"),
            )
        )
        image = einops.rearrange(image, "h w c -> c h w")[:, None, :, :]
        return 2.0 * (image.astype(np.float32) / 255.0 - 0.5)"""


PATCHES: list[tuple[Path, list[tuple[str, str]]]] = [
    (VIDEO2WORLD_REL, [(V2W_BATCH_OLD, V2W_BATCH_NEW), (V2W_GUIDANCE_OLD, V2W_GUIDANCE_NEW)]),
    (VAM_REL, [(VAM_PROC_OLD, VAM_PROC_NEW)]),
]


def apply_patches(mimic_root: Path) -> list[str]:
    messages: list[str] = []
    updates: dict[Path, str] = {}
    for rel, replacements in PATCHES:
        target = mimic_root / rel
        text = updated = target.read_text(encoding="utf-8")
        for old, new in replacements:
            if new in updated:
                continue
            if updated.count(old) != 1:
                raise RuntimeError(f"Target snippet not found once in {target}; upstream code may have changed")
            updated = updated.replace(old, new)
        if updated == text:
            messages.append(f"ALREADY PATCHED: {rel}")
        else:
            updates[target] = updated
            messages.append(f"PATCHED: {rel}")
    for target, updated in updates.items():
        target.write_text(updated, encoding="utf-8")
    return messages


def check_patches(mimic_root: Path) -> bool:
    all_patched = True
    for rel, replacements in PATCHES:
        target = mimic_root / rel
        text = target.read_text(encoding="utf-8")
        patched = all(new in text for _, new in replacements)
        print(f"{'PATCHED' if patched else 'UNPATCHED'}: {target}")
        all_patched = all_patched and patched
    return all_patched


def revert_patches(mimic_root: Path) -> list[str]:
    messages: list[str] = []
    originals: dict[Path, str] = {}
    for rel, replacements in PATCHES:
        target = mimic_root / rel
        text = original = target.read_text(encoding="utf-8")
        for old, new in replacements:
            if new not in original:
                continue
            if original.count(new) != 1:
                raise RuntimeError(f"Patched snippet repeated in {target}")
            original = original.replace(new, old)
        if "[vpvla-fast]" in original:
            raise RuntimeError(f"A patched snippet was edited in {target}; restore it by hand")
        originals[target] = original
        messages.append(f"{'NOT PATCHED' if original == text else 'REVERTED'}: {rel}")
    for target, original in originals.items():
        target.write_text(original, encoding="utf-8")
        # Earlier versions of this script kept a copy of the original file.
        backup = target.with_name(target.name + ".vpvla_orig")
        if backup.is_file():
            if backup.read_text(encoding="utf-8") == original:
                backup.unlink()
            else:
                messages.append(f"KEPT {backup}: it differs from the reverted file")
    return messages


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Apply/check/revert vpvla-fast patches on mimic-video")
    parser.add_argument("--mimic-root", type=Path, default=Path("/data2/noah/mimic-video"))
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--apply", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--revert", action="store_true")
    args = parser.parse_args(argv)

    if args.apply:
        for msg in apply_patches(args.mimic_root):
            print(msg)
    elif args.check:
        raise SystemExit(0 if check_patches(args.mimic_root) else 1)
    else:
        for msg in revert_patches(args.mimic_root):
            print(msg)


if __name__ == "__main__":
    main()
