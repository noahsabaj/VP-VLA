"""Visual Prompt LeRobot mixture dataset with visual-prompt prediction targets."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset, LeRobotSingleDataset
from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from vpvla.policy_io import action_chunk, draw_marks, mask_center, policy_input, resize_for_training


def collate_fn(batch):
    return batch


def _resolve_npz_path(visual_prompt_dir: Path, task_name: str, episode_index: int) -> Path | None:
    fname = f"episode_{episode_index:06d}.npz"
    for p in (
        visual_prompt_dir / task_name / f"chunk-{episode_index // 1000:03d}" / fname,
        visual_prompt_dir / task_name / fname,
    ):
        if p.exists():
            return p
    return None


def load_visual_prompt_data(visual_prompt_dir: Path | None, task_name: str, episode_index: int) -> dict | None:
    """Read one episode's prompts, or None if it has no file. A file that cannot be used raises."""
    if visual_prompt_dir is None:
        return None
    npz_path = _resolve_npz_path(visual_prompt_dir, task_name, episode_index)
    if npz_path is None:
        return None
    try:
        with np.load(npz_path, allow_pickle=True) as npz:
            data = {key: npz[key] for key in ("target_masks", "location_masks", "location_boxes")}
            data["subtask_frames"] = {r["frame"]: r for r in json.loads(str(npz["vlm_results"]))}
            recorded = int(npz["episode_index"])
    except Exception as exc:
        raise ValueError(f"Cannot read visual prompts {npz_path}: {exc!r}") from exc
    if recorded != episode_index:
        raise ValueError(f"Visual prompts {npz_path} belong to episode {recorded}, not {episode_index}")
    return data


def format_visual_prompt_instruction(subtask: str, has_target_object: bool, has_target_location: bool) -> str:
    inst = f"Your task is: {subtask}. "
    if has_target_object and has_target_location:
        return (
            inst
            + "Locate the target object (marked with crosshair) and target location (marked with bounding box). "
            + "Report the crosshair center point and bounding box coordinates in JSON format like: "
            + '[{"point_2d": [x, y], "label": "target_object"}, '
            + '{"bbox_2d": [x1, y1, x2, y2], "label": "target_location"}]'
        )
    if has_target_object:
        return (
            inst
            + "Locate the target object (marked with crosshair). "
            + 'Report the point coordinates in JSON format like: [{"point_2d": [x, y], "label": "target_object"}]'
        )
    if has_target_location:
        return (
            inst
            + "Locate the target location (marked with bounding box). "
            + "Report the bbox coordinates in JSON format like: "
            + '[{"bbox_2d": [x1, y1, x2, y2], "label": "target_location"}]'
        )
    return inst


def format_visual_prompt_answer(
    target_object_loc: tuple[int, int] | None, target_location_bbox: tuple[int, int, int, int] | None
) -> str:
    result = []
    if target_object_loc is not None:
        result.append({"point_2d": list(target_object_loc), "label": "target_object"})
    if target_location_bbox is not None:
        result.append({"bbox_2d": list(target_location_bbox), "label": "target_location"})
    return json.dumps(result)


def scale_to_1000(coordinates: Sequence[float], frame: np.ndarray) -> tuple[int, ...]:
    """Pixels as x, y pairs in thousandths of the frame, which is how Qwen3-VL writes a position."""
    height, width = frame.shape[:2]
    return tuple(int(value / size * 1000) for value, size in zip(coordinates, (width, height) * 2, strict=False))


class VisualPromptMixtureDataset(LeRobotMixtureDataset):
    """LeRobotMixtureDataset with visual prompt overlays and visual-prompt prediction targets."""

    def __init__(
        self,
        data_mixture: Sequence[tuple[LeRobotSingleDataset, float]],
        mode: str,
        chunk_len: int,
        *,
        balance_dataset_weights: bool = True,
        seed: int = 42,
        visual_prompt_dir: str | None = None,
        allow_missing_visual_prompts: bool = False,
    ):
        super().__init__(data_mixture, mode, balance_dataset_weights=balance_dataset_weights, seed=seed)
        self.chunk_len = chunk_len
        self.visual_prompt_dir = Path(visual_prompt_dir) if visual_prompt_dir else None
        self._check_episode_files(allow_missing_visual_prompts and mode == "train")
        print(f"Initialized VisualPromptMixtureDataset(vp_dir={visual_prompt_dir})")

    def _check_episode_files(self, allow_missing_visual_prompts: bool) -> None:
        episodes = [(ds, tid) for ds in self.datasets for tid in dict.fromkeys(int(t) for t, _ in ds.all_steps)]
        videos = [ds.get_video_path(tid) for ds, tid in episodes]
        missing = {"videos": [str(path) for path in videos if not path.exists()]}
        if self.visual_prompt_dir is not None:
            absent = [
                f"{self.visual_prompt_dir / ds.dataset_name}: episode {tid}"
                for ds, tid in episodes
                if _resolve_npz_path(self.visual_prompt_dir, ds.dataset_name, tid) is None
            ]
            if allow_missing_visual_prompts:
                print(f"{len(absent)} of {len(episodes)} episodes have no visual prompts")
            else:
                missing["visual prompts"] = absent
        if any(missing.values()):
            found = "; ".join(
                f"{len(names)} of {len(episodes)} {kind} missing, first {names[:3]}"
                for kind, names in missing.items()
                if names
            )
            raise FileNotFoundError(
                f"Incomplete dataset: {found}. If only visual prompts are missing on purpose, "
                "set datasets.vla_data.allow_missing_visual_prompts=true"
            )

    @staticmethod
    def _find_closest_subtask_frame(subtask_frames: dict[int, dict], current_frame: int) -> dict | None:
        valid = [f for f in subtask_frames if f <= current_frame]
        return subtask_frames[max(valid)] if valid else None

    def _marks(self, ds: LeRobotSingleDataset, episode: int, step: int):
        """The mask, box and subtask that are shown at a step. A box without area could not be an answer."""
        data = load_visual_prompt_data(self.visual_prompt_dir, ds.dataset_name, episode)
        entry = self._find_closest_subtask_frame(data["subtask_frames"], step) if data else None
        if entry is None:
            return None, None, None
        masks, boxes, places = data["target_masks"], data["location_boxes"], data["location_masks"]
        mask = box = None
        if entry.get("target_object") is not None and step < len(masks) and masks[step].any():
            mask = masks[step]
        if entry.get("target_location") is not None and step < min(len(boxes), len(places)) and places[step].any():
            x1, y1, x2, y2 = boxes[step]
            box = boxes[step] if x2 > x1 and y2 > y1 else None
        return mask, box, entry.get("subtask")

    def __getitem__(self, index: int) -> dict:
        ds, episode, step = self.sample_step(index)
        frame, text = ds.frame(episode, step), ds.instruction(episode, step)
        mask, box, subtask = self._marks(ds, int(episode), step)
        example = policy_input(frame, draw_marks(frame, mask, box), text, resize_for_training)
        chunk = action_chunk(ds.actions(episode), step, self.chunk_len)
        example["action"] = self.action_range.normalize(chunk).astype(np.float16)
        example["has_vp"] = mask is not None or box is not None
        if example["has_vp"]:
            example["vp_instruction"] = format_visual_prompt_instruction(
                subtask or text, mask is not None, box is not None
            )
            example["vp_answer"] = format_visual_prompt_answer(
                None if mask is None else scale_to_1000(mask_center(mask), frame),
                None if box is None else scale_to_1000(box.tolist(), frame),
            )
            example["vp_image_overlayed"] = example["image"][1]
        return example


def get_vla_dataset(
    data_cfg: dict,
    chunk_len: int,
    mode: str = "train",
    seed: int = 42,
) -> VisualPromptMixtureDataset:
    if data_cfg.get("delete_pause_frame", False):
        warnings.warn("datasets.vla_data.delete_pause_frame has no effect: pauses are kept", stacklevel=2)
    # A mixture that lists a dataset twice uses its first weight.
    weights: dict[str, float] = {}
    for name, weight in DATASET_NAMED_MIXTURES[data_cfg.data_mix]:
        weights.setdefault(name, weight)
    root, backend, store = Path(data_cfg.data_root_dir), data_cfg.get("video_backend", "decord"), Path(data_cfg.store)
    return VisualPromptMixtureDataset(
        [(LeRobotSingleDataset(root / name, backend, store), weight) for name, weight in weights.items()],
        mode,
        chunk_len,
        balance_dataset_weights=False,
        seed=seed,
        visual_prompt_dir=data_cfg.get("visual_prompt_dir", None),
        allow_missing_visual_prompts=data_cfg.get("allow_missing_visual_prompts", False),
    )
