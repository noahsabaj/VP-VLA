"""Visual Prompt LeRobot mixture dataset (with optional inline VP prediction targets)."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

from starVLA.dataloader.gr00t_lerobot.data_config import ROBOT_TYPE_CONFIG_MAP
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotMixtureDataset, LeRobotSingleDataset
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import ROBOT_TYPE_TO_EMBODIMENT_TAG, EmbodimentTag
from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES
from starVLA.dataloader.visual_prompt_utils import (
    apply_visual_prompts,
    extract_visual_prompt_targets,
    is_valid_mask,
    validate_prompt_types,
)

_DUAL_IMAGE_PREFIX = (
    "You are given two images: the first is the original robot observation, "
    "and the second has visual prompts overlaid highlighting the target object "
    "and target location. "
)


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
    if visual_prompt_dir is None:
        return None
    npz_path = _resolve_npz_path(Path(visual_prompt_dir), task_name, episode_index)
    if npz_path is None:
        return None
    try:
        npz_data = np.load(npz_path, allow_pickle=True)
        vlm_results = json.loads(str(npz_data["vlm_results"]))
        return {
            "episode_index": int(npz_data["episode_index"]),
            "task_description": str(npz_data["task_description"]),
            "num_frames": int(npz_data["num_frames"]),
            "fps": float(npz_data["fps"]),
            "target_masks": npz_data["target_masks"],
            "target_boxes": npz_data["target_boxes"],
            "target_scores": npz_data["target_scores"],
            "location_masks": npz_data["location_masks"],
            "location_boxes": npz_data["location_boxes"],
            "location_scores": npz_data["location_scores"],
            "vlm_results": vlm_results,
            "subtask_frames": {r["frame"]: r for r in vlm_results},
        }
    except Exception as exc:
        print(f"Error loading visual prompt data from {npz_path}: {exc}")
        return None


def has_visual_prompts(visual_prompt_dir: Path | None, task_name: str, episode_index: int) -> bool:
    return visual_prompt_dir is not None and _resolve_npz_path(Path(visual_prompt_dir), task_name, episode_index) is not None


def format_visual_prompt_instruction(subtask: str, has_target_object: bool, has_target_location: bool) -> str:
    inst = f"Your task is: {subtask}. "
    if has_target_object and has_target_location:
        return (
            inst
            + "Locate the target object (marked with crosshair) and target location (marked with bounding box). "
            + "Report the crosshair center point and bounding box coordinates in JSON format like: "
            + '[{"point_2d": [x, y], "label": "target_object"}, {"bbox_2d": [x1, y1, x2, y2], "label": "target_location"}]'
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
            + 'Report the bbox coordinates in JSON format like: [{"bbox_2d": [x1, y1, x2, y2], "label": "target_location"}]'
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


class VisualPromptMixtureDataset(LeRobotMixtureDataset):
    """LeRobotMixtureDataset with visual prompt overlays and optional inline VP prediction targets."""

    def __init__(
        self,
        *args,
        visual_prompt_dir: str | None = None,
        target_object_prompt_type: str = "crosshair",
        target_location_prompt_type: str = "box",
        feed_both_images: bool = False,
        inline_vp: bool = False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        validate_prompt_types(target_object_prompt_type, target_location_prompt_type)
        self.visual_prompt_dir = Path(visual_prompt_dir) if visual_prompt_dir else None
        self.target_object_prompt_type = target_object_prompt_type
        self.target_location_prompt_type = target_location_prompt_type
        self.feed_both_images = feed_both_images
        self.inline_vp = inline_vp
        print(
            f"Initialized VisualPromptMixtureDataset(vp_dir={visual_prompt_dir}, "
            f"obj={target_object_prompt_type}, loc={target_location_prompt_type}, "
            f"both={feed_both_images}, inline_vp={inline_vp})"
        )

    @staticmethod
    def _find_closest_subtask_frame(subtask_frames: dict[int, dict], current_frame: int) -> dict | None:
        valid = [f for f in subtask_frames if f <= current_frame]
        return subtask_frames[max(valid)] if valid else None

    def __getitem__(self, index: int) -> dict:
        for attempt in range(10):
            try:
                for _ in range(100):
                    ds, tid, step = self.sample_step(index)
                    vkey = ds.modality_keys["video"][0].replace("video.", "")
                    if os.path.exists(ds.get_video_path(tid, vkey)):
                        break
                    if self.mode == "validation":
                        raise FileNotFoundError(ds.get_video_path(tid, vkey))
                    index = random.randint(0, len(self) - 1)
                else:
                    raise RuntimeError("Could not find valid video file after 100 attempts")

                data = ds.transforms(ds.get_step_data(tid, step))
                vp_data = load_visual_prompt_data(self.visual_prompt_dir, ds.dataset_name, tid)
                if self.mode == "validation" and (vp_data is None or vp_data["episode_index"] != tid):
                    raise ValueError(f"Missing or mismatched validation prompts for {ds.dataset_name}, episode {tid}")
                vlm_entry = self._find_closest_subtask_frame(vp_data.get("subtask_frames", {}), step) if vp_data else None

                orig_lang = data[ds.modality_keys["language"][0]][0]
                language = (_DUAL_IMAGE_PREFIX + orig_lang) if self.feed_both_images else orig_lang

                prim_images, wrist_views = [], []
                vp_mask = vp_box = vp_orig_np = vp_overlay_pil = vp_orig_pil = None

                for video_key in ds.modality_keys["video"]:
                    image = data[video_key][0]
                    image_orig = image.copy()
                    is_primary = "wrist" not in video_key

                    if is_primary and vp_data is not None and vlm_entry is not None:
                        t_mask = (
                            vp_data["target_masks"][step]
                            if vlm_entry.get("target_object") is not None and step < len(vp_data["target_masks"])
                            else None
                        )
                        valid_mask = t_mask if is_valid_mask(t_mask) else None
                        t_box = (
                            vp_data["location_boxes"][step]
                            if (
                                vlm_entry.get("target_location") is not None
                                and step < len(vp_data["location_boxes"])
                                and step < len(vp_data["location_masks"])
                                and is_valid_mask(vp_data["location_masks"][step])
                            )
                            else None
                        )
                        image = apply_visual_prompts(
                            image,
                            target_object_mask=valid_mask,
                            target_location_box=t_box,
                            target_object_type=self.target_object_prompt_type,
                            target_location_type=self.target_location_prompt_type,
                        )
                        if vp_orig_np is None:
                            vp_mask, vp_box, vp_orig_np = valid_mask, t_box, image_orig

                    pil_img = Image.fromarray(image).resize((224, 224))
                    if is_primary:
                        orig_pil = Image.fromarray(image_orig).resize((224, 224))
                        if self.feed_both_images:
                            prim_images.append(orig_pil)
                        prim_images.append(pil_img)
                        if vp_overlay_pil is None:
                            vp_overlay_pil, vp_orig_pil = pil_img, orig_pil
                    else:
                        wrist_views.append(pil_img)

                result: dict = {
                    "action": np.concatenate([data[k] for k in ds.modality_keys["action"]], axis=1).astype(np.float16),
                    "image": prim_images + wrist_views,
                    "lang": language,
                }
                if self.data_cfg is not None and self.data_cfg.get("include_state", False) not in ("False", False):
                    result["state"] = np.concatenate([data[k] for k in ds.modality_keys["state"]], axis=1).astype(
                        np.float16
                    )

                if self.inline_vp:
                    has_vp = False
                    if vp_orig_np is not None and (vp_mask is not None or vp_box is not None):
                        orig_h, orig_w = vp_orig_np.shape[:2]
                        t_loc, t_bbox = extract_visual_prompt_targets(vp_mask, vp_box, (orig_w, orig_h))
                        if t_loc is not None or t_bbox is not None:
                            has_vp = True
                            subtask = (vlm_entry.get("subtask") if vlm_entry else None) or orig_lang
                            result["vp_instruction"] = format_visual_prompt_instruction(
                                subtask, t_loc is not None, t_bbox is not None
                            )
                            result["vp_answer"] = format_visual_prompt_answer(t_loc, t_bbox)
                            result["vp_image_overlayed"] = vp_overlay_pil
                            result["vp_image_original"] = vp_orig_pil
                    result["has_vp"] = has_vp
                return result
            except Exception as exc:
                if attempt == 9 or self.mode == "validation":
                    raise
                print(f"Attempt {attempt + 1}/10 failed for index {index}: {exc}; retrying...")
                index = random.randint(0, len(self) - 1)
        raise RuntimeError("Unreachable")


class VisualPromptMixtureDatasetWithInlineVP(VisualPromptMixtureDataset):
    """Compatibility alias for `VisualPromptMixtureDataset(..., inline_vp=True)`."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("inline_vp", True)
        super().__init__(*args, **kwargs)


def make_VisualPromptSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    delete_pause_frame: bool = False,
    data_cfg: dict | None = None,
) -> LeRobotSingleDataset:
    cfg = ROBOT_TYPE_CONFIG_MAP[robot_type]
    tag = ROBOT_TYPE_TO_EMBODIMENT_TAG.get(robot_type, EmbodimentTag.NEW_EMBODIMENT)
    return LeRobotSingleDataset(
        dataset_path=Path(data_root_dir) / data_name,
        modality_configs=cfg.modality_config(),
        transforms=cfg.transform(),
        embodiment_tag=tag,
        video_backend=data_cfg.get("video_backend", "decord") if data_cfg else "decord",
        delete_pause_frame=delete_pause_frame,
        data_cfg=data_cfg,
    )


def get_vla_dataset(
    data_cfg: dict,
    mode: str = "train",
    balance_dataset_weights: bool = False,
    balance_trajectory_weights: bool = False,
    seed: int = 42,
    inline_vp: bool = False,
    **kwargs,
) -> VisualPromptMixtureDataset:
    seen: set[tuple[str, str]] = set()
    mixture = []
    for d_name, d_weight, robot_type in DATASET_NAMED_MIXTURES[data_cfg.data_mix]:
        if (d_name, robot_type) in seen:
            continue
        seen.add((d_name, robot_type))
        mixture.append(
            (
                make_VisualPromptSingleDataset(
                    Path(data_cfg.data_root_dir),
                    d_name,
                    robot_type,
                    delete_pause_frame=data_cfg.get("delete_pause_frame", False),
                    data_cfg=data_cfg,
                ),
                d_weight,
            )
        )
    cls = VisualPromptMixtureDatasetWithInlineVP if inline_vp else VisualPromptMixtureDataset
    return cls(
        mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        balance_trajectory_weights=balance_trajectory_weights,
        seed=seed,
        data_cfg=data_cfg,
        visual_prompt_dir=data_cfg.get("visual_prompt_dir", None),
        target_object_prompt_type=data_cfg.get("target_object_prompt_type", "crosshair"),
        target_location_prompt_type=data_cfg.get("target_location_prompt_type", "box"),
        feed_both_images=data_cfg.get("feed_both_images", False),
        **kwargs,
    )


def get_vla_dataset_with_inline_vp(data_cfg: dict, **kwargs) -> VisualPromptMixtureDatasetWithInlineVP:
    return get_vla_dataset(data_cfg=data_cfg, inline_vp=True, **kwargs)  # type: ignore[return-value]
