"""Visual Prompt LeRobot mixture dataset with visual-prompt prediction targets."""

from __future__ import annotations

import json
import warnings
from collections.abc import Sequence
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
from vpvla.services.visual_prompts import VP_INSTRUCTION_PREFIX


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


class VisualPromptMixtureDataset(LeRobotMixtureDataset):
    """LeRobotMixtureDataset with visual prompt overlays and visual-prompt prediction targets."""

    def __init__(
        self,
        data_mixture: Sequence[tuple[LeRobotSingleDataset, float]],
        mode: str,
        *,
        balance_dataset_weights: bool = True,
        seed: int = 42,
        data_cfg: dict | None = None,
        visual_prompt_dir: str | None = None,
        allow_missing_visual_prompts: bool = False,
        target_object_prompt_type: str = "crosshair",
        target_location_prompt_type: str = "box",
        feed_both_images: bool = False,
    ):
        super().__init__(
            data_mixture, mode, balance_dataset_weights=balance_dataset_weights, seed=seed, data_cfg=data_cfg
        )
        validate_prompt_types(target_object_prompt_type, target_location_prompt_type)
        self.visual_prompt_dir = Path(visual_prompt_dir) if visual_prompt_dir else None
        self.target_object_prompt_type = target_object_prompt_type
        self.target_location_prompt_type = target_location_prompt_type
        self.feed_both_images = feed_both_images
        self._check_episode_files(allow_missing_visual_prompts and mode == "train")
        print(
            f"Initialized VisualPromptMixtureDataset(vp_dir={visual_prompt_dir}, "
            f"obj={target_object_prompt_type}, loc={target_location_prompt_type}, "
            f"both={feed_both_images})"
        )

    def _check_episode_files(self, allow_missing_visual_prompts: bool) -> None:
        episodes = [(ds, tid) for ds in self.datasets for tid in dict.fromkeys(int(t) for t, _ in ds.all_steps)]
        videos = [ds.get_video_path(tid, ds.modality_keys["video"][0].replace("video.", "")) for ds, tid in episodes]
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

    def __getitem__(self, index: int) -> dict:
        ds, tid, step = self.sample_step(index)
        data = ds.transforms(ds.get_step_data(tid, step))
        vp_data = load_visual_prompt_data(self.visual_prompt_dir, ds.dataset_name, int(tid))
        vlm_entry = self._find_closest_subtask_frame(vp_data["subtask_frames"], step) if vp_data else None

        orig_lang = data[ds.modality_keys["language"][0]][0]
        language = (VP_INSTRUCTION_PREFIX + orig_lang) if self.feed_both_images else orig_lang

        prim_images, wrist_views = [], []
        vp_mask = vp_box = vp_size = vp_overlay_pil = None

        for video_key in ds.modality_keys["video"]:
            image_orig = image = data[video_key][0]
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
                    image_orig,
                    target_object_mask=valid_mask,
                    target_location_box=t_box,
                    target_object_type=self.target_object_prompt_type,
                    target_location_type=self.target_location_prompt_type,
                )
                if vp_size is None:
                    vp_mask, vp_box, vp_size = valid_mask, t_box, (image.shape[1], image.shape[0])

            # PIL resizes with a bicubic filter. Inference uses cv2.INTER_AREA (VpvlaPolicyController._resize).
            # Published checkpoints were trained and evaluated with this difference, so keep both filters.
            pil_img = Image.fromarray(image).resize((224, 224))
            if is_primary:
                if self.feed_both_images:
                    prim_images.append(Image.fromarray(image_orig).resize((224, 224)))
                prim_images.append(pil_img)
                if vp_overlay_pil is None:
                    vp_overlay_pil = pil_img
            else:
                wrist_views.append(pil_img)

        result: dict = {
            "action": np.concatenate([data[k] for k in ds.modality_keys["action"]], axis=1).astype(np.float16),
            "image": prim_images + wrist_views,
            "lang": language,
        }
        if self.data_cfg is not None and self.data_cfg.get("include_state", False) not in ("False", False):
            result["state"] = np.concatenate([data[k] for k in ds.modality_keys["state"]], axis=1).astype(np.float16)

        t_loc = t_bbox = None
        if vp_size is not None:
            t_loc, t_bbox = extract_visual_prompt_targets(vp_mask, vp_box, vp_size)
        result["has_vp"] = t_loc is not None or t_bbox is not None
        if result["has_vp"]:
            subtask = vlm_entry.get("subtask") or orig_lang
            result["vp_instruction"] = format_visual_prompt_instruction(subtask, t_loc is not None, t_bbox is not None)
            result["vp_answer"] = format_visual_prompt_answer(t_loc, t_bbox)
            result["vp_image_overlayed"] = vp_overlay_pil
        return result


def make_VisualPromptSingleDataset(
    data_root_dir: Path | str,
    data_name: str,
    robot_type: str,
    video_backend: str,
    action_indices: Sequence[int],
) -> LeRobotSingleDataset:
    cfg = ROBOT_TYPE_CONFIG_MAP[robot_type]
    return LeRobotSingleDataset(
        dataset_path=Path(data_root_dir) / data_name,
        modality_configs=cfg.modality_config(action_indices),
        transforms=cfg.transform(),
        embodiment_tag=ROBOT_TYPE_TO_EMBODIMENT_TAG.get(robot_type, EmbodimentTag.NEW_EMBODIMENT),
        video_backend=video_backend,
    )


def get_vla_dataset(
    data_cfg: dict,
    action_indices: Sequence[int],
    mode: str = "train",
    balance_dataset_weights: bool = False,
    seed: int = 42,
) -> VisualPromptMixtureDataset:
    if data_cfg.get("delete_pause_frame", False):
        warnings.warn("datasets.vla_data.delete_pause_frame has no effect: pauses are kept", stacklevel=2)
    # A mixture that lists a dataset twice uses its first weight.
    weights: dict[tuple[str, str], float] = {}
    for name, weight, robot_type in DATASET_NAMED_MIXTURES[data_cfg.data_mix]:
        weights.setdefault((name, robot_type), weight)
    root, backend = Path(data_cfg.data_root_dir), data_cfg.get("video_backend", "decord")
    mixture = [
        (make_VisualPromptSingleDataset(root, name, robot_type, backend, action_indices), weight)
        for (name, robot_type), weight in weights.items()
    ]
    return VisualPromptMixtureDataset(
        mixture,
        mode=mode,
        balance_dataset_weights=balance_dataset_weights,
        seed=seed,
        data_cfg=data_cfg,
        visual_prompt_dir=data_cfg.get("visual_prompt_dir", None),
        allow_missing_visual_prompts=data_cfg.get("allow_missing_visual_prompts", False),
        target_object_prompt_type=data_cfg.get("target_object_prompt_type", "crosshair"),
        target_location_prompt_type=data_cfg.get("target_location_prompt_type", "box"),
        feed_both_images=data_cfg.get("feed_both_images", False),
    )
