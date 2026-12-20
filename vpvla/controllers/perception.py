"""3D object localization from SAM 3.1 masks + depth and first-frame ASM feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vpvla.services.depth import align_monocular_depth

from .base import Observation
from .geometry import CameraView, depth_roughness, short_width
from .motion import FINGER_OPEN

SAM_THRESHOLDS = (0.5, 0.3, 0.1, 0.03)


def mask_contains(mask: np.ndarray, point: tuple[float, float] | list[float]) -> bool:
    m = np.asarray(mask)
    x, y = round(float(point[0])), round(float(point[1]))
    return 0 <= y < m.shape[0] and 0 <= x < m.shape[1] and bool(m[y, x])


def pick_mask(masks, scores, point: tuple[float, float] | list[float] | None) -> int:
    """Choose the target SAM mask: highest score without a point, or best covering/nearest mask with a point."""
    scores_arr = np.asarray(scores, dtype=float)
    if point is None:
        return int(np.argmax(scores_arr))
    inside = [i for i in range(len(masks)) if mask_contains(masks[i], point)]
    if inside:
        return max(inside, key=lambda i: float(scores_arr[i]))
    dists = []
    for m in masks:
        ys, xs = np.nonzero(np.asarray(m))
        dists.append(float(np.min(np.hypot(xs - point[0], ys - point[1]))) if len(xs) else float("inf"))
    return int(np.argmin(dists))


@dataclass
class LocatedObject:
    center: np.ndarray  # (2,) xy meters in base frame
    top: float
    bottom: float
    prompt: str = ""
    points_xy: np.ndarray | None = None
    mask: np.ndarray | None = None
    sam_score: float | None = None
    covers_point: bool = False
    error_xy: float | None = None
    error_3d: float | None = None


class ObjectLocalizer:
    """Finds 3D object poses from SAM 3.1 + CameraView depth (or simulator truth for debugging)."""

    def __init__(
        self,
        sam_client: Any | None = None,
        *,
        target_source: str = "camera",
        min_score: float = 0.0,
        depth_client: Any | None = None,
        depth_completion_threshold: float = 0.3,
        target_plane: bool = False,
        measure_shift: bool = False,
    ) -> None:
        self.sam = sam_client
        self.target_source = target_source
        self.min_score = min_score
        self.depth_client = depth_client
        self.depth_completion_threshold = float(depth_completion_threshold)
        self.target_plane = target_plane
        self.measure_shift = measure_shift

    @property
    def sam_model(self) -> str | None:
        return getattr(self.sam, "model_name", None) if self.sam is not None else None

    def locate(
        self,
        obs: Observation,
        view: CameraView,
        name: str | None,
        which: str,
        *,
        point: tuple[float, float] | list[float] | None = None,
        step_index: int = 0,
        features_out: dict[str, Any] | None = None,
        vlm_sam_log: list[dict[str, Any]] | None = None,
    ) -> LocatedObject | None:
        """Locate object (`which`='grasp' or 'place') and optionally record first-frame features."""
        truth = None
        if step_index == 0 and obs.sim_truth is not None:
            truth = obs.sim_truth.grasp_object if which == "grasp" else obs.sim_truth.place_target

        if self.target_source == "sim":
            if truth is None:
                return None
            return LocatedObject(center=truth["center"], top=truth["top"], bottom=truth["bottom"], prompt="sim")

        if not name or self.sam is None:
            return None

        image = obs.rgb
        found_any = None
        masks: Any = []
        scores = np.array([])
        for threshold in SAM_THRESHOLDS:
            seg = self.sam.segment(image, name, threshold=threshold)
            masks, scores = seg.get("masks", []), np.asarray(seg.get("scores", []))
            if len(masks) == 0:
                continue
            found_any = found_any or (masks, scores)
            if point is None or any(mask_contains(m, point) for m in masks):
                break
        else:
            if found_any is None:
                return None
            masks, scores = found_any

        chosen = pick_mask(masks, scores, point)
        score = float(scores[chosen])
        mask = np.asarray(masks[chosen])
        pts = view.object_points(mask)

        # Record raw sensor features BEFORE optional monocular depth completion so ASM & audits see raw missingness
        if features_out is not None:
            self._record_features(features_out, which, scores, mask, pts, view)

        # Optional scale-aligned monocular depth completion fallback when object depth is missing
        if self.depth_client is not None:
            m_bool = mask.astype(bool)
            raw_valid_frac = float((m_bool & (view.depth > 1e-3) & (view.depth < 2.0)).sum() / max(int(m_bool.sum()), 1))
            if raw_valid_frac < self.depth_completion_threshold:
                mono = self.depth_client.predict(image)
                completed = align_monocular_depth(view.depth, mono, fill_mask=m_bool)
                view.fill_missing_depth(completed)
                pts = view.object_points(mask)
                if features_out is not None:
                    features_out[f"{which}_depth_completed"] = True
                    features_out[f"{which}_completed_points"] = len(pts)

        rejected = bool(self.min_score and score < self.min_score)
        covers = point is not None and mask_contains(mask, point)
        if vlm_sam_log is not None:
            vlm_sam_log.append(
                {
                    "step": step_index,
                    "which": which,
                    "name": name,
                    "score": score,
                    "covers_point": covers,
                    "rejected": rejected,
                }
            )
        if rejected or len(pts) < 5:
            return None

        center = np.median(pts[:, :2], axis=0)
        if which == "place" and (self.target_plane or (self.measure_shift and features_out is not None)):
            corrected = view.horizontal_center(mask, pts)
            if features_out is not None:
                features_out["place_plane_used"] = self.target_plane and corrected is not None
                if corrected is not None:
                    features_out["place_plane_shift_m"] = float(np.linalg.norm(center - corrected))
            if corrected is not None and self.target_plane:
                center = corrected
        top = float(np.percentile(pts[:, 2], 95))
        bottom = float(np.percentile(pts[:, 2], 5))
        err_xy, err_3d = None, None
        if truth is not None:
            center3 = np.r_[center, 0.5 * (top + bottom)]
            err_xy = float(np.linalg.norm(center - truth["center"]))
            err_3d = float(np.linalg.norm(center3 - truth["center3"]))

        return LocatedObject(
            center=center,
            top=top,
            bottom=bottom,
            prompt=name,
            points_xy=pts[:, :2],
            mask=mask,
            sam_score=score,
            covers_point=covers,
            error_xy=err_xy,
            error_3d=err_3d,
        )

    @staticmethod
    def _record_features(
        features: dict[str, Any], which: str, scores: np.ndarray, mask: np.ndarray, pts: np.ndarray, view: CameraView
    ) -> None:
        s_sorted = np.sort(np.asarray(scores, dtype=float))
        m = np.asarray(mask).astype(bool)
        features[f"{which}_sam3_score"] = float(s_sorted[-1])
        features[f"{which}_sam3_count"] = len(s_sorted)
        features[f"{which}_sam3_ambiguity"] = float(s_sorted[-2] / max(s_sorted[-1], 1e-6)) if len(s_sorted) > 1 else 0.0
        features[f"{which}_mask_px"] = int(m.sum())
        features[f"{which}_points"] = len(pts)
        features[f"{which}_valid_depth_frac"] = float(
            (m & (view.depth > 1e-3) & (view.depth < 2.0)).sum() / max(int(m.sum()), 1)
        )
        roughness = depth_roughness(view.depth, m)
        features[f"{which}_depth_roughness"] = roughness
        if len(pts) >= 5:
            xy = pts[:, :2] - pts[:, :2].mean(axis=0)
            spread = np.sqrt(np.maximum(np.linalg.eigvalsh(xy.T @ xy / len(xy)), 0.0))
            features[f"{which}_height"] = float(np.percentile(pts[:, 2], 95) - np.percentile(pts[:, 2], 5))
            features[f"{which}_extent_long"] = float(4 * spread[1])
            features[f"{which}_extent_short"] = float(4 * spread[0])
            features[f"{which}_depth_spread"] = float(np.std(pts[:, 2]))
            width = short_width(pts[:, :2])
            features[f"{which}_width"] = width
            features[f"{which}_depth_roughness_rel"] = roughness / max(width, 0.005)
            if which == "grasp":
                span = 2.0 * (FINGER_OPEN - 0.015)
                features["grasp_grip_margin"] = (span - width) / span
