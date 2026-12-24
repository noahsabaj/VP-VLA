"""3D object localization from SAM 3.1 masks + depth and first-frame ASM feature extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from vpvla.config import EvalConfig
from vpvla.policy_io import FINGER_CLOSED, FINGER_OPEN
from vpvla.services.depth import DepthClient, align_monocular_depth
from vpvla.services.sam31 import SAMClient

from .base import Frame, Ref
from .geometry import CameraView, depth_roughness, short_width

SAM_THRESHOLDS = (0.5, 0.3, 0.1, 0.03)
DEPTH_COMPLETION_THRESHOLD = 0.3  # of the mask, below which monocular depth fills the object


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
    points_xy: np.ndarray | None = None
    sam_score: float | None = None
    error_xy: float | None = None
    error_3d: float | None = None

    @property
    def center3(self) -> np.ndarray:
        """(3,) object center, halfway between top and bottom."""
        return np.array([self.center[0], self.center[1], 0.5 * (self.top + self.bottom)], dtype=np.float64)


@dataclass(frozen=True)
class ObjectLocalizer:
    """Finds 3D object poses from SAM 3.1 masks and depth. `depth` is set for monocular completion only."""

    sam: SAMClient
    depth: DepthClient | None
    settings: EvalConfig

    def locate(
        self,
        frame: Frame,
        view: CameraView,
        ref: Ref | None,
        which: str,
        *,
        truth: dict[str, Any] | None,
        features: dict[str, Any] | None,
        sam_log: list[dict[str, Any]],
    ) -> LocatedObject | None:
        """Find the thing that `ref` names (`which` is 'grasp' or 'place'), and describe it in `features` if given.

        A point that was marked on this frame is exact, so SAM's threshold drops until a mask covers it. The thing may
        have moved since an earlier frame, so an older point only chooses among the first masks found.
        """
        if ref is None or not ref.phrase:
            return None
        point = ref.point
        exact = point is not None and point.step == frame.step

        image = frame.rgb
        found_any = None
        for threshold in SAM_THRESHOLDS:
            seg = self.sam.segment(image, ref.phrase, threshold=threshold)
            masks, scores = seg["masks"], np.asarray(seg["scores"])
            if len(masks) == 0:
                continue
            found_any = found_any or (masks, scores)
            if not exact or any(mask_contains(m, point) for m in masks):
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
        if features is not None:
            self._record_features(features, which, scores, mask, pts, view)

        # Optional scale-aligned monocular depth completion fallback when object depth is missing
        if self.depth is not None:
            if view.valid_fraction(mask) < DEPTH_COMPLETION_THRESHOLD:
                mono = self.depth.predict(image)
                completed = align_monocular_depth(view.depth, mono, fill_mask=mask.astype(bool))
                view.fill_missing_depth(completed)
                pts = view.object_points(mask)
                if features is not None:
                    features[f"{which}_depth_completed"] = True
                    features[f"{which}_completed_points"] = len(pts)

        covers = point is not None and mask_contains(mask, point)
        sam_log.append({"which": which, "name": ref.phrase, "score": score, "covers_point": covers})
        if len(pts) < 5:
            return None

        center = np.median(pts[:, :2], axis=0)
        target_plane = self.settings.planner.depth_completion == "target_plane"
        measure_shift = self.settings.noise.missing_depth == "target_mixed_80"
        if which == "place" and (target_plane or (measure_shift and features is not None)):
            corrected = view.horizontal_center(mask, pts)
            if features is not None:
                features["place_plane_used"] = target_plane and corrected is not None
                if corrected is not None:
                    features["place_plane_shift_m"] = float(np.linalg.norm(center - corrected))
            if corrected is not None and target_plane:
                center = corrected
        top = float(np.percentile(pts[:, 2], 95))
        bottom = float(np.percentile(pts[:, 2], 5))
        found = LocatedObject(center=center, top=top, bottom=bottom, points_xy=pts[:, :2], sam_score=score)
        if truth is not None:
            found.error_xy = float(np.linalg.norm(center - truth["center"]))
            found.error_3d = float(np.linalg.norm(found.center3 - truth["center3"]))
        return found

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
        features[f"{which}_valid_depth_frac"] = view.valid_fraction(m)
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
                span = 2.0 * (FINGER_OPEN - FINGER_CLOSED)
                features["grasp_grip_margin"] = (span - width) / span
