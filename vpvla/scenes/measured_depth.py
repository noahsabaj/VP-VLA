"""Apply paired-camera error patterns inside a simulated silhouette, with no detector access."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

MODES = ("paired_gaps", "paired_signed")
MISSING, UNRESOLVED, MEASURED = range(3)


def bank_path() -> Path:
    value = os.environ.get("VPVLA_DEPTH_BANK")
    if not value or not Path(value).is_file():
        raise FileNotFoundError("Set VPVLA_DEPTH_BANK to the prepared paired-camera archive")
    return Path(value).resolve()


def rank_map(source_rows: np.ndarray, target_rows: np.ndarray) -> np.ndarray:
    """Map destination foreground pixels in row-major order to quantiles of source foreground."""
    src = np.asarray(source_rows, dtype=np.int64)
    dst = np.asarray(target_rows, dtype=np.int64)
    if src.ndim != 1 or dst.ndim != 1 or not len(src) or np.any(src <= 0) or np.any(dst <= 0):
        raise ValueError("Expected lengths of nonempty rows")
    if not len(dst):
        return np.empty(0, dtype=np.int64)
    src_end, dst_end = src.cumsum(), dst.cumsum()
    # Target row midpoint in cumulative area, expressed as a source pixel index.
    middle = (2 * dst_end - dst) * src_end[-1] // (2 * dst_end[-1])
    row = np.searchsorted(src_end, middle, side="right")
    j = np.repeat(np.arange(len(dst)), dst)
    rank = np.arange(dst_end[-1]) - (dst_end - dst)[j]
    x = (2 * rank + 1) * src[row[j]] // (2 * dst[j])
    return (src_end - src)[row[j]] + x


@dataclass(frozen=True)
class DepthPattern:
    name: str
    rows: np.ndarray
    state: np.ndarray
    error: np.ndarray

    def __post_init__(self):
        if (
            self.rows.ndim != 1
            or not self.rows.size
            or self.rows.dtype.kind not in "iu"
            or np.any(self.rows <= 0)
            or self.state.shape != (int(self.rows.sum()),)
            or self.error.shape != self.state.shape
            or not np.isin(self.state, [MISSING, UNRESOLVED, MEASURED]).all()
            or not np.isfinite(self.error).all()
            or np.any(self.error[self.state != MEASURED] != 0)
        ):
            raise ValueError("Invalid foreground geometry or depth pattern")

    def apply(self, depth: np.ndarray, silhouette: np.ndarray, *, signed: bool) -> dict:
        """Mutate only the target depth. Gaps and signed treatments censor the same pixels."""
        if depth.ndim != 2 or depth.shape != silhouette.shape or depth.dtype.kind != "f" or silhouette.dtype != bool:
            raise ValueError("Expected aligned floating-point depth and a boolean silhouette")
        lengths = silhouette.sum(axis=1)
        indices = rank_map(self.rows, lengths[lengths > 0])
        z = depth[silhouette]
        kind = self.state[indices]
        shifted = (z + self.error[indices]).astype(z.dtype)
        valid = (z > 0.001) & (z < 2)
        outside = valid & (kind == MEASURED) & ~((shifted > 0.001) & (shifted < 2))
        lost = (kind == MISSING) | outside | ~valid
        depth[silhouette] = np.where(lost, 0, shifted if signed else z)
        return {
            "pattern": self.name,
            "visible": len(indices),
            "removed": int(lost.sum()),
            "censored": int(outside.sum()),
            "unresolved": int(((kind == UNRESOLVED) & valid).sum()),
            "paired": int(((kind == MEASURED) & ~lost).sum()),
            "signed": signed,
        }


@cache
def load_bank(path: Path) -> dict[str, DepthPattern]:
    with np.load(path, allow_pickle=False) as archive:
        keys = archive["episodes"].tolist()
        names = archive["frames"].tolist()
        if not keys or len(set(keys)) != len(keys) or len(set(names)) != len(keys):
            raise ValueError("Missing or repeated matched depth patterns")
        return {
            key: DepthPattern(name, archive[f"rows{i}"], archive[f"state{i}"], archive[f"error{i}"])
            for i, (key, name) in enumerate(zip(keys, names, strict=True))
        }
