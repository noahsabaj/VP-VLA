"""Crash-safe `.npz` files for collected stages and cached embeddings."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np


def save_npz(path: Path, arrays: dict[str, Any]) -> None:
    """Write `arrays` in one step, streaming to disk because the image stages exceed 1 GB."""
    tmp = path.with_name(f".{path.stem}.tmp.{os.getpid()}.npz")
    try:
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
