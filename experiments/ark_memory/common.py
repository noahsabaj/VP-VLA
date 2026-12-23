"""Recheck design and run checks shared by the memory studies, without simulator or model imports."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from vpvla.config import MachineConfig

BLACKOUT = ("p2_5way_markov", "p2_5way_ark_15pct", "p2_5way_all_linear", "p2_5way_all_kv", "p2_5way_periodic_15pct")
TWO_STEP = ("p3_twostep_markov", "p3_twostep_ark_15pct", "p3_twostep_all_linear")
FRESH_SEED = 31


def require_gpu0(machine: MachineConfig) -> None:
    if 0 in machine.off_limits_gpus or os.environ.get("CUDA_VISIBLE_DEVICES") != "0":
        raise RuntimeError("Use the guarded launcher scripts/gpu0.sh")


def final_checkpoint(run: Path) -> tuple[dict[str, Any], Path]:
    """Last evaluation row and the weights it measured. A run that stopped before its training budget is refused."""
    config = json.loads((run / "config.json").read_text())
    row = json.loads((run / "live_curve.jsonl").read_text().splitlines()[-1])
    if row["active_wall_seconds"] < 60 * config["minutes"]:
        raise ValueError(f"No final training probe in {run}")
    return row, run / "checkpoints" / f"{row['probe_tag']}.pt"
