"""Prepare the matched arms for the one-view reservation study."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from experiments.common import write_immutable
from vpvla.config import EvalConfig, NoiseConfig

from .partial_config import partial_runs

MODES = {"shared": "second_shared", "raw": "none", "second": "second_view", "plane": "target_plane"}


def view_runs() -> list[EvalConfig]:
    base = partial_runs()[0]
    result = []
    for name, mode in MODES.items():
        cfg = replace(
            base,
            name=f"look_{name}",
            noise=NoiseConfig(missing_depth="target_mixed_80"),
            planner=replace(base.planner, depth_completion=mode),
        )
        cfg.validate()
        result.append(cfg)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for cfg in view_runs():
        write_immutable(args.out / "configs" / f"{cfg.name}.json", cfg.to_dict())
        print(cfg.name)


if __name__ == "__main__":
    main()
