"""Prepare the separately specified matched partial-depth simulations."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from experiments.common import write_immutable
from vpvla.config import EvalConfig, NoiseConfig

from .prepare import configs

LOSSES = (80, 50)
ORDER = (("scatter", "raw"), ("side", "plane"), ("side", "raw"), ("scatter", "plane"))


def partial_runs() -> list[EvalConfig]:
    template = next(c for c in configs(Path(), Path(), Path()) if c.name == "t5_plan_clean")
    result = []
    for loss in LOSSES:
        for pattern, method in ORDER:
            planner = replace(template.planner, depth_completion="target_plane" if method == "plane" else "none")
            cfg = replace(
                template,
                name=f"target_{pattern}_{loss}_{method}",
                noise=NoiseConfig(missing_depth=f"target_{pattern}_{loss}"),
                planner=planner,
            )
            cfg.validate()
            result.append(cfg)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    for cfg in partial_runs():
        write_immutable(args.out / "configs" / f"{cfg.name}.json", cfg.to_dict())
        print(cfg.name)


if __name__ == "__main__":
    main()
