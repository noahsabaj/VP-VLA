"""Freeze the three online calibration rules and rotate execution order across fresh layout blocks."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from experiments.common import write_immutable
from vpvla.config import LayoutConfig
from vpvla.controllers.selector import TwoModelASM
from vpvla.controllers.support import PolicyCalibration

from .calibration import calibration_prefix
from .prepare import COUNT, build_selector, configs

ARMS = ("guard", "scene", "request")
BLOCKS = ((0, 11), (11, 22), (22, COUNT))
SEED = 33
BUDGET = 8


def models(guard: TwoModelASM, history: dict[str, list[int]]) -> dict[str, TwoModelASM]:
    if guard.support is None or guard.calibration is not None or len(history) != 8:
        raise ValueError("Expected the original transfer guard and eight prior requests")
    observations = {text: tuple(values[:BUDGET]) for text, values in history.items()}
    if any(len(v) != BUDGET for v in observations.values()):
        raise ValueError("Incomplete prior outcomes")
    return {
        "guard": guard,
        **{
            mode: TwoModelASM(
                guard.planner,
                guard.vla,
                trained_on=guard.trained_on,
                support=guard.support,
                calibration=PolicyCalibration(mode, observations),
            )
            for mode in ("scene", "request")
        },
    }


def schedule(checkpoint: Path, folder: Path):
    base = next(c for c in configs(checkpoint, Path(), Path()) if c.name == "t5_guarded")
    for block, bounds in enumerate(BLOCKS):
        for arm in ARMS[block:] + ARMS[:block]:
            cfg = replace(
                base,
                name=f"probe_{block}_{arm}",
                layouts=LayoutConfig.parse(f"iid{SEED}", episodes=COUNT),
                episode_range=bounds,
                selector_path=str(folder / "models" / f"{arm}.json"),
            )
            cfg.validate()
            yield block, arm, cfg


def prepare(data: Path, folder: Path):
    archive = data / "paper_runs"
    guard = build_selector(archive, data / "marriage/data/planner_demos_reworded/meta/tasks.jsonl")
    for label, model in models(guard, calibration_prefix(archive)).items():
        write_immutable(folder / "models" / f"{label}.json", model.to_json())
    checkpoint = data / "marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt"
    for _, _, cfg in schedule(checkpoint, folder):
        write_immutable(folder / "configs" / f"{cfg.name}.json", cfg.to_dict())
        print(cfg.name)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    prepare(args.data.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
