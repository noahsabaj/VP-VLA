"""Prepare a frozen task-free selector, training support, and iid27 rollout configs."""

from __future__ import annotations

import argparse
import json
from itertools import chain
from pathlib import Path
from typing import Any

from vpvla.config import EvalConfig, LayoutConfig, NoiseConfig, PlannerConfig, PolicyConfig
from vpvla.controllers.selector import TwoModelASM
from vpvla.controllers.support import TrainingSupport
from vpvla.provenance import file_digest
from vpvla.schema import load_episodes

SEED = 27
COUNT = 32
ONLINE_COUNT = 16
TASKS_SHA256 = "aa4864c48d1695ece30482cb8424b9730034f169f58c69edfff9e3fafc83888a"
TRAINING = ("vlmplan_iid11_none", "g1_vlmplan_harder_paper_none")
SUITES = {"t1": ("simpler", "default"), "t2": ("simpler", "synonyms"), "t5": ("novel", "default")}
DEPTHS = {"clean": NoiseConfig(), "harsh": NoiseConfig(depth="harsh"), "miss": NoiseConfig(missing_depth="target")}


def build_selector(base: Path, tasks: Path) -> TwoModelASM:
    if file_digest(tasks) != TASKS_SHA256:
        raise ValueError("VLA-PL training instruction file differs from the fixed study")
    asm_path = base / "models/asm_unified_t5.json"
    asm = TwoModelASM.load(asm_path)
    commands = [json.loads(line)["task"] for line in tasks.read_text().splitlines()]
    train = [load_episodes(base / name) for name in TRAINING]
    for records, count, seed in zip(train, (400, 352), (11, None), strict=True):
        if len(records) != count or any(r.layout_seed != seed for r in records):
            raise ValueError("Incomplete training support or unexpected seed")
    support = TrainingSupport.build(commands, chain.from_iterable(train))
    return TwoModelASM(
        asm.planner,
        asm.vla,
        trained_on={
            "selector_sha256": file_digest(asm_path),
            "tasks_sha256": TASKS_SHA256,
            "training_sha256": {n: file_digest(base / n / "episodes.jsonl") for n in TRAINING},
        },
        support=support,
    )


def configs(ckpt: Path, guarded: Path, rich: Path, *, workers: int = 4) -> list[EvalConfig]:
    runs: list[EvalConfig] = []

    def add(name: str, suite: str, kind: str, depth: str = "clean", *, prompt: str | None = None) -> None:
        online = kind == "selector"
        group, instruction = SUITES[suite]
        per_move = prompt is not None
        cfg = EvalConfig(
            name=name,
            controller=kind,
            suite=group,
            instruction_set=instruction,
            layouts=LayoutConfig.parse(f"iid{SEED}", episodes=ONLINE_COUNT if online else COUNT),
            noise=DEPTHS[depth],
            planner=PlannerConfig(task_source="vlm", planning_time=0.75, use_screw_precheck=True),
            policy=PolicyConfig(ckpt_path=str(ckpt), handoff_first_look=per_move)
            if kind != "planner"
            else PolicyConfig(),
            selector_path=str(rich if per_move else guarded) if online else None,
            per_subtask_routing=per_move,
            subtask_prompt=prompt or "atomic",
            escalate_on_failure=per_move,
            escalate_margin=0.25,
            subtask_vla_max_steps=55,
            workers=workers,
            save_videos=False,
            resume=True,
        )
        cfg.validate()
        runs.append(cfg)

    for suite in SUITES:
        add(f"{suite}_vla", suite, "vla")
        for depth in DEPTHS:
            if depth != "miss" or suite == "t5":
                add(f"{suite}_plan_{depth}", suite, "planner", depth)
    add("t5_guarded", "t5", "selector", "harsh")
    for prompt in ("episode", "atomic"):
        add(f"t5_prompt_{prompt}", "t5", "selector", "harsh", prompt=prompt)
    return runs


def _write_immutable(path: Path, data: dict[str, Any]) -> None:
    content = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise FileExistsError(f"Study inputs changed, refusing to overwrite {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Root of the historical runs and marriage folder")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    data, out = args.data.resolve(), args.out.resolve()
    tasks = data / "marriage/data/planner_demos_reworded/meta/tasks.jsonl"
    ckpt = data / "marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt"
    rich = data / "paper_runs_final/models/asm_rich_t5.json"
    guarded = out / "models/guarded.json"
    model = build_selector(data / "paper_runs", tasks)
    _write_immutable(guarded, model.to_json())
    for cfg in configs(ckpt, guarded, rich, workers=args.workers):
        _write_immutable(out / "configs" / f"{cfg.name}.json", cfg.to_dict())
        print(f"{cfg.name}: {len(cfg.resolved_tasks()) * cfg.layouts.episodes} episodes")


if __name__ == "__main__":
    main()
