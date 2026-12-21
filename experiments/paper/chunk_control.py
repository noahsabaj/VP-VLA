"""Matched tests of gripper release and time-aligned prediction chunks."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from experiments.transfer.export import _json
from experiments.transfer.prepare import _write_immutable
from experiments.transfer.score import _contrast
from vpvla.analysis import Run
from vpvla.config import EvalConfig, LayoutConfig, PolicyConfig
from vpvla.provenance import check_config, check_identity, file_digest
from vpvla.scenes import suite_tasks
from vpvla.schema import matched_keys

CELLS = {
    "two_direct": (2, 1, "direct"),
    "two_gripper": (2, 1, "gripper"),
    "one_direct": (1, 1, "direct"),
    "two_aligned": (2, 1, "aligned"),
    "three_direct": (3, 1, "direct"),
    "one_aligned": (1, 1, "aligned"),
    "two_refresh2": (2, 2, "direct"),
}
SEED = 35
TASKS = suite_tasks("simpler")
KEYS = {(t, i) for t in TASKS for i in range(8)}
OUT = Path(__file__).with_name("chunk_results")


def config(arm: str, checkpoint: str):
    stride, sam, mode = CELLS[arm]
    cfg = EvalConfig(
        name="chunk_" + arm,
        controller="vla",
        suite="simpler",
        layouts=LayoutConfig.parse(f"iid{SEED}", episodes=8),
        policy=PolicyConfig(ckpt_path=checkpoint, action_stride=stride, sam_refresh_every=sam, action_aggregation=mode),
        workers=4,
        save_videos=False,
        resume=True,
    )
    cfg.validate()
    return cfg


def measured(arm, record):
    data = record.controller
    changes = data["command_changes"]
    if (
        (data["action_stride"], data["sam_refresh_every"], data["action_aggregation"]) != CELLS[arm]
        or any(state != ("CLOSED" if n % 2 == 0 else "OPEN") for n, (_, state) in enumerate(changes))
        or record.steps != 120
        or record.layout_seed != SEED
        or not record.layout_per_episode
        or not record.layout_truth
        or not record.instruction
        or data["policy_queries"] != record.model_calls["vla"]["calls"]
    ):
        raise ValueError("Unmatched trial or invalid command trace")
    return dict(
        arm=arm,
        task=record.task,
        index=record.episode_id,
        success=int(record.success),
        grasp=int(record.episode_stats["is_src_obj_grasped"]),
        changes="|".join(str(step) for step, _ in changes),
        policy_calls=data["policy_queries"],
        sam_calls=data["sam_queries"],
        closed_queries=data["closed_queries"],
        later_open=data["later_open"],
        seconds=record.wall_seconds,
    )


def extract(root: Path):
    rows = []
    first = None
    sources = {}
    for arm in CELLS:
        run = Run.load(root / ("chunk_" + arm))
        stamp = run.manifest
        if not stamp or run.name != "chunk_" + arm or len(run.records) != len(KEYS) or set(run.by_key) != KEYS:
            raise ValueError(f"Expected the full arm {arm}")
        cfg = config(arm, stamp.config["policy"]["ckpt_path"])
        check_config(stamp.config, cfg.to_dict(), ignore=set())
        meta = stamp.provenance
        if meta["dirty"] is not False or meta["simulator"]["dirty"] is not False or meta["commit"] != stamp.git_commit:
            raise ValueError("Unverified source revision")
        if first is None:
            first = run
            origin = json.loads(
                (Path(__file__).resolve().parents[2] / "paper/data/transfer/provenance.json").read_text()
            )["sha256"]
            if any(
                meta["inputs"][key]["sha256"] != origin[key]
                for key in ("checkpoint", "config.yaml", "dataset_statistics.json")
            ):
                raise ValueError("Changed action model")
        if stamp.git_commit != first.manifest.git_commit:
            raise ValueError("Mixed revisions across arms")
        check_identity(first.manifest.provenance, meta)
        matched_keys(first.by_key, run.by_key, same_instruction=True)
        rows.extend(measured(arm, r) for _, r in sorted(run.by_key.items()))
        sources[arm] = {
            "episodes": file_digest(run.path / "episodes.jsonl"),
            "manifest": file_digest(run.path / "run.json"),
        }
    return rows, dict(
        commit=meta["commit"],
        source=meta["source_sha256"],
        simulator=meta["simulator"]["source_sha256"],
        inputs={k: i["sha256"] for k, i in meta["inputs"].items()},
        runs=sources,
    )


def summarize(records):
    cells = {arm: {} for arm in CELLS}
    for row in records:
        arm = row["arm"]
        key = row["task"], int(row["index"])
        changes = [int(t) for t in row["changes"].split("|")] if row["changes"] else []
        r = {k: int(row[k]) for k in ("success", "grasp", "policy_calls", "sam_calls", "closed_queries", "later_open")}
        seconds = float(row["seconds"])
        if (
            arm not in cells
            or key in cells[arm]
            or changes != sorted(set(changes))
            or any(not 1 <= t <= 120 for t in changes)
            or not 0 <= r["later_open"] <= r["closed_queries"] <= r["policy_calls"] <= 120
            or not 1 <= r["sam_calls"] <= r["policy_calls"]
            or r["success"] not in (0, 1)
            or r["grasp"] not in (0, 1)
            or not 0 < seconds < math.inf
        ):
            raise ValueError("Invalid or duplicate chunk trial")
        if r["policy_calls"] < math.ceil(120 / CELLS[arm][0]) or (
            CELLS[arm][1] == 1 and r["sam_calls"] != r["policy_calls"]
        ):
            raise ValueError("Inconsistent command or mask cadence")
        cells[arm][key] = {
            **r,
            "seconds": seconds,
            "closed": int(bool(changes)),
            "reopened": int(len(changes) >= 2),
            "grasp_without_reopen": int(r["grasp"] and len(changes) < 2),
            "deferred": int(r["later_open"] > 0),
        }
    if any(set(g) != KEYS for g in cells.values()):
        raise ValueError("Incomplete matched chunk control")
    outcomes = {name: {k: r["success"] for k, r in group.items()} for name, group in cells.items()}
    report = {}
    for name, group in cells.items():
        result = {k: sum(row[k] for row in group.values()) for k in next(iter(group.values())) if k != "seconds"}
        result.update(
            n=len(group),
            mean_episode_s=round(mean(r["seconds"] for r in group.values()), 4),
            by_task={task: sum(v for (t, _), v in outcomes[name].items() if task == t) for task in TASKS},
        )
        report[name] = result
    comparisons = {}
    for a, b in [
        *((name, "two_direct") for name in CELLS if name not in ("one_aligned", "two_direct")),
        ("two_aligned", "one_aligned"),
    ]:
        diff = _contrast(outcomes[a], outcomes[b], clustered=True)
        diff.update(
            episodes_won=sum(outcomes[a][k] > outcomes[b][k] for k in KEYS),
            episodes_lost=sum(outcomes[a][k] < outcomes[b][k] for k in KEYS),
        )
        comparisons[a + "_vs_" + b] = diff
    return dict(arms=report, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path, help="Private lab data root")
    group.add_argument("--raw", type=Path)
    group.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.prepare:
        if not args.out:
            parser.error("Specify an output folder for lab configurations")
        path = args.prepare.resolve() / "marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt"
        for arm in CELLS:
            cfg = config(arm, str(path))
            _write_immutable(args.out / "configs" / f"{cfg.name}.json", cfg.to_dict())
            print(cfg.name)
        return
    out = args.out or OUT
    table, meta, summary = out / "trials.csv", out / "sources.json", out / "summary.json"
    if args.raw:
        rows, evidence = extract(args.raw)
        result = summarize(rows)
        out.mkdir(parents=True, exist_ok=True)
        with table.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        evidence["trials"] = file_digest(table)
        _json(meta, evidence)
        _json(summary, result)
    with table.open() as stream:
        result = summarize(csv.DictReader(stream))
    if file_digest(table) != json.loads(meta.read_text())["trials"] or result != json.loads(summary.read_text()):
        raise SystemExit("Changed chunk control or result")
    print("Verified seven matched controls and gripper transition logs.")


if __name__ == "__main__":
    main()
