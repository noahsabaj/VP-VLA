"""Matched tests of gripper release and time-aligned prediction chunks."""

from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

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
CONFIRM_SEED = 37
CONFIRM = ("one_aligned", "two_aligned")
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


def schedule(checkpoint: str, confirmation: bool = False):
    if not confirmation:
        for arm in CELLS:
            yield 0, arm, config(arm, checkpoint)
        return
    for block, sequence in enumerate((CONFIRM, CONFIRM[::-1])):
        for arm in sequence:
            cfg = replace(
                config(arm, checkpoint),
                name=f"confirm_{block}_{arm.split('_')[0]}",
                layouts=LayoutConfig.parse(f"iid{CONFIRM_SEED}", episodes=16),
                episode_range=(8 * block, 8 * (block + 1)),
            )
            cfg.validate()
            yield block, arm, cfg


def measured(arm, record, seed=SEED):
    data = record.controller
    changes = data["command_changes"]
    if (
        (data["action_stride"], data["sam_refresh_every"], data["action_aggregation"]) != CELLS[arm]
        or any(state != ("CLOSED" if n % 2 == 0 else "OPEN") for n, (_, state) in enumerate(changes))
        or record.steps != 120
        or record.layout_seed != seed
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


def extract(root: Path, confirmation=False):
    rows = []
    first = None
    sources = {}
    blocks = {}
    for block, arm, cfg in schedule("checkpoint", confirmation):
        run = Run.load(root / cfg.name)
        stamp = run.manifest
        expected = {(task, i + block * 8) for task, i in KEYS}
        if not stamp or run.name != cfg.name or len(run.records) != len(expected) or set(run.by_key) != expected:
            raise ValueError(f"Expected the full arm {arm}")
        cfg.policy.ckpt_path = stamp.config["policy"]["ckpt_path"]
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
        matched_keys(blocks.setdefault(block, run.by_key), run.by_key, same_instruction=True)
        rows.extend(measured(arm, r, cfg.layouts.seed) for _, r in sorted(run.by_key.items()))
        sources[run.name] = {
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


def _cells(records, confirmation):
    cells = {arm: {} for arm in (CONFIRM if confirmation else CELLS)}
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
    expected = {(t, i) for t in TASKS for i in range(16)} if confirmation else KEYS
    if any(set(g) != expected for g in cells.values()):
        raise ValueError("Incomplete matched chunk control")
    return cells


def _totals(cells):
    report = {}
    for name, group in cells.items():
        result = {k: sum(row[k] for row in group.values()) for k in next(iter(group.values())) if k != "seconds"}
        result.update(
            n=len(group),
            mean_episode_s=round(mean(r["seconds"] for r in group.values()), 4),
            by_task={task: sum(v["success"] for (t, _), v in group.items() if task == t) for task in TASKS},
        )
        for key in ("policy_calls", "sam_calls"):
            result["mean_" + key] = round(result[key] / len(group), 4)
        report[name] = result
    return report


def _confirmation(cells, outcomes):
    a, b = CONFIRM
    left, right = cells[a], cells[b]
    delta = _contrast(outcomes[b], outcomes[a], clustered=True)
    times = np.array([[math.fsum(group[t, i]["seconds"] for t in TASKS) for i in range(16)] for group in (left, right)])
    # Draw complete task groups in the same order for both arms.
    draw = np.random.default_rng(0).integers(0, 16, size=(10000, 16))
    samples = times[:, draw].sum(axis=2)
    ratio = times[0].sum() / times[1].sum()
    ci = np.quantile(samples[0] / samples[1], [0.025, 0.975])
    delta.update(
        episodes_won=sum(outcomes[b][k] > outcomes[a][k] for k in left),
        episodes_lost=sum(outcomes[b][k] < outcomes[a][k] for k in left),
        speed_ratio=round(float(ratio), 4),
        speed_ratio_ci=[round(float(x), 4) for x in ci],
        passed_screen=bool(delta["diff_pp"] >= -1 and ratio > 1),
    )
    blocks = []
    for i in range(2):
        part = {name: {k: v for k, v in group.items() if k[1] // 8 == i} for name, group in cells.items()}
        blocks.append(_totals(part))
    return {"arms": _totals(cells), "two_vs_one": delta, "blocks": blocks}


def summarize(records, confirmation=False):
    cells = _cells(records, confirmation)
    outcomes = {name: {k: r["success"] for k, r in group.items()} for name, group in cells.items()}
    if confirmation:
        return _confirmation(cells, outcomes)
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
    return dict(arms=_totals(cells), comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", type=Path, help="Private lab data root")
    group.add_argument("--raw", type=Path)
    group.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--confirmation", action="store_true", help="Score only the two held-out iid37 settings")
    args = parser.parse_args()
    if args.prepare:
        if not args.out:
            parser.error("Specify an output folder for lab configurations")
        path = args.prepare.resolve() / "marriage/runs/vlapl/checkpoints/steps_20000_pytorch_model.pt"
        for _, _, cfg in schedule(str(path), args.confirmation):
            _write_immutable(args.out / "configs" / f"{cfg.name}.json", cfg.to_dict())
            print(cfg.name)
        return
    out = args.out or (OUT / "confirmation" if args.confirmation else OUT)
    table, meta, summary = out / "trials.csv", out / "sources.json", out / "summary.json"
    if args.raw:
        rows, evidence = extract(args.raw, args.confirmation)
        result = summarize(rows, args.confirmation)
        out.mkdir(parents=True, exist_ok=True)
        with table.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        evidence["trials"] = file_digest(table)
        _json(meta, evidence)
        _json(summary, result)
    with table.open() as stream:
        result = summarize(csv.DictReader(stream), args.confirmation)
    if file_digest(table) != json.loads(meta.read_text())["trials"] or result != json.loads(summary.read_text()):
        raise SystemExit("Changed chunk control or result")
    print(
        "Verified matched one-step and two-step confirmation."
        if args.confirmation
        else "Verified seven matched controls and gripper transition logs."
    )


if __name__ == "__main__":
    main()
