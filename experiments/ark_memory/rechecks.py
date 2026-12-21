"""Verify the autonomous rechecks and publish compact, paired outcomes without checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

from vpvla.analysis import compare_arms
from vpvla.provenance import file_digest
from vpvla.schema import load_episodes, matched_keys, read_manifest

from .frozen import BLACKOUT, FRESH_SEED, TWO_STEP, settings, variants, verify_freeze

SEEDS = (16, FRESH_SEED)
FAMILIES = (BLACKOUT, TWO_STEP)
LEARNED = (BLACKOUT[1], TWO_STEP[1])
OUT = Path(__file__).resolve().parents[1] / "learning_results" / "rechecks"


def design():
    for family in FAMILIES:
        for arm in family:
            for seed in SEEDS:
                yield arm, seed, "native"
                if seed == FRESH_SEED and arm in LEARNED:
                    yield arm, seed, "all_linear"
                    yield arm, seed, "all_kv"
                    if family == BLACKOUT:
                        yield arm, seed, "drop_keyframes"
                        yield arm, seed, "keep_only_keyframes"


def paired(data, baseline):
    values = ({("held_out", k): v for k, v in arm.items()} for arm in (data, baseline))
    comp = compare_arms(*values, unit_mode="index")
    return dict(
        rescues=sum(data[k] > v for k, v in baseline.items()),
        losses=sum(data[k] < v for k, v in baseline.items()),
        diff_pp=round(100 * comp.diff, 5),
        interval_pp=[round(100 * bound, 5) for bound in (comp.ci_low, comp.ci_high)],
    )


def summarize(rows: list[dict]) -> list[dict]:
    """Compare native models with the Markov policy, overrides with the same weights."""
    groups = defaultdict(dict)
    for r in rows:
        key = r["arm"], int(r["layout_seed"]), r["routing"]
        i = int(r["index"])
        if i in groups[key] or str(r["success"]) not in ("0", "1"):
            raise ValueError("Duplicate trial or invalid outcome")
        groups[key][i] = r
    if set(groups) != set(design()):
        raise ValueError("Missing or unexpected frozen conditions")
    report = []
    for arm, seed, mode in design():
        blackout = arm in BLACKOUT
        n = 16 if blackout else 8
        group = groups[arm, seed, mode]
        if group.keys() != set(range(n)):
            raise ValueError("Incomplete recheck")
        stats = ("consecutive_grasp", "src_on_target") if blackout else ("spoon_on_towel", "carrot_on_plate")
        row = dict(arm=arm, layout_seed=seed, routing=mode, n=n)
        for feature in ("success", *stats):
            if any(str(r[feature]) not in ("0", "1") for r in group.values()):
                raise ValueError(f"Missing {feature}")
            row[feature] = sum(int(r[feature]) for r in group.values())
        retained = [float(r["mean_kv"]) for r in group.values() if r["mean_kv"] not in (None, "")]
        if retained:
            if len(retained) != n or any(not 0 <= v <= 1 for v in retained):
                raise ValueError("Invalid fraction of retained frames")
            row["mean_kv"] = round(math.fsum(retained) / n, 6)
        reference = (BLACKOUT if blackout else TWO_STEP)[0] if mode == "native" else arm
        if (arm, mode) != (reference, "native"):
            row["reference"] = reference
            row["paired"] = paired(
                *({k: int(v["success"]) for k, v in cell.items()} for cell in (group, groups[reference, seed, "native"]))
            )
        report.append(row)
    return report


def provenance(root: Path, name: str):
    manifest = read_manifest(root)
    meta = manifest.provenance
    if (
        manifest.run_name != name
        or meta["dirty"] is not False
        or meta["simulator"]["dirty"] is not False
        or meta["commit"] != manifest.git_commit
    ):
        raise ValueError(f"Unverified source for {name}")
    return manifest.config, dict(
        commit=meta["commit"],
        source=meta["source_sha256"],
        simulator=meta["simulator"]["source_sha256"],
        inputs={k: x["sha256"] for k, x in meta["inputs"].items()},
        manifest=file_digest(root / "run.json"),
    )


def extract(root: Path, archive: Path):
    rows = []
    audit = {}
    reference = {}
    for family in FAMILIES:
        for arm in family:
            source = archive / arm
            dest = root / arm
            cfg, _ = settings(source)
            log, meta = provenance(dest, arm)
            steps, version = log["grad_steps"], log["policy_version"]
            if (
                log["experiment"] != "frozen_recheck"
                or log["tasks"] != cfg.tasks
                or log["seed"] != cfg.seed
                or log["episodes_per_task"] != cfg.eval_episodes
                or tuple(log["seeds"]) != SEEDS
                or steps <= 0
                or cfg.policy_type != ("markov" if arm == family[0] else "ark")
                or meta["inputs"]["config"] != file_digest(source / "config.json")
            ):
                raise ValueError("Checkpoint or configuration changed")
            meta.update(grad_steps=steps, version=version, logs={})
            audit[arm] = meta
            summaries = json.loads((dest / "results_summary.json").read_text())
            for seed in SEEDS:
                tag = f"iid{seed}"
                current = replace(cfg, eval_layout_seed=seed, save_videos=False)
                for mode in variants(cfg, seed):
                    label = f"{tag}_{mode}"
                    group = verify_freeze(dest, current, summaries.pop(label), tag, mode, version, steps)
                    matched_keys(reference.setdefault((family, seed), group), group, same_instruction=True)
                    meta["logs"][label] = file_digest(dest / "eval_probes" / label / "episodes.jsonl")
                    for (_, i), r in sorted(group.items()):
                        if not r.layout_truth or not r.instruction:
                            raise ValueError("Missing physical trial details")
                        rows.append(
                            dict(
                                arm=arm,
                                layout_seed=seed,
                                routing="native" if mode == "learned" else mode,
                                index=i,
                                success=int(r.success),
                                mean_kv=r.controller.get("mean_kv_retained_frac"),
                                **{
                                    k: int(r.episode_stats[k]) if k in r.episode_stats else ""
                                    for k in ("consecutive_grasp", "src_on_target", "spoon_on_towel", "carrot_on_plate")
                                },
                            )
                        )
            if summaries:
                raise ValueError(f"Unexpected probes for {arm}")
    if any(len({m[key] for m in audit.values()}) != 1 for key in ("source", "simulator")):
        raise ValueError("Rechecks used different runtimes")
    if len({m["inputs"]["policy"] for m in audit.values()}) != len(audit):
        raise ValueError("A checkpoint was reused across trained arms")
    return rows, audit


def save(out: Path, name: str, rows: list[dict], report, audit):
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"{name}.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for filename, data in ((name, report), (f"{name}_sources", audit)):
        (out / f"{filename}.json").write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def retarget_rows(root: Path, out: Path):
    from .placement import TASK

    cfg, audit = provenance(root, "retarget")
    teacher = json.loads((out / "placement_sources.json").read_text())
    hashes = {k: v for k, v in teacher["inputs"].items() if k.startswith("prefix_")}
    if (
        cfg["experiment"] != "retarget_control"
        or audit["inputs"] != hashes
        or audit["simulator"] != teacher["simulator"]
        or len(hashes) != 16
    ):
        raise ValueError("Recorded interventions are based on different inputs")
    rows = []
    reference = None
    audit["logs"] = {}
    for goal in ("far", "near"):
        records = {(r.task, r.episode_id): r for r in load_episodes(root / goal)}
        if reference is None:
            reference = records
        audit["logs"][goal] = file_digest(root / goal / "episodes.jsonl")
        for key in matched_keys(reference, records, same_instruction=True):
            r = records[key]
            c = r.controller
            if (
                r.task != TASK
                or r.layout_seed != 100
                or not r.layout_per_episode
                or not r.layout_truth
                or c["goal"] != goal
                or c["mode"] != "retarget_control"
                or f"prefix_{r.episode_id}" not in hashes
                or r.success != r.episode_stats["carrot_on_plate"]
            ):
                raise ValueError("Invalid retargeted trial")
            rows.append(
                dict(
                    index=r.episode_id,
                    goal=goal,
                    handoff=c["handoff"],
                    steps=r.steps,
                    rise_mm=c["rise_mm"],
                    initial_error_m=c["initial_error_m"],
                    on_far=int(r.success),
                    on_near=int(r.episode_stats["carrot_on_other_plate"]),
                )
            )
    return rows, audit


def score_retarget(rows: list[dict]):
    groups = defaultdict(dict)
    for r in rows:
        i, goal = int(r["index"]), r["goal"]
        if (
            not 160 <= i < 300
            or goal in groups[i]
            or not 0 < int(r["handoff"]) < int(r["steps"]) <= 120
            or (str(r["on_far"]), str(r["on_near"])) not in {("1", "0"), ("0", "1"), ("0", "0")}
            or not math.isfinite(float(r["rise_mm"]))
            or not math.isfinite(float(r["initial_error_m"]))
        ):
            raise ValueError("Invalid or repeated control")
        groups[i][goal] = r
    if len(groups) != 16 or any(
        set(pair) != {"near", "far"} or pair["near"]["handoff"] != pair["far"]["handoff"] for pair in groups.values()
    ):
        raise ValueError("Incomplete pickup controls")
    return dict(
        layouts=len(groups),
        both_goals=sum(int(g["near"]["on_near"]) * int(g["far"]["on_far"]) for g in groups.values()),
        near_correct=sum(int(g["near"]["on_near"]) for g in groups.values()),
        far_correct=sum(int(g["far"]["on_far"]) for g in groups.values()),
        min_lift_mm=min(float(r["rise_mm"]) for r in rows),
        max_initial_error_m=max(float(r["initial_error_m"]) for r in rows),
    )


def check(out: Path, name: str, scorer):
    with (out / f"{name}.csv").open() as f:
        rows = list(csv.DictReader(f))
    if name == "retarget":
        sources = json.loads((out / "placement_sources.json").read_text())
        control = json.loads((out / "retarget_sources.json").read_text())
        hashes = {k: v for k, v in sources["inputs"].items() if k.startswith("prefix_")}
        if hashes != control["inputs"] or control["simulator"] != sources["simulator"]:
            raise ValueError("Unmatched pickup inputs")
        with (out / "placement.csv").open() as handle:
            pickups = {(r["index"], r["handoff"]) for r in csv.DictReader(handle) if r["arm"] != "reference"}
        if pickups != {(r["index"], r["handoff"]) for r in rows} or {"prefix_" + i for i, _ in pickups} != hashes.keys():
            raise ValueError("Mismatch between learner and teacher prefixes")
    report = scorer(rows)
    if json.loads((out / f"{name}.json").read_text()) != report:
        raise ValueError(f"Stale {name} summary")
    print(f"Verified {len(rows)} {name} trials.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("frozen", "placement", "retarget"))
    parser.add_argument("--root", type=Path, help="Raw results for the selected study")
    parser.add_argument("--archive", type=Path, help="Original ark_memory_runs folder for the frozen study")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    if args.study == "frozen":
        scorer = summarize
        if args.root:
            if not args.archive:
                parser.error("--archive is required for exporting the frozen study")
            rows, audit = extract(args.root, args.archive)
            save(args.out, "frozen", rows, scorer(rows), audit)
    elif args.study == "retarget":
        scorer = score_retarget
        if args.root:
            rows, audit = retarget_rows(args.root, args.out)
            save(args.out, args.study, rows, scorer(rows), audit)
    else:
        from .placement import results, score_placement

        scorer = score_placement
        if args.root:
            _, audit = provenance(args.root, "placement")
            report, rows = results(args.root)
            audit["logs"] = {
                p.relative_to(args.root).as_posix(): file_digest(p) for p in sorted(args.root.rglob("episodes.jsonl"))
            }
            save(args.out, "placement", rows, report, audit)
    check(args.out, args.study, scorer)


if __name__ == "__main__":
    main()
