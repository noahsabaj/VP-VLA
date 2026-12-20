"""Audit autonomous probes separately from the assisted training episodes for both learner studies."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from vpvla.analysis import compare_arms
from vpvla.provenance import check_config, file_digest
from vpvla.schema import load_episodes, matched_keys, read_manifest

LIVE = ("live_carrot", "live_spoon", "batch_online_carrot", "offline_matched_carrot")
CUE = ("p1_cue_markov", "p1_cue_ark_15pct", "p1_cue_linear_0pct", "p1_cue_allkv_100pct")
OVERRIDES = ("learned", "all_linear", "all_kv", "drop_keyframes", "keep_only_keyframes")
NEAR, FAR = "CarrotOnNearPlate-v0", "CarrotOnFarPlate-v0"


def check_plate_pairs(records: dict):
    """In these two tasks the simulator swaps destination IDs while preserving the scene."""
    for index in {key[1] for key in records}:
        if (NEAR, index) not in records or (FAR, index) not in records:
            raise ValueError("Incomplete goal pair")
        a, b = (records[task, index].layout_truth for task in (NEAR, FAR))
        if not a or not b or len(a["objects_xy"]) != 3 or len(b["objects_xy"]) != 3:
            raise ValueError("Missing two-plate geometry")
        carrot, near, far = a["objects_xy"]
        if (
            b["objects_xy"] != [carrot, far, near]
            or a["source_yaw"] != b["source_yaw"]
            or a["source_xy"] != b["source_xy"]
            or a["target_xy"] != near
            or b["target_xy"] != far
            or near == far
        ):
            raise ValueError("Conflicting requests have different physical layouts")


def plate_outcomes(cell):
    def destination(task, row):
        cue = int(row["cue_seen"])
        hit, miss = int(row["success"]), int(row["other_plate"])
        if cue not in (0, 1) or (hit, miss) not in ((1, 0), (0, 1), (0, 0)):
            raise ValueError("Invalid cue or ambiguous plate outcome")
        if hit:
            return task
        return (NEAR if task == FAR else FAR) if miss else None

    indices = {i for _, i in cell}
    if cell.keys() != {(task, i) for task in (NEAR, FAR) for i in indices}:
        raise ValueError("Missing one of the conflicting requests")
    pairs = [(destination(NEAR, cell[NEAR, i]), destination(FAR, cell[FAR, i])) for i in sorted(indices)]
    return dict(
        layouts=len(pairs),
        both_goals=pairs.count((NEAR, FAR)),
        both_wrong=pairs.count((FAR, NEAR)),
        same_destination_class=sum(a == b for a, b in pairs),
        near_correct=sum(a == NEAR for a, b in pairs),
        far_correct=sum(b == FAR for a, b in pairs),
    )


def lines(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def probe(folder: Path, config: dict, summary: dict, expected_version: int):
    rows = load_episodes(folder)
    by_key = {(r.task, r.episode_id): r for r in rows}
    expected = {(t, i) for t in config["tasks"] for i in range(config["eval_episodes"])}
    if len(rows) != len(expected) or by_key.keys() != expected:
        raise ValueError(f"{folder} does not contain the entire evaluation set")
    versions = set()
    for r in rows:
        ctrl = r.controller
        if r.layout_seed != config["eval_layout_seed"] or not r.layout_per_episode:
            raise ValueError(f"{folder} has an unexpected evaluation layout")
        if (
            ctrl["trigger_mode"] != "always_policy"
            or ctrl["intervened_steps"]
            or ctrl.get("takeover_steps")
            or ctrl.get("commit")
            or ctrl["policy_steps"] != r.steps
        ):
            raise ValueError(f"{folder} contains assisted evaluation or replay updates")
        versions.update((ctrl["policy_version_start"], ctrl["policy_version_end"]))
    ok = sum(r.success for r in rows)
    if summary["eval_ok"] != ok or summary["eval_total"] != len(rows) or summary["eval_success"] != ok / len(rows):
        raise ValueError(f"Incorrect probe aggregate in {folder}")
    for task in config["tasks"]:
        success = sum(r.success for r in rows if r.task == task)
        if success / config["eval_episodes"] != summary["per_task_success"][task]:
            raise ValueError(f"Incorrect aggregate for {task} in {folder}")
    return by_key, versions == {expected_version}


def check_training(folder: Path, config: dict, *, memory: bool):
    directory = "offline_demos" if config["update_mode"] == "offline" else "train_rollouts"
    train = load_episodes(folder / directory)
    journal = lines(folder / "train_episodes.jsonl")
    if len(train) != len(journal):
        raise ValueError("Training rollout and episode journal lengths disagree")
    tasks = config["tasks"]
    for i, (r, j) in enumerate(zip(train, journal, strict=True)):
        if r.episode_id != i or r.layout_seed != config["train_layout_seed"] or not r.layout_per_episode:
            raise ValueError(f"Changed training layout {i} in {folder}")
        if (
            r.task != tasks[i % len(tasks)]
            or r.task != j["task"]
            or r.success != j["success"]
            or j["episode_idx"] != i + int(memory)
        ):
            raise ValueError(f"Training journal mismatch in {folder}, episode {i}")
        if r.steps != r.controller["policy_steps"] + r.controller["intervened_steps"]:
            raise ValueError("Training step counts disagree")
    return train


def summarize(root: Path, *, memory: bool, legacy: bool = False):
    config = json.loads((root / "config.json").read_text())
    if config["train_layout_seed"] == config["eval_layout_seed"]:
        raise ValueError("Train and evaluation seeds overlap")
    source = {}
    if not legacy:
        run = read_manifest(root)
        if (
            run.run_name != root.name
            or run.git_commit != run.provenance["commit"]
            or run.provenance["dirty"] is not False
            or run.provenance["simulator"]["dirty"] is not False
        ):
            raise ValueError(f"Unidentified or modified code in {root}")
        experiment = "ark_memory" if memory else "live_imitation"
        check_config(run.config, {"experiment": experiment, **config}, ignore={"resume", "out_root", "gpu"})
        source = {
            "commit": run.git_commit,
            "runtime": run.provenance["source_sha256"],
            "simulator": run.provenance["simulator"]["source_sha256"],
        }
    train = check_training(root, config, memory=memory)
    curve = lines(root / "live_curve.jsonl")
    if not curve:
        raise ValueError("No completed probe")
    last = curve[-1]
    mode = config["update_mode"]
    n = last["train_episodes"]
    newest = last["learner_status"]
    if mode == "offline":
        complete = n == config["offline_episodes"] and newest["grad_steps"] == config["offline_train_steps"]
    else:
        complete = last["active_wall_seconds"] >= config["minutes"] * 60 or n == config["max_episodes"]
    if not legacy and (not complete or n != len(train)):
        raise ValueError(f"Run {root.name} did not complete the specified budget")
    base = None
    outcomes = []
    by_probe = []
    changes = []
    prior = (-1.0, -1, -1)

    def examine(tag, folder, summary, version):
        nonlocal base
        current, stable = probe(root / "eval_probes" / folder, config, summary, version)
        if not stable:
            if not legacy:
                raise ValueError(f"Policy changed at {root.name}:{tag}")
            changes.append(tag)
        if base is None:
            base = current
        else:
            matched_keys(base, current, same_instruction=True)
        if not legacy:
            if memory:
                check_plate_pairs(current)
            for (task, i), r in sorted(current.items()):
                cue = r.controller.get("cue_detected")
                if memory and cue is None:
                    raise ValueError("No cue detection information")
                outcomes.append(
                    {
                        "run": root.name,
                        "probe": tag,
                        "task": task,
                        "index": i,
                        "success": int(r.success),
                        "other_plate": int(r.episode_stats["carrot_on_other_plate"]) if memory else "",
                        "cue_seen": int(cue) if memory else "",
                        "policy_version": version,
                        "kv_fraction": r.controller.get("mean_kv_retained_frac"),
                    }
                )
        return current

    final = None
    for mark in curve:
        st = mark["learner_status"]
        t, k, h = mark["active_wall_seconds"], mark["train_episodes"], st["grad_steps"]
        if t <= prior[0] or k <= prior[1] or h < prior[2] or k > len(train):
            raise ValueError(f"Nonmonotone learning curve for {root.name}")
        prior = (t, k, h)
        if not st["paused"] or st["total_episodes"] != k:
            raise ValueError("Expected a paused and fully committed probe")
        if not legacy and st["successful_episodes"] != sum(r.success for r in train[:k]):
            raise ValueError("Inconsistent successful episode count")
        tag = mark["probe_tag"]
        final = examine(tag, tag + "_learned" if memory else tag, mark, st["policy_version"])
        by_probe.append(
            {
                "probe": tag,
                "active_s": round(t, 3),
                "train_n": k,
                "updates": h,
                "policy_version": st["policy_version"],
                "successes": mark["eval_ok"],
                "total": mark["eval_total"],
            }
        )
    interventions = sum(r.controller["intervened_steps"] for r in train[:n])
    total = sum(r.steps for r in train[:n])
    result = {
        "name": root.name,
        "complete": complete,
        "training_rows_after_last_probe": len(train) - n,
        "condition": config.get("probe", "none"),
        "update_mode": mode,
        "arm": config.get("policy_type", "markov"),
        "assisted_training_successes": sum(r.success for r in train[:n]),
        "training_steps": total,
        "planner_steps": interventions,
        "probe_count": len(curve),
        "last": by_probe[-1],
        "changed_version": changes,
    }
    if not legacy:
        result.update(
            provenance=source,
            curve=by_probe,
            tasks=config["tasks"],
            eval_episodes=config["eval_episodes"],
            training_sha256=file_digest(root / "train_episodes.jsonl"),
            triggers=dict(Counter(t for r in train for t in r.controller.get("trigger_reasons", []))),
            training_seed=config["train_layout_seed"],
            eval_seed=config["eval_layout_seed"],
            seed=config["seed"],
        )
    causal = root / "causal_rerouting.json"
    if causal.exists() or (not legacy and root.name == "p1_cue_ark_15pct"):
        details = json.loads(causal.read_text())
        if not legacy and set(details) != set(OVERRIDES):
            raise ValueError("Missing causal memory controls")
        for variant, score in details.items():
            if not legacy and (
                score["grad_steps"] != newest["grad_steps"]
                or score["policy_version"] != newest["policy_version"]
                or score["eval_seed"] != config["seed"]
            ):
                raise ValueError("Weights or seed changed between rerouting probes")
            examine("final_" + variant, "final_" + variant, score, newest["policy_version"])
    return result, outcomes, final


def export(root: Path, out: Path, *, legacy=False):
    reports = []
    evaluations = []
    training = []
    for experiment, names in (("live", LIVE), ("ark", CUE)):
        memory = experiment == "ark"
        folder = root / (("ark_memory_runs" if memory else "live_imitation_runs") if legacy else experiment)
        dirs = (
            sorted(p.parent for p in folder.glob("*/live_curve.jsonl")) if legacy else [folder / name for name in names]
        )
        if not dirs:
            raise ValueError(f"Missing runs in {folder}")
        reference = {}
        for d in dirs:
            result, rows, final = summarize(d, memory=memory, legacy=legacy)
            reports.append(result)
            evaluations.extend(rows)
            if not legacy:
                for r in load_episodes(
                    d / ("offline_demos" if result["update_mode"] == "offline" else "train_rollouts")
                ):
                    training.append(
                        dict(
                            run=d.name,
                            task=r.task,
                            index=r.episode_id,
                            success=int(r.success),
                            steps=r.steps,
                            interventions=r.controller["intervened_steps"],
                        )
                    )
                group = tuple(sorted(final))
                matched_keys(reference.setdefault(group, final), final, same_instruction=True)
            print(
                d.name,
                result["last"]["successes"],
                "/",
                result["last"]["total"],
                "changes",
                len(result["changed_version"]),
            )
    out.mkdir(parents=True, exist_ok=True)
    if not legacy:
        for file, rows in (("evaluation.csv", evaluations), ("training.csv", training)):
            with (out / file).open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    target = out / ("historical.json" if legacy else "runs.json")
    target.write_text(json.dumps(reports, indent=2, sort_keys=True, allow_nan=False) + "\n")
    if not legacy:
        (out / "comparisons.json").write_text(
            json.dumps(compact_analysis(out), indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


def compact_analysis(folder: Path):
    """Reconstruct final paired contrasts and reject assisted or mixed-version denominators."""
    records = json.loads((folder / "runs.json").read_text())
    if Counter(r["name"] for r in records) != Counter(LIVE + CUE):
        raise ValueError("Missing or repeated training arm")
    training = defaultdict(list)
    with (folder / "training.csv").open() as f:
        for r in csv.DictReader(f):
            if r["success"] not in ("0", "1") or not 0 <= int(r["interventions"]) <= int(r["steps"]):
                raise ValueError("Incorrect assisted rollout")
            training[r["run"]].append(r)
    if set(training) != set(LIVE + CUE):
        raise ValueError("Incomplete training logs")
    probes = defaultdict(dict)
    with (folder / "evaluation.csv").open() as f:
        for r in csv.DictReader(f):
            key = r["task"], int(r["index"])
            cell = probes[r["run"], r["probe"]]
            if key in cell or r["success"] not in ("0", "1"):
                raise ValueError("Invalid or repeated autonomous trial")
            cell[key] = r
    final = {}
    report = {}
    for record in records:
        name = record["name"]
        train = training[name]
        curve = record["curve"]
        last = record["last"]
        if (
            not record["complete"]
            or record["changed_version"]
            or record["training_seed"] == record["eval_seed"]
            or curve[-1] != last
            or record["probe_count"] != len(curve)
            or len(train) != last["train_n"]
            or [int(t["index"]) for t in train] != list(range(len(train)))
            or any(r["task"] != record["tasks"][i % len(record["tasks"])] for i, r in enumerate(train))
            or sum(int(t["success"]) for t in train) != record["assisted_training_successes"]
            or sum(int(t["steps"]) for t in train) != record["training_steps"]
            or sum(int(t["interventions"]) for t in train) != record["planner_steps"]
        ):
            raise ValueError(f"Incorrect training record for {name}")
        keys = {(task, i) for task in record["tasks"] for i in range(record["eval_episodes"])}
        extra = (
            [{"probe": f"final_{x}", "policy_version": last["policy_version"]} for x in OVERRIDES]
            if name == CUE[1]
            else []
        )
        for point in [*curve, *extra]:
            cell = probes.pop((name, point["probe"]), {})
            if cell.keys() != keys or any(int(x["policy_version"]) != point["policy_version"] for x in cell.values()):
                raise ValueError(f"Changed evaluation keys or policy version for {name}")
            scores = {k: int(t["success"]) for k, t in cell.items()}
            if "total" in point and (sum(scores.values()) != point["successes"] or len(cell) != point["total"]):
                raise ValueError("Published autonomous counts disagree")
            if point["probe"] == last["probe"] or "total" not in point:
                label = name if "total" in point else point["probe"]
                final[label] = scores
                report[label] = dict(n=len(cell), success=sum(scores.values()))
                if name in CUE:
                    report[label].update(
                        other_plate=sum(int(x["other_plate"]) for x in cell.values()),
                        cue_seen=sum(int(x["cue_seen"]) for x in cell.values()),
                        **plate_outcomes(cell),
                    )
    if probes:
        raise ValueError("Unexpected evaluation probes")
    for base, names in (
        (LIVE[0], LIVE[2:]),
        (CUE[0], CUE[1:]),
        ("final_learned", ["final_" + x for x in OVERRIDES[1:]]),
    ):
        for name in names:
            c = compare_arms(final[name], final[base], unit_mode="index")
            report[name]["paired"] = dict(
                reference=base,
                units=c.n_units,
                diff_pp=round(c.diff * 100, 5),
                ci_pp=[round(c.ci_low * 100, 5), round(c.ci_high * 100, 5)],
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("learning_results"))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--legacy", action="store_true", help="Report old curves and version changes separately")
    args = parser.parse_args()
    if args.check:
        if args.root or args.legacy:
            parser.error("--check uses only the compact fresh results")
        if compact_analysis(args.out) != json.loads((args.out / "comparisons.json").read_text()):
            raise SystemExit("Stale controller comparisons")
        print("Verified all eight learner histories and final intervention comparisons.")
    elif args.root:
        export(args.root, args.out, legacy=args.legacy)
    else:
        parser.error("Provide a snapshot or --check")


if __name__ == "__main__":
    main()
