"""Verify raw runs and release only the paired outcomes and routing inputs needed for scoring."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from vpvla.analysis import Run
from vpvla.controllers.selector import TwoModelASM
from vpvla.controllers.support import geometric_choice
from vpvla.provenance import check_config, file_digest
from vpvla.scenes import instruction_for
from vpvla.schema import EpisodeRecord, matched_keys

from . import first_look
from .prepare import SEED, build_selector, configs
from .score import CELLS, OnlineTrial, Trial, score, summarize


def paired(guard: TwoModelASM, planner: Run, policy: Run, label: str) -> list[Trial]:
    """Check the compact representation against the exact implementation used in the robot loop."""
    if guard.support is None:
        raise ValueError("Expected a support-aware selector")
    asm = TwoModelASM(guard.planner, guard.vla)
    trials = []
    for k in matched_keys(planner.by_key, policy.by_key, same_instruction=True):
        p, v = planner.by_key[k], policy.by_key[k]
        data = p.controller
        a = asm.decide(data, p.task)
        g = guard.decide(data, p.task, instruction=p.instruction)
        support = guard.support.match(p.instruction, data)
        row = Trial(
            label,
            p.task,
            p.episode_id,
            int(p.success),
            int(v.success),
            int(data.get("vlm_plan_feasible", False)),
            int((data.get("plans") or [{}])[0].get("success", False)),
            float(data.get("features", {}).get("place_valid_depth_frac") or 0.0),
            a.get("p_planner", 0.0),
            a.get("p_vla", 0.0),
            support,
            p.instruction,
        )
        for rule, choice in (("A", a["choice"]), ("F", geometric_choice(data)), ("G", g["choice"])):
            if row.uses_planner(rule) != (choice == "planner"):
                raise ValueError(f"{label} {k} compact replay disagrees with deployed {rule}")
        trials.append(row)
    return trials


def _segments(record: EpisodeRecord, mode: str) -> int:
    data = record.controller
    segments = data["policy_segments"]
    steps = (data.get("vlm_plan") or {}).get("steps", [])
    for segment in segments:
        idx = segment["step_idx"]
        expected = record.instruction
        if mode == "atomic" and idx < len(steps):
            step = steps[idx]
            expected = f"put the {step['object']} on the {step['target']}"
        if segment["instruction"] != expected or segment["steps"] < 1:
            raise ValueError(f"Unverified {mode} prompt for {record.episode_key}")
    if segments and steps and not data["policy_data"].get("handoff_used"):
        raise ValueError(f"Lost policy handoff in {record.episode_key}")
    return len(segments)


def online_rows(guarded: Run, episode: Run, atomic: Run, planner: Run) -> list[OnlineTrial]:
    keys = matched_keys(guarded.by_key, episode.by_key, same_instruction=True)
    matched_keys(guarded.by_key, atomic.by_key, same_instruction=True)
    matched_keys(guarded.by_key, {k: planner.by_key[k] for k in keys}, same_instruction=True)
    rows = []
    for k in keys:
        g, e, a = guarded.by_key[k], episode.by_key[k], atomic.by_key[k]
        if g.controller["policy_data"].get("handoff_used") or g.controller["escalated"]:
            raise ValueError("Frame-zero guard must commit without handoff or escalation")
        choice = g.controller["selector"]["choice"]
        if choice not in ("planner", "vla"):
            raise ValueError("Missing online selector choice")
        rows.append(
            OnlineTrial(
                *k,
                int(g.success),
                int(choice == "planner"),
                int(e.success),
                int(a.success),
                _segments(e, "episode"),
                _segments(a, "atomic"),
            )
        )
    return rows


def _csv(path: Path, rows: list) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[field.name for field in fields(rows[0])], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(x) for x in rows)


def _json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def archive(base: Path, tasks: Path) -> dict:
    """Development-only analyses, kept separate from the iid27 family."""
    runs = base / "paper_runs"
    final = base / "paper_runs_final"
    guard = build_selector(runs, tasks)
    out = {}
    for name, planner, policy in (
        ("t1_clean", runs / "vlmplan_iid16_none", "vlapl_iid16"),
        ("t1_harsh", runs / "g1_vlmplan_t1_harsh", "vlapl_iid16"),
        ("t1_miss", runs / "g1_vlmplan_t1_miss", "vlapl_iid16"),
        ("t3_clean", runs / "vlmplan_harder_iid17_none", "vlapl_harder_iid17"),
        ("t3_harsh", runs / "g1_vlmplan_t3_harsh", "vlapl_harder_iid17"),
        ("t5_clean", runs / "vlmplan_novel_iid18_none", "vlapl_novel_iid18"),
        ("t5_harsh", final / "ablation_vlmplan_t5_harsh", "vlapl_novel_iid18"),
        ("t5_miss", final / "ablation_vlmplan_t5_miss", "vlapl_novel_iid18"),
    ):
        rows = paired(guard, Run.load(planner), Run.load(runs / policy), name)
        out[name] = summarize(rows, clustered=not name.startswith("t5"))
    for depth in ("harsh", "miss"):
        records = Run.load(final / f"ablation_per_subtask_t5_{depth}").records
        calls = [r for r in records if r.controller.get("policy_data")]
        out[f"t5_{depth}"]["legacy_handoff"] = {
            "policy_used": len(calls),
            "last_handoff_false": sum(not r.controller["policy_data"]["handoff_used"] for r in calls),
        }
    return out


def verified_runs(root: Path) -> tuple[dict[str, Run], dict[str, Any]]:
    """Require the fixed evaluation protocol, matching source and matched model fingerprints."""
    expected = configs(Path("ckpt"), Path("guarded"), Path("rich"))
    loaded = {}
    hashes = {}
    common = {}
    for cfg in expected:
        run = Run.load(root / cfg.name)
        manifest = run.manifest
        if not manifest or manifest.run_name != cfg.name or not manifest.provenance:
            raise ValueError(f"Missing provenance for {cfg.name}")
        meta = manifest.provenance
        if meta["dirty"] or meta["simulator"]["dirty"] or meta["commit"] != manifest.git_commit:
            raise ValueError(f"Unpinned checkout in {cfg.name}")
        if any(r.layout_seed != SEED or not r.layout_per_episode or r.layout_truth is None for r in run.records):
            raise ValueError(f"Expected measured iid{SEED} layouts in {cfg.name}")
        data = manifest.config
        inputs = meta["inputs"]
        if cfg.needs_policy_server():
            cfg.policy.ckpt_path = data["policy"]["ckpt_path"]
            if not cfg.policy.ckpt_path or not {"checkpoint", "dataset_statistics.json", "config.yaml"} <= inputs.keys():
                raise ValueError(f"Unknown policy inputs in {cfg.name}")
        if cfg.controller == "selector":
            cfg.selector_path = data["selector_path"]
            if (
                cfg.per_subtask_routing
                and inputs["selector"]["sha256"] != "082758be7c847ae883ed0f9af84e855bdd672e57247cc8b69e0acaa34e23e3b5"
            ):
                raise ValueError("Wrong per-move selector")
            if not cfg.per_subtask_routing and inputs["selector"]["sha256"] != file_digest(root / "models/guarded.json"):
                raise ValueError("Wrong support selector")
        check_config(cfg.to_dict(), data, ignore=set())
        identities = {"runtime": meta["source_sha256"], "simulator": meta["simulator"]["source_sha256"]}
        for key, item in inputs.items():
            if key == "selector":
                key = "rich" if cfg.per_subtask_routing else "guarded"
            identities[key] = item["sha256"]
        for key, value in identities.items():
            if value != common.setdefault(key, value):
                raise ValueError(f"{key} changed across study")
        loaded[cfg.name] = run
        hashes[cfg.name] = {
            "git_commit": manifest.git_commit,
            "manifest": file_digest(run.path / "run.json"),
            "episodes": file_digest(run.path / "episodes.jsonl"),
            "n": len(run.records),
        }
    canonical, words = (loaded[s + "_vla"].by_key for s in ("t1", "t2"))
    for task, i in matched_keys(canonical, words):
        original = canonical[task, i].instruction
        alternate = words[task, i].instruction
        if not original or alternate == original or alternate != instruction_for("synonyms", task):
            raise ValueError(f"Unexpected wording intervention on {(task, i)}")
    return loaded, {"sha256": common, "runs": hashes}


def export(root: Path, out: Path) -> dict:
    runs, metadata = verified_runs(root)
    guard = TwoModelASM.load(root / "models/guarded.json")
    rows = []
    observations = []
    for cell in CELLS:
        suite, depth = cell.split("_")
        planner = runs[f"{suite}_plan_{depth}"]
        group = paired(guard, planner, runs[f"{suite}_vla"], cell)
        observations.extend(first_look.capture(r, planner.by_key[r.key].controller) for r in group)
        rows.extend(group)
    online = online_rows(runs["t5_guarded"], runs["t5_prompt_episode"], runs["t5_prompt_atomic"], runs["t5_plan_harsh"])
    report = score(rows, online)
    out.mkdir(parents=True, exist_ok=True)
    _csv(out / "paired.csv", rows)
    _csv(out / "first_look.csv", observations)
    shutil.copyfile(root / "models/guarded.json", out / "guarded.json")
    _csv(out / "online.csv", online)
    _json(out / "summary.json", report)
    metadata["exports"] = {f: file_digest(out / f) for f in first_look.FILES}
    _json(out / "provenance.json", metadata)
    first_look.verify(out, rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    if args.archive:
        tasks = args.runs / "marriage/data/planner_demos_reworded/meta/tasks.jsonl"
        report = archive(args.runs, tasks)
        args.out.mkdir(parents=True, exist_ok=True)
        _json(args.out / "development.json", report)
    else:
        report = export(args.runs, args.out)
        print(json.dumps(report["primary"], indent=2))
        print(json.dumps(report["online"], indent=2))


if __name__ == "__main__":
    main()
