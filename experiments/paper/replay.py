"""Refit the paper's original first-frame routers and replay decisions on paired outcomes."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.transfer.switching import Switch, contrast, describe
from vpvla.analysis import Run, compare_arms
from vpvla.controllers.selector import LogisticRegression, TwoModelASM, extract_features, vlm_plan_gate
from vpvla.provenance import file_digest
from vpvla.schema import matched_keys

from .audit import compare_tree, energy_sensitivity
from .score_paper import DEFAULT_VERIFIED_JSON, T2_SETS, planned_family, routing_tests

DATA = DEFAULT_VERIFIED_JSON.parent / "routing"
PLAN = ["plan_ok", "plan_path_ratio", "grasp_valid_depth_frac", "place_valid_depth_frac"]
POLICY = ["grasp_turn_rad", "grasp_reach_m"]
FIELDS = ["split", "condition", "task", "index", "gate", *PLAN, *POLICY, "planner", "policy"]
TRAIN = (
    ("T1_clean", "vlmplan_iid11_none", "vlapl_iid11"),
    ("T1_harsh", "vlmplan_iid11_harsh", "vlapl_iid11"),
    ("T1_miss", "miss_iid11_none", "vlapl_iid11"),
    ("T3_clean", "g1_vlmplan_harder_paper_none", "vlapl_harder_paper"),
    ("T3_harsh", "vlmplan_harder_paper_harsh", "vlapl_harder_paper"),
)
TEST = (
    ("T1_clean", "vlmplan_iid16_none", "vlapl_iid16"),
    ("T1_harsh", "g1_vlmplan_t1_harsh", "vlapl_iid16"),
    ("T1_miss", "g1_vlmplan_t1_miss", "vlapl_iid16"),
    *((f"T2_{s}", f"vlmplan_words_{s}_paper_none", f"vlapl_words_{s}_paper") for s in T2_SETS),
    ("T3_clean", "vlmplan_harder_iid17_none", "vlapl_harder_iid17"),
    ("T3_harsh", "g1_vlmplan_t3_harsh", "vlapl_harder_iid17"),
    ("T5_clean", "vlmplan_novel_iid18_none", "vlapl_novel_iid18"),
    ("T5_harsh", "ablation_vlmplan_t5_harsh", "vlapl_novel_iid18"),
    ("T5_miss", "ablation_vlmplan_t5_miss", "vlapl_novel_iid18"),
)


def export(snapshot: Path, out: Path) -> None:
    """Include only six pre-motion inputs, gate, trial keys and two outcomes."""
    out.mkdir(parents=True, exist_ok=True)
    base, final = snapshot / "paper_runs", snapshot / "paper_runs_final"
    files = {}
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(FIELDS)
    for split, partitions in (("train", TRAIN), ("test", TEST)):
        reference = {}
        for condition, pl, vl in partitions:
            a = (final if pl.startswith("ablation_") else base) / pl
            b = base / vl
            for folder in (a, b):
                files[folder.name] = file_digest(folder / "episodes.jsonl")
            planner, policy = Run.load(a), Run.load(b)
            if not all(r.layout_truth for r in planner.records):
                raise ValueError(f"Missing planner geometry in {pl}")
            matched_keys(reference.setdefault(vl, planner.by_key), planner.by_key, same_instruction=True)
            for task, idx in matched_keys(planner.by_key, policy.by_key, same_instruction=True):
                p, v = planner.by_key[task, idx], policy.by_key[task, idx]
                gate = int(vlm_plan_gate(p.controller) is not None)
                x = extract_features(p.controller, PLAN + POLICY)
                writer.writerow([split, condition, task, idx, gate, *x, int(p.success), int(v.success)])
    (out / "trials.csv.gz").write_bytes(gzip.compress(text.getvalue().encode(), mtime=0))
    models = {}
    for variant in ("seen", "t5"):
        asm = TwoModelASM.load(base / f"models/asm_unified_{variant}.json")
        models[variant] = {"planner": asm.planner.to_json(), "policy": asm.vla.to_json()}
    if (base / "models/asm_unified_t5.json").read_bytes() != (final / "models/asm_rich_t5.json").read_bytes():
        raise ValueError("The two historical unseen-task selectors differ")
    info = {"models": models, "sources": files, "trials_sha256": file_digest(out / "trials.csv.gz")}
    (out / "inputs.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")


def load_records(path: Path):
    with gzip.open(path, "rt", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("Unexpected input columns")
        rows = list(reader)
    keys = set()
    reused = {}
    for r in rows:
        key = r["split"], r["condition"], r["task"], int(r["index"])
        if key in keys or r["split"] not in ("train", "test"):
            raise ValueError(f"Invalid or duplicate row {key}")
        keys.add(key)
        if any(r[k] not in ("0", "1") for k in ("gate", "planner", "policy")):
            raise ValueError(f"Invalid labels in {key}")
        if not np.isfinite(np.array([r[f] for f in PLAN + POLICY], dtype=float)).all():
            raise ValueError(f"Invalid features in {key}")
        # The same RGB trial is used across the depth interventions.
        group = r["condition"] if r["condition"].startswith("T2_") else r["condition"][:2]
        layout = (r["split"], group, r["task"], int(r["index"]))
        if reused.setdefault(layout, r["policy"]) != r["policy"]:
            raise ValueError(f"Inconsistent RGB-only outcome at {layout}")
    if {r["condition"] for r in rows if r["split"] == "test"} != {k for k, _, _ in TEST}:
        raise ValueError("Missing evaluation conditions")
    return rows


def design(rows, names, tasks):
    if tasks and any(r["task"] not in tasks for r in rows):
        raise ValueError("Missing task intercept")
    return np.array([[*(float(r[f]) for f in names), *(float(r["task"] == t) for t in tasks)] for r in rows])


def refit(rows, reference) -> dict:
    train = [r for r in rows if r["split"] == "train" and r["gate"] == "0"]
    if len(train) != 1845 or {r["condition"] for r in train} != {k for k, _, _ in TRAIN}:
        raise ValueError("Changed training sample")
    result = {}
    for variant in ("seen", "t5"):
        tasks = sorted({r["task"] for r in train}) if variant == "seen" else []
        for arm, names in (("planner", PLAN), ("policy", POLICY)):
            labels = np.array([int(r[arm]) for r in train])
            model = LogisticRegression().fit(design(train, names, tasks), labels)
            expected = reference[variant][arm]
            if expected["features"] != names or expected["tasks"] != tasks:
                raise ValueError(f"Wrong model inputs in {variant} {arm}")
            for attr in ("mean", "std", "b", "w"):
                np.testing.assert_allclose(getattr(model, attr), expected[attr], atol=1e-10, rtol=0)
            result[variant, arm] = model, names, tasks
    return result


def paired(rows, decisions, arm, novel):
    keys = [(r["task"], int(r["index"])) for r in rows]
    a = dict(zip(keys, map(int, decisions), strict=True))
    b = dict(zip(keys, (int(r[arm]) for r in rows), strict=True))
    c = compare_arms(a, b, unit_mode="episode" if novel else "index")
    return {
        "episodes": c.n_episodes,
        "units": c.n_units,
        "diff_pp": round(c.diff * 100, 3),
        "rescues": sum(a[k] > b[k] for k in a),
        "losses": sum(a[k] < b[k] for k in a),
        "ci_pp": [round(c.ci_low * 100, 3), round(c.ci_high * 100, 3)],
        "p": c.p_value,
    }


def evaluate(folder: Path) -> dict:
    info = json.loads((folder / "inputs.json").read_text())
    path = folder / "trials.csv.gz"
    if file_digest(path) != info["trials_sha256"]:
        raise ValueError("Trial checksum mismatch")
    rows = load_records(path)
    models = refit(rows, info["models"])
    ledger = json.loads(DEFAULT_VERIFIED_JSON.read_text())
    references = ledger["pending_gap1"]["cells"]
    extra = ledger["final_tests"]["offline"]
    test = defaultdict(list)
    for row in rows:
        if row["split"] == "test":
            test[row["condition"]].append(row)
            if row["condition"].startswith("T2_"):
                test["T2"].append(row)
    diagnostics = {}
    switches = {}
    comparisons = {}
    scored = {}
    for name, cell in test.items():
        novel = name.startswith("T5")
        variant = "t5" if novel else "seen"
        estimates = {}
        for arm in ("planner", "policy"):
            model, features, tasks = models[variant, arm]
            estimates[arm] = model.prob(design(cell, features, tasks))
        p, v = estimates["planner"], estimates["policy"]
        gate = np.array([r["gate"] == "1" for r in cell])
        plan, act = (np.array([int(r[k]) for r in cell]) for k in ("planner", "policy"))
        use = (p >= v) & ~gate
        routed = np.where(use, plan, act)

        def pct(x):
            return round(float(np.mean(x)) * 100, 1)

        is_extra = name not in references
        actual = {
            "n": len(cell),
            "vlmplan_pct": pct(plan),
            "vlapl_pct": pct(act),
            "unified_asm_pct" if is_extra else "married_asm_pct": pct(routed),
            "oracle_pct": pct(np.maximum(plan, act)),
            "unified_planner_share_pct" if is_extra else "planner_share_pct": pct(use),
        }
        compare_tree((extra if is_extra else references)[name], actual, name)
        if not name.startswith("T2_"):
            switches[name] = [
                Switch(
                    r["task"] if name != "T2" else r["task"] + "/" + r["condition"],
                    int(r["index"]),
                    int(plan[i]),
                    int(act[i]),
                    bool(gate[i]),
                    float(p[i]),
                    float(v[i]),
                )
                for i, r in enumerate(cell)
            ]
            diagnostics[name] = describe(switches[name])
        if not name.startswith("T2"):
            keys = [(r["task"], int(r["index"])) for r in cell]
            scored[name] = {
                "outcomes": {
                    a: dict(zip(keys, map(int, y), strict=True))
                    for a, y in (("planner", plan), ("policy", act), ("asm", routed))
                }
            }
            comparisons[name] = {a: paired(cell, routed, a, novel) for a in ("planner", "policy")}
    compare_tree(json.loads(DEFAULT_VERIFIED_JSON.with_name("standalone_comparisons.json").read_text()), comparisons)
    planned, secondary = routing_tests(scored)
    energy = energy_sensitivity(DEFAULT_VERIFIED_JSON.with_name("energy.csv"))
    compare_tree(ledger["pending_gap1"]["tests"], planned_family(planned, energy["original"]["tests"]))
    for k, row in secondary.items():
        compare_tree(ledger["pending_gap1"]["secondary"][k], row, k)
    diagnostics["T5_miss_minus_harsh"] = contrast(switches["T5_harsh"], switches["T5_miss"])
    return diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Regenerate inputs and report from an immutable snapshot")
    parser.add_argument("--folder", type=Path, default=DATA)
    args = parser.parse_args()
    if args.snapshot:
        export(args.snapshot, args.folder)
    result = evaluate(args.folder)
    path = args.folder / "diagnostics.json"
    if args.snapshot:
        path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    compare_tree(json.loads(path.read_text()), result)
    print("Refit four success predictors and reproduced 13 cells, U1-U4 and the grouped U3 sensitivity check.")


if __name__ == "__main__":
    main()
