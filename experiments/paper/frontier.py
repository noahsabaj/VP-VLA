"""Recover the archived feature selection and the energy-penalized routing sweep on the original stack."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from vpvla.analysis import Run, offline_asm_eval, offline_energy_pareto
from vpvla.controllers.selector import (
    PLANNER_FEATURES,
    RICH_PLANNER_CANDIDATES,
    TwoModelASM,
    _layout_groups,
    cv_logloss,
    vlm_plan_gate,
)
from vpvla.schema import matched_keys

from .replay import TRAIN
from .score_paper import DEFAULT_VERIFIED_JSON

WEIGHTS = (0.0, 0.005, 0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15)
TESTS = ("T1_clean", "T1_harsh", "T1_harsh_x2", "T1_miss")


def selection(base: Path, final: Path):
    pool = []
    for _, a, b in TRAIN:
        plan, policy = Run.load(base / a), Run.load(base / b)
        matched_keys(plan.by_key, policy.by_key, same_instruction=True)
        pool.extend(r for r in plan.records if vlm_plan_gate(r.controller) is None)
    if len(pool) != 1845:
        raise ValueError("Unexpected number of training rows")
    tasks = np.asarray([r.task for r in pool])
    groups = _layout_groups(pool)
    observations = [r.controller for r in pool]
    labels = np.array([float(r.success) for r in pool])
    features = [
        PLANNER_FEATURES,
        [*PLANNER_FEATURES, "grasp_sam3_score", "place_sam3_score"],
        *RICH_PLANNER_CANDIDATES[1:],
    ]
    report = {"groups": len(set(groups)), "rows": len(pool), "features": features}
    for variant in ("seen", "t5"):
        cols = sorted(set(tasks.tolist())) if variant == "seen" else []
        loss = [cv_logloss(observations, tasks, labels, f, groups, task_columns=cols) for f in features]
        winners = {}
        for kind, choices in (("unified", range(3)), ("rich", range(2, len(features)))):
            best = min(choices, key=lambda i: loss[i])
            model = TwoModelASM.load(final / f"models/asm_{kind}_{variant}.json")
            if model.planner.features != features[best] or model.planner.tasks != cols:
                raise ValueError(f"New CV choice differs from {kind} {variant}: {loss}")
            winners[kind] = best
        report[variant] = {"mean_log_loss": [round(s, 8) for s in loss], "selected_index": winners}
    return report


def export(snapshot: Path, out: Path):
    base, final = snapshot / "paper_runs", snapshot / "paper_runs_final"
    cv = selection(base, final)
    model = TwoModelASM.load(final / "models/asm_rich_seen.json")
    policy = Run.load(base / "vlapl_iid16")
    rows = []
    for condition, folder in zip(
        TESTS,
        (
            base / "vlmplan_iid16_none",
            base / "g1_vlmplan_t1_harsh",
            final / "ablation_vlmplan_t1_harsh_x2",
            base / "g1_vlmplan_t1_miss",
        ),
        strict=True,
    ):
        planner = Run.load(folder)
        baseline = offline_asm_eval(planner, policy, model)
        records = []
        for k in matched_keys(planner.by_key, policy.by_key, same_instruction=True):
            r = planner.by_key[k]
            pred = model.decide(r.controller, r.task)
            records.append(
                (
                    condition,
                    *k,
                    int(r.success),
                    int(policy.by_key[k].success),
                    int("p_planner" not in pred),
                    pred.get("p_planner", 0.0),
                    pred.get("p_vla", 0.0),
                )
            )
            if baseline["choices"][k] != pred["choice"]:
                raise ValueError("Inconsistent base routing decision")
        # Verify all historical cost weights against the deployed selector.
        expected = offline_energy_pareto(planner, policy, model, lambdas=WEIGHTS)
        for row in expected:
            active = [not t[5] and t[6] - row["lambda"] * 0.58 >= t[7] - row["lambda"] * 9.5 for t in records]
            if (
                np.mean(active) != row["planner_share"]
                or np.mean([t[3] if p else t[4] for p, t in zip(active, records, strict=True)]) != row["asm_rate"]
            ):
                raise ValueError("Inconsistent energy-weighted replay")
        rows.extend(records)
    out.mkdir(parents=True, exist_ok=True)
    (out / "selection.json").write_text(json.dumps(cv, indent=2, sort_keys=True) + "\n")
    with (out / "predictions.csv").open("w", newline="") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(["condition", "task", "index", "planner", "policy", "gated", "p_planner", "p_policy"])
        w.writerows(rows)


def evaluate(path: Path):
    with path.open() as fh:
        raw = list(csv.DictReader(fh))
    data = DEFAULT_VERIFIED_JSON.parent
    cells = json.loads(DEFAULT_VERIFIED_JSON.read_text())["final_tests"]["offline"]
    measured = json.loads((data / "energy.json").read_text())["original"]["mean_kj"]
    references = {"historical": (0.58, 9.5), "clean_means": (measured["vlmplan_t1_clean"], measured["vlapl_t1_clean"])}
    results = []
    keys = None
    if {r["condition"] for r in raw} != set(TESTS):
        raise ValueError("Missing or extra condition")
    for condition in TESTS:
        rows = [r for r in raw if r["condition"] == condition]
        trials = {(r["task"], int(r["index"])): r["policy"] for r in rows}
        if len(trials) != 400 or len(rows) != 400 or (keys is not None and trials != keys):
            raise ValueError("Unexpected paired trials or RGB labels")
        keys = trials
        for name, (a, b) in references.items():
            curve = []
            for weight in WEIGHTS:
                use = [
                    r["gated"] == "0" and float(r["p_planner"]) - weight * a >= float(r["p_policy"]) - weight * b
                    for r in rows
                ]
                ok = sum(int(r["planner" if p else "policy"]) for p, r in zip(use, rows, strict=True))
                if not weight and round(100 * ok / len(rows), 1) != cells[condition]["rich_asm_pct"]:
                    raise ValueError("Baseline disagrees with historical ledger")
                curve.append(
                    {
                        "condition": condition,
                        "cost_model": name,
                        "weight": weight,
                        "n": len(rows),
                        "planner_picks": sum(use),
                        "successes": ok,
                        "proxy_kj": round((a * sum(use) + b * (len(rows) - sum(use))) / len(rows), 5),
                    }
                )
            for point in curve:
                point["dominated"] = int(
                    any(
                        p["proxy_kj"] <= point["proxy_kj"]
                        and p["successes"] >= point["successes"]
                        and (p["proxy_kj"] < point["proxy_kj"] or p["successes"] > point["successes"])
                        for p in curve
                    )
                )
            results.extend(curve)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, help="Regenerate from the original matched records")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("frontier"))
    args = parser.parse_args()
    if args.snapshot:
        export(args.snapshot, args.out)
    rows = evaluate(args.out / "predictions.csv")
    path = args.out / "tradeoffs.csv"
    if args.snapshot:
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    with path.open() as fh:
        if list(csv.DictReader(fh)) != [{k: str(v) for k, v in r.items()} for r in rows]:
            raise SystemExit("Cost-response sweep differs from recorded results")
    print(f"Verified {len(rows)} cost/condition settings on matched controller outcomes.")


if __name__ == "__main__":
    main()
