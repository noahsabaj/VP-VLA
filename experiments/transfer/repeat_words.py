"""An unchanged-instruction repeat control for differences caused by rewording."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.common import load_verified, read_csv, write_csv, write_json
from vpvla.analysis import cluster_bootstrap_interval
from vpvla.provenance import check_identity, file_digest
from vpvla.scenes import instruction_for, suite_tasks
from vpvla.schema import matched_keys

from .prepare import COUNT, SEED, configs
from .score import Trial, word_pairs

REFERENCE = Path(__file__).resolve().parents[2] / "paper/data/transfer"
OUT = Path(__file__).with_name("diagnostics") / "rewording"
NAMES = ("standard", "synonym", "standard_repeat", "synonym_repeat")
ORIGINALS = {"standard": ("t1_vla", "t1_clean"), "synonym": ("t2_vla", "t2_clean")}
# The released sources.json was written before exports recorded the digest of trials.csv.
RELEASED_TRIALS = "b2bd529c0f7c58c9e52a07b6ccd27dfe1b64a17a95a6a3e2138d5ce8cd76fc54"


def disagreements(a, b, c, d):
    """A, B, repeated A, repeated B. The contrast averages both pairings of the replicates."""
    if any(x not in (0, 1) for x in (a, b, c, d)):
        raise ValueError("Nonbinary outcome")
    cross = ((a - b) ** 2 + (a - d) ** 2 + (c - b) ** 2 + (c - d) ** 2) / 4
    unchanged = ((a - c) ** 2 + (b - d) ** 2) / 2
    return cross, unchanged, cross - unchanged


def extract(snapshot: Path):
    expected = {c.name: c for c in configs(Path(), Path(), Path())}
    runs = []
    audit = {}
    for folder in ("transfer", "repeat_words"):
        for label in ("t1_vla", "t2_vla"):
            run = load_verified(snapshot / folder / label, expected[label], seed=SEED)
            stamp = run.manifest
            p = stamp.provenance
            if runs:
                check_identity(runs[0].manifest.provenance, p)
                if stamp.git_commit != runs[0].manifest.git_commit:
                    raise ValueError("Mixed code revisions")
            audit[NAMES[len(runs)]] = dict(
                commit=stamp.git_commit,
                manifest=file_digest(run.path / "run.json"),
                episodes=file_digest(run.path / "episodes.jsonl"),
                source=p["source_sha256"],
                checkpoint=p["inputs"]["checkpoint"]["sha256"],
            )
            runs.append(run)
    for left, right, same in ((0, 1, False), (0, 2, True), (1, 3, True)):
        matched_keys(runs[left].by_key, runs[right].by_key, same_instruction=same)
    rows = []
    for task, i in sorted(runs[0].by_key):
        a, b, c, d = (r.by_key[task, i] for r in runs)
        if a.instruction == b.instruction or b.instruction != instruction_for("synonyms", task):
            raise ValueError("Wrong rewording")
        rows.append(dict(task=task, index=i, **dict(zip(NAMES, [int(r.success) for r in (a, b, c, d)], strict=True))))
    return rows, audit


def paired_summary(cells):
    if not cells:
        raise ValueError("No repeated trials")
    outcomes = [{key: v[i] for key, v in cells.items()} for i in range(4)]
    cross, same, delta = np.array([disagreements(*v) for v in cells.values()]).T
    lo, hi = cluster_bootstrap_interval(delta, np.array([i for _, i in cells]), draws=10000, seed=0)
    direction = np.array([(b - a) * (d - c) for a, b, c, d in cells.values()])
    return dict(
        n=len(cells),
        successes=dict(zip(NAMES, [sum(r.values()) for r in outcomes], strict=True)),
        same_switch=int((direction > 0).sum()),
        reversed=int((direction < 0).sum()),
        original=word_pairs(*outcomes[:2]),
        repeated=word_pairs(*outcomes[2:]),
        unchanged_pct=round(100 * float(same.mean()), 4),
        cross_pct=round(100 * float(cross.mean()), 4),
        excess_pp=round(100 * float(delta.mean()), 4),
        ci_pp=[round(100 * x, 4) for x in (lo, hi)],
    )


def score(rows):
    cells = {}
    for row in rows:
        k = row["task"], int(row["index"])
        if k in cells:
            raise ValueError("Duplicate layout")
        cells[k] = tuple(int(row[name]) for name in NAMES)
    tasks = suite_tasks("simpler")
    if cells.keys() != {(t, i) for t in tasks for i in range(COUNT)}:
        raise ValueError("Incomplete rewording control")
    return {
        "overall": paired_summary(cells),
        "tasks": {t: paired_summary({k: v for k, v in cells.items() if k[0] == t}) for t in tasks},
    }


def verify_sources(folder: Path, rows: list[dict]):
    """Tie the table to its digest, and the two original runs to the released transfer outcomes."""
    audit = json.loads((folder / "sources.json").read_text())
    if file_digest(folder / "trials.csv") != audit.get("trials", RELEASED_TRIALS):
        raise SystemExit("Wording trials differ from their recorded digest")
    released = json.loads((REFERENCE / "provenance.json").read_text())["runs"]
    paired = read_csv(REFERENCE / "paired.csv", Trial)
    for name, (run, condition) in ORIGINALS.items():
        if any(audit.get(name, {}).get(k) != released[run][k] for k in ("episodes", "manifest")):
            raise SystemExit(f"The {name} source is not the released {run} run")
        if {(r["task"], int(r["index"])): int(r[name]) for r in rows} != {
            t.key: t.policy for t in paired if t.condition == condition
        }:
            raise SystemExit(f"The {name} outcomes differ from the released {run} outcomes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--snapshot", type=Path, help="Root containing transfer and repeat_words")
    group.add_argument("--check", action="store_true")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    if args.snapshot:
        rows, audit = extract(args.snapshot)
        report = score(rows)
        out.mkdir(exist_ok=True, parents=True)
        write_csv(out / "trials.csv", rows)
        digest = file_digest(out / "trials.csv")
        if digest != RELEASED_TRIALS:  # The released sources.json has no digest and must stay reproducible.
            audit["trials"] = digest
        write_json(out / "sources.json", audit)
        write_json(out / "results.json", report)
    with (out / "trials.csv").open() as f:
        rows = list(csv.DictReader(f))
    verify_sources(out, rows)
    if score(rows) != json.loads((out / "results.json").read_text()):
        raise SystemExit("Stale wording comparison")
    print("Verified all four outcomes per layout and the paired repeat-control comparison.")


if __name__ == "__main__":
    main()
