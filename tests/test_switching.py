"""Matched switch diagnostics and CPU-only release checks."""

import csv
import gzip
from dataclasses import replace
from itertools import permutations, product
from statistics import mean

import pytest

from experiments.paper.replay import DATA, FIELDS, load_records
from experiments.transfer.switching import Switch, contrast, describe


def test_expected_shuffle_matches_enumeration_in_unequal_tasks():
    a = [Switch("a", 0, 0, 1, False, 0.2, 0.8), Switch("a", 1, 1, 0, False, 0.5, 0.5)]
    b = [
        Switch("b", 0, 0, 1, True, 0.0, 0.0),
        Switch("b", 1, 1, 0, False, 0.1, 0.9),
        Switch("b", 2, 1, 0, False, 0.9, 0.1),
    ]
    report = describe(a + b)
    effects = [r.policy - r.planner for r in a + b]
    shuffles = product(*(permutations([r.to_policy for r in group]) for group in (a, b)))
    gains = [100 * mean(s * d for s, d in zip(i + j, effects, strict=True)) for i, j in shuffles]
    assert report["shuffled_pp"] == round(mean(gains), 3)
    assert report["within_task_pp"] == round(report["gain_pp"] - mean(gains), 3)
    assert report["gated"] == 1 and report["score_selected_policy"] == 2
    assert report["policy_estimate_pct"] == 85
    assert report["rescues"] == 2 and report["losses"] == 1


def test_paired_value_holds_rgb_outcome_fixed():
    harsh = [Switch("a", 0, 1, 0, False, 0.1, 0.9), Switch("b", 0, 0, 1, False, 0.2, 0.9)]
    miss = [replace(harsh[0], planner=0), harsh[1]]
    assert contrast(harsh, miss[::-1])["diff_pp"] == 50
    assert contrast(harsh, miss)["leave_one_task_out_pp"] == [0, 100]
    with pytest.raises(ValueError, match="Nonmatching"):
        contrast(harsh, [replace(miss[0], policy=1), miss[1]])
    with pytest.raises(ValueError, match="distinct"):
        contrast(harsh, miss[:1])
    with pytest.raises(ValueError, match="repeated"):
        describe(harsh + harsh)


def test_compact_release_rejects_corrupted_shared_trial(tmp_path):
    rows = load_records(DATA / "trials.csv.gz")
    assert len(rows) == 5120
    assert sum(r["split"] == "train" and r["gate"] == "0" for r in rows) == 1845
    rows[0]["policy"] = str(1 - int(rows[0]["policy"]))
    path = tmp_path / "test.csv.gz"
    with gzip.open(path, "wt") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Inconsistent RGB"):
        load_records(path)
