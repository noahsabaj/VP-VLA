"""Controller learning diagnostics should separate prediction, decision and rank."""

import csv
import json
from pathlib import Path
from statistics import median

import numpy as np
import pytest

from experiments.dynamics.report import width_table
from experiments.dynamics.run import delayed, feature_counts, load_data, metrics, trajectory, width_sweep

STUDY = Path(__file__).resolve().parents[1] / "experiments" / "dynamics" / "iid16"


def test_prediction_and_decision_metrics_are_distinct():
    result = metrics(np.array([[2, 3], [0.4, 0.4]]), np.array([[0, 1], [1, 0]]))
    assert result["route_success"] == 1  # Raw score breaks the first tie after clipping; exact ties go to planner.
    assert result["label_accuracy"] == 0.5
    assert result["clipped_mse"] == pytest.approx((1 + 0.36 + 0.16) / 4)
    assert result["mse"] > result["clipped_mse"]
    with pytest.raises(ValueError):
        metrics(np.array([1]), np.array([1]))


def test_delayed_improvement_must_be_sustained_after_fit():
    def row(t, a, train=1.0):
        return {"step": t, "test": {"label_accuracy": a}, "train": {"label_accuracy": train}}

    curve = [row(1, 0.6, 0.7), row(10, 0.6), row(100, 0.73), row(200, 0.75), row(300, 0.78)]
    assert delayed(curve)["delayed_gain"]
    assert not delayed([*curve[:-1], row(300, 0.61)])["delayed_gain"]
    assert not delayed([*curve[:-1], row(300, 0.78, 0.91)])["delayed_gain"]
    assert not delayed(curve[:-1])["delayed_gain"]
    assert delayed(curve[:1])["step_at_fit"] is None


def test_minimum_norm_fit_is_nested_and_does_not_train_on_test_outcomes():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(10, 4))
    y = rng.integers(0, 2, size=(10, 2))
    z = x * 2
    a = list(width_sweep((x, y, z, y), 4, [6, 80]))
    b = list(width_sweep((x, y, z, 1 - y), 4, [6, 80]))
    assert [f["train"] for f in a] == [f["train"] for f in b]
    assert a[2]["rank"] == 10 and a[2]["train"]["mse"] < 1e-20
    assert a[3]["train"]["mse"] > 1e-10
    with pytest.raises(ValueError, match="duplicate"):
        width_table(a + a)
    with pytest.raises(ValueError, match="nonconstant"):
        list(width_sweep((x * 0, y, z, y), 4, [80]))
    first = list(trajectory((x, y, z, y), 4, 0.01, steps=5))
    second = list(trajectory((x, y, z, 1 - y), 4, 0.01, steps=5))
    assert first[-1]["step"] == 5
    assert [r["train"] for r in first] == [r["train"] for r in second]


def test_shipped_cohort_and_sweep_tables():
    (x, _, _, _), context = load_data(STUDY / "trials.npz")
    assert np.allclose(x.mean(0), 0, atol=1e-10)
    saved = json.loads((STUDY / "cohort.json").read_text())
    assert all(saved[k] == v for k, v in context.items())
    assert context["train_n"] == 349 and context["test_n"] == 348
    for table in ("width", "width_bounded"):
        with (STUDY / (table + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2 * len(feature_counts())
        losses = {int(r["width"]): float(r["test_clipped_mse"]) for r in rows if r["alpha"] == "0.0"}
        assert set(losses) == set(feature_counts())
        assert losses[32] < losses[2792] < losses[350]
    with (STUDY / "fits.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 10 and all(r["delayed_gain"] == "False" for r in rows)
    assert median(int(r["step_at_fit"]) for r in rows) == 134
