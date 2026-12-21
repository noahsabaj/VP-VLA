"""The simulator's validity threshold has no access to the reference capture."""

import numpy as np
import pytest

from experiments.depth_audit.cleargrasp import rates, region_counts, regions


def test_unknown_reference_has_bounds_and_cannot_change_availability():
    raw = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0, 2, np.nan])
    reference = np.array([0.5, 0.5, 0.65, 0.65, 0.65, 0.65, np.nan, 0.5, 0.5, 0.5])
    mask = np.ones_like(raw, dtype=bool)
    counts = region_counts(raw, reference, mask)
    assert (counts["pixels"], counts["returned"], counts["unknown"]) == (10, 7, 1)
    assert rates([counts])["accepted"] == 1 and rates([counts])["unsupported_20mm"] == [0, 1]
    reference[6] = 0.75
    high = region_counts(raw, reference, mask)
    assert rates([high])["unsupported_20mm"] == [1, 1]
    reference[6] = 0.5
    low = region_counts(raw, reference, mask)
    assert rates([low])["unsupported_20mm"] == [0, 0]
    assert rates([low, high, counts])["accepted"] == 3


def test_mask_boundary_and_tolerances():
    raw = np.array([0.50, 0.51, 0.53, 0, 0, 0, 0, 0, 0, 0])
    gt = np.ones(10) * 0.496
    mask = gt > 0
    counts = region_counts(raw, gt, mask)
    report = rates([counts])
    assert report["accepted"] == 1
    assert report["unsupported_30mm"] == [1, 1] and report["unsupported_50mm"] == [0, 0]
    raw[0] = 0
    report = rates([region_counts(raw, gt, mask)])
    assert report["accepted"] == 0 and report["unsupported_10mm"] == [0, 0]
    with pytest.raises(ValueError, match="tolerance"):
        rates([{**counts, "within_20": 5}])
    with pytest.raises(ValueError, match="support"):
        rates([{**counts, "returned": 11}])


def test_connected_regions_are_a_separate_sensitivity_check():
    mask = np.zeros((80, 90), bool)
    mask[5:25, 8:18] = 1
    mask[50:72, 50:72] = 1
    mask[60, 20] = 1
    parts = list(regions(mask))
    assert [int(area.sum()) for kind, _, area in parts if kind == "component"] == [200, 484]
    assert not parts[2][2][4, 9] and parts[2][2][35, 30]
    assert parts[1][2].sum() == 16 * 6 + 18 * 18


def test_cutoff_sweep_cannot_split_tied_fractions_or_call_abstention_reliable():
    from experiments.depth_audit.thresholds import limits

    def counts(size, valid, verified, unknown=0):
        return {
            "pixels": size,
            "returned": valid,
            "unknown": unknown,
            **{f"within_{t}": verified for t in (10, 20, 30, 50)},
        }

    # The only upper set containing one tied region must take both.
    group = [counts(10, 8, 3), counts(20, 16, 0, 6), counts(10, 3, 0), counts(10, 1, 1)]
    out = limits(group)
    assert out == limits(group[::-1])
    assert out["distinct"] == 3
    assert out["cutoffs"]["90"] == {"accepted": 0, "unsupported": [0, 0]}
    assert out["cutoffs"]["30"] == {"accepted": 3, "unsupported": [1, 2]}
    assert out["optimistic"]["max_accepted_by_failure_pct"] == {"10": 2, "25": 2}
    assert out["pessimistic"]["max_accepted_by_failure_pct"] == {"10": 0, "25": 0}
    assert out["pessimistic"]["fewest_failures_by_rate_covering_half"] == {"accepted": 2, "unsupported": 1}


def test_cutoff_sweep_allows_reliability_to_improve_as_more_are_accepted():
    from experiments.depth_audit.thresholds import limits

    # One confident failure followed by nine correct cases. Include exactly 10%.
    records = []
    for n in range(10):
        raw = np.ones(20) * 0.5
        raw[:n] = 0
        gt = np.ones(20) * (0.7 if n == 0 else 0.5)
        records.append(region_counts(raw, gt, gt > 0))
    result = limits(records)
    assert result["pessimistic"]["max_accepted_by_failure_pct"]["10"] == 10
    assert result["optimistic"]["fewest_failures_by_rate_covering_half"]["accepted"] == 10
