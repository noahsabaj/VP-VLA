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
