import math

import pytest

from psi import (
    psi_categorical,
    psi_from_counts,
    psi_numeric,
    psi_strength,
)


def test_identical_distributions_zero_psi():
    res = psi_from_counts([100, 200, 300], [10, 20, 30])  # same proportions
    assert res.psi == pytest.approx(0.0, abs=1e-12)
    assert res.strength == "stable"


def test_psi_is_sum_of_contributions():
    res = psi_from_counts([50, 50, 50, 50], [10, 30, 60, 100])
    assert res.psi == pytest.approx(sum(b.contribution for b in res.bins))


def test_psi_matches_manual_formula():
    res = psi_from_counts([60, 40], [30, 70])
    e = [0.6, 0.4]
    a = [0.3, 0.7]
    manual = sum((a[i] - e[i]) * math.log(a[i] / e[i]) for i in range(2))
    assert res.psi == pytest.approx(manual)


def test_strength_bands():
    assert psi_strength(0.05) == "stable"
    assert psi_strength(0.15) == "moderate shift"
    assert psi_strength(0.40) == "major shift"


def test_larger_shift_larger_psi():
    small = psi_from_counts([50, 50], [48, 52]).psi
    big = psi_from_counts([50, 50], [10, 90]).psi
    assert big > small


def test_psi_is_symmetric_in_magnitude():
    # PSI(e, a) == PSI(a, e) because the formula is symmetric.
    ab = psi_from_counts([60, 40], [30, 70]).psi
    ba = psi_from_counts([30, 70], [60, 40]).psi
    assert ab == pytest.approx(ba)


def test_zero_cell_is_finite():
    res = psi_from_counts([50, 50], [0, 100])
    for b in res.bins:
        assert math.isfinite(b.contribution)
    assert res.psi > 0


def test_numeric_no_drift_is_low():
    base = list(range(1000))
    same = list(range(1000))
    res = psi_numeric(base, same, n_bins=10)
    assert res.psi < 0.1


def test_numeric_detects_shift():
    base = list(range(1000))
    shifted = [x + 500 for x in range(1000)]   # population moved right
    res = psi_numeric(base, shifted, n_bins=10)
    assert res.psi > 0.25
    assert res.strength == "major shift"


def test_numeric_validation():
    with pytest.raises(ValueError):
        psi_numeric([1, 2, 3], [1, 2, 3], n_bins=1)
    with pytest.raises(ValueError):
        psi_numeric([], [1, 2], n_bins=5)


def test_count_length_mismatch_raises():
    with pytest.raises(ValueError):
        psi_from_counts([1, 2, 3], [1, 2])


def test_categorical_union_of_categories():
    res = psi_categorical(["a", "a", "b"], ["a", "b", "c"])
    labels = {b.label for b in res.bins}
    assert labels == {"a", "b", "c"}     # category 'c' new in actual
    assert res.psi > 0
