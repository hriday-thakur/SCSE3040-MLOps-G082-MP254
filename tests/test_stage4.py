import numpy as np
import pandas as pd

from mp254.stage4 import _psi_bin_edges, psi


def test_psi_uses_exactly_ten_bins_for_discrete_reference_values():
    edges = _psi_bin_edges(pd.Series([0, 1, 2, 3, 4, 5, 6, 7, 8]), bins=10)

    assert len(edges) == 11


def test_psi_is_zero_for_identical_distributions():
    values = pd.Series([0, 0, 1, 2, 3, 4, 5, 6, 7, 8])

    assert np.isclose(psi(values, values), 0.0)


def test_psi_is_positive_when_the_distribution_shifts():
    reference = pd.Series([0, 1, 2, 3, 4, 5, 6, 7, 8] * 10)
    shifted = pd.Series([6, 7, 8] * 30)

    assert psi(reference, shifted) > 0.0
