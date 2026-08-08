import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.attribution import asset_contribution_timeseries, total_asset_contribution


def test_contribution_matches_manual_calc():
    dates = pd.bdate_range("2023-01-01", periods=3)
    positions = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [0.5, 0.5, 0.5]}, index=dates)
    returns = pd.DataFrame({"A": [0.10, 0.02, -0.01], "B": [0.04, -0.02, 0.03]}, index=dates)

    contribution = asset_contribution_timeseries(positions, returns)

    expected_A = [0.05, 0.01, -0.005]
    np.testing.assert_allclose(contribution["A"].values, expected_A, rtol=1e-9)


def test_total_contribution_sorted_descending():
    dates = pd.bdate_range("2023-01-01", periods=2)
    positions = pd.DataFrame({"A": [1.0, 1.0], "B": [1.0, 1.0]}, index=dates)
    returns = pd.DataFrame({"A": [0.01, 0.01], "B": [0.05, 0.05]}, index=dates)

    contribution = asset_contribution_timeseries(positions, returns)
    total = total_asset_contribution(contribution)

    assert total.index[0] == "B"  # B contributed more, should be ranked first