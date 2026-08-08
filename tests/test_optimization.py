import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.optimization import expected_returns_and_cov, equal_weight, min_volatility, max_sharpe


def _synthetic_returns():
    rng = np.random.default_rng(1)
    return pd.DataFrame({
        "A": rng.normal(0.0008, 0.01, 500),
        "B": rng.normal(0.0012, 0.02, 500),
        "C": rng.normal(0.0005, 0.008, 500),
    })


def test_weights_sum_to_one():
    returns = _synthetic_returns()
    mean_returns, cov_matrix = expected_returns_and_cov(returns)
    for result in [equal_weight(mean_returns, cov_matrix), min_volatility(mean_returns, cov_matrix), max_sharpe(mean_returns, cov_matrix)]:
        assert abs(sum(result["weights"].values()) - 1.0) < 1e-6


def test_min_vol_lower_than_equal_weight():
    returns = _synthetic_returns()
    mean_returns, cov_matrix = expected_returns_and_cov(returns)
    eq = equal_weight(mean_returns, cov_matrix)
    min_vol = min_volatility(mean_returns, cov_matrix)
    assert min_vol["volatility"] <= eq["volatility"] + 1e-8


def test_max_weight_constraint_respected():
    returns = _synthetic_returns()
    mean_returns, cov_matrix = expected_returns_and_cov(returns)
    result = max_sharpe(mean_returns, cov_matrix, max_weight=0.5)
    for w in result["weights"].values():
        assert w <= 0.5 + 1e-6