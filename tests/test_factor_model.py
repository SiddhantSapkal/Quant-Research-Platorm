import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.factor_model import construct_market_factor, run_factor_regression


def test_market_factor_is_excess_return():
    dates = pd.bdate_range("2023-01-01", periods=100)
    benchmark = pd.Series(0.001, index=dates)
    factor = construct_market_factor(benchmark, risk_free_rate=0.0)
    np.testing.assert_allclose(factor.values, benchmark.values, rtol=1e-9)


def test_regression_recovers_known_beta():
    """
    Strategy return = 2x the market factor exactly (no noise, no alpha)
    -> regression should recover beta ~2.0, alpha ~0.0, R^2 ~1.0
    """
    dates = pd.bdate_range("2023-01-01", periods=300)
    rng = np.random.default_rng(0)
    market_factor = pd.Series(rng.normal(0.0005, 0.01, 300), index=dates)
    strategy_returns = market_factor * 2.0

    reg = run_factor_regression(strategy_returns, {"market": market_factor}, risk_free_rate=0.0)

    assert abs(reg["betas"]["market"] - 2.0) < 0.05
    assert abs(reg["alpha"]) < 0.02
    assert reg["r_squared"] > 0.99


def test_regression_raises_on_insufficient_data():
    dates = pd.bdate_range("2023-01-01", periods=10)
    strategy_returns = pd.Series(0.001, index=dates)
    factor = pd.Series(0.001, index=dates)

    import pytest
    with pytest.raises(ValueError):
        run_factor_regression(strategy_returns, {"market": factor})