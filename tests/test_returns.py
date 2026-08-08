import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.returns import simple_returns, cumulative_returns, annualized_return, annualized_volatility


def test_simple_returns():
    prices = pd.DataFrame({"A": [100, 110, 121]})
    returns = simple_returns(prices)
    np.testing.assert_allclose(returns["A"].values, [0.10, 0.10], rtol=1e-6)


def test_cumulative_returns():
    returns = pd.Series([0.10, 0.10])
    cum = cumulative_returns(returns)
    np.testing.assert_allclose(cum.values, [1.10, 1.21], rtol=1e-6)


def test_annualized_return_daily():
    returns = pd.Series([0.001] * 252)
    ann_ret = annualized_return(returns, frequency="daily")
    expected = (1.001) ** 252 - 1
    assert abs(ann_ret - expected) < 1e-9


def test_annualized_volatility_daily():
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, 500))
    ann_vol = annualized_volatility(returns, frequency="daily")
    expected = returns.std() * np.sqrt(252)
    assert abs(ann_vol - expected) < 1e-9