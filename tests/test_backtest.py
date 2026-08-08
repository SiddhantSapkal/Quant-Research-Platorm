import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.backtest.engine import run_backtest
from src.backtest.costs import calculate_turnover, calculate_transaction_costs
from src.backtest.portfolio import equal_weight_positions
from src.backtest.metrics import cagr, sharpe_ratio, max_drawdown, sortino_ratio, calmar_ratio


def test_no_lookahead_bias():
    """
    If a signal is 100% long starting exactly on day t, the strategy
    should NOT earn day t's return — it should only start earning from
    day t+1 onward, since positions are shifted by one period.
    """
    dates = pd.bdate_range("2023-01-01", periods=5)
    positions = pd.DataFrame({"A": [0, 1, 1, 1, 1]}, index=dates)
    returns = pd.DataFrame({"A": [0.10, 0.10, 0.10, 0.10, 0.10]}, index=dates)

    result = run_backtest(positions, returns, transaction_cost_bps=0)

    # Day 0: position was 0 before shift -> shifted position on day 0 is 0 (from .shift(1).fillna(0))
    # Day 1: shifted position = positions[0] = 0 -> should NOT earn day 1's 10% return
    assert result["gross_returns"].iloc[1] == 0.0
    # Day 2: shifted position = positions[1] = 1 -> SHOULD earn day 2's 10% return
    assert abs(result["gross_returns"].iloc[2] - 0.10) < 1e-9


def test_turnover_calculation():
    positions = pd.DataFrame({"A": [0.0, 1.0, 1.0, 0.0]})
    turnover = calculate_turnover(positions)
    # Day 1: 0 -> 1 = turnover of 1.0
    # Day 2: 1 -> 1 = turnover of 0.0
    # Day 3: 1 -> 0 = turnover of 1.0
    np.testing.assert_allclose(turnover.values, [0.0, 1.0, 0.0, 1.0])


def test_transaction_costs_reduce_returns():
    dates = pd.bdate_range("2023-01-01", periods=3)
    positions = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=dates)
    returns = pd.DataFrame({"A": [0.01, 0.01, 0.01]}, index=dates)

    result_no_cost = run_backtest(positions, returns, transaction_cost_bps=0)
    result_with_cost = run_backtest(positions, returns, transaction_cost_bps=50)

    assert result_with_cost["net_returns"].sum() < result_no_cost["net_returns"].sum()


def test_equal_weight_positions_sum_to_one():
    signal = pd.DataFrame({"A": [1, 0, 1], "B": [1, 1, 0], "C": [0, 1, 1]})
    weights = equal_weight_positions(signal)
    row_sums = weights.sum(axis=1)
    np.testing.assert_allclose(row_sums.values, [1.0, 1.0, 1.0])


def test_cagr_known_value():
    # 10% return for 252 days should annualize to ~10%
    returns = pd.Series([0.10] + [0.0] * 251)
    result = cagr(returns)
    expected = 1.10 ** (252 / 252) - 1
    assert abs(result - expected) < 1e-6


def test_max_drawdown_known_value():
    returns = pd.Series([0.10, -0.20])
    mdd = max_drawdown(returns)
    assert abs(mdd - (-0.2)) < 1e-6


def test_sharpe_zero_vol_returns_zero():
    returns = pd.Series([0.0, 0.0, 0.0])
    assert sharpe_ratio(returns) == 0.0