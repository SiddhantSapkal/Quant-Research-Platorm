"""
Core backtesting engine.

CRITICAL — LOOK-AHEAD BIAS AVOIDANCE:

A signal computed using data available through time t must NOT be used
to earn the return realized ON day t. The signal is knowledge available
at the CLOSE of day t; the earliest it can be acted on is the OPEN of
day t+1, and the return it earns is the return from t to t+1.

This engine enforces that by shifting positions forward by one period
before multiplying by realized returns:

    strategy_return_t = position_{t-1} * asset_return_t

i.e. the position held during period t was decided using information
known as of t-1 (or earlier, depending on signal construction).
"""

from __future__ import annotations
import pandas as pd

from src.backtest.costs import calculate_transaction_costs


def run_backtest(
    positions: pd.DataFrame,
    asset_returns: pd.DataFrame,
    transaction_cost_bps: float = 10.0,
) -> dict:
    """
    Run a vectorized backtest given target positions and realized asset returns.

    Args:
        positions: target weights per asset per period (NOT yet shifted).
        asset_returns: realized asset returns aligned to the same index.
        transaction_cost_bps: cost per unit of turnover, in basis points.

    Returns:
        dict with keys: gross_returns, net_returns, equity_curve,
        transaction_costs, turnover, positions_used (the shifted positions
        actually applied to returns, for transparency/debugging).
    """
    positions, asset_returns = positions.align(asset_returns, join="inner", axis=0)
    positions = positions.reindex(columns=asset_returns.columns).fillna(0)

    # --- Look-ahead bias avoidance: shift positions forward one period ---
    shifted_positions = positions.shift(1).fillna(0)

    gross_returns = (shifted_positions * asset_returns).sum(axis=1)

    # Transaction costs computed off the position CHANGES (based on the
    # unshifted target positions — turnover happens when we decide to
    # rebalance, priced into the period after the decision).
    transaction_costs = calculate_transaction_costs(positions, transaction_cost_bps)
    transaction_costs = transaction_costs.reindex(gross_returns.index).fillna(0)

    net_returns = gross_returns - transaction_costs
    equity_curve = (1 + net_returns).cumprod()

    turnover = calculate_transaction_costs(positions, cost_bps=1.0) * 10000  # back out raw turnover

    return {
        "gross_returns": gross_returns,
        "net_returns": net_returns,
        "equity_curve": equity_curve,
        "transaction_costs": transaction_costs,
        "turnover": turnover,
        "positions_used": shifted_positions,
    }