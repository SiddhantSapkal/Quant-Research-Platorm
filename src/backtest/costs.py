"""
Transaction cost modeling.

Cost is charged proportionally to turnover (change in position weights)
at each rebalance, expressed in basis points (bps) of traded notional.

1 bps = 0.01% = 0.0001
"""

from __future__ import annotations
import pandas as pd


def calculate_turnover(positions: pd.DataFrame) -> pd.Series:
    """
    Turnover at time t = sum of absolute position changes across assets:

        turnover_t = sum_i |w_i,t - w_i,t-1|

    The very first period is compared against a flat (all-zero) starting
    position, since entering a position from cash is itself a trade.
    """
    previous_positions = positions.shift(1).fillna(0.0)
    position_changes = (positions - previous_positions).abs()
    return position_changes.sum(axis=1)
  

def calculate_transaction_costs(positions: pd.DataFrame, cost_bps: float) -> pd.Series:
    """
    Dollar-equivalent (fractional) transaction cost per period:

        cost_t = turnover_t * (cost_bps / 10000)
    """
    turnover = calculate_turnover(positions)
    return turnover * (cost_bps / 10000)