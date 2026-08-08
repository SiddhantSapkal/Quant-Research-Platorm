"""
Position sizing: converts raw signals into portfolio weights.
"""

from __future__ import annotations
import pandas as pd


def equal_weight_positions(signal: pd.DataFrame) -> pd.DataFrame:
    """
    Equal-weight across all assets with a non-zero signal at each
    point in time. If no assets have a signal, all weights are 0
    (flat / in cash).
    """
    active_count = (signal != 0).sum(axis=1)
    weights = signal.div(active_count.replace(0, pd.NA), axis=0)
    return weights.fillna(0)


def signal_weighted_positions(signal: pd.DataFrame) -> pd.DataFrame:
    """
    Weight proportional to signal magnitude, normalized so absolute
    weights sum to 1 (or 0 if all signals are 0).
    """
    abs_sum = signal.abs().sum(axis=1)
    weights = signal.div(abs_sum.replace(0, pd.NA), axis=0)
    return weights.fillna(0)


def resample_rebalance(weights: pd.DataFrame, frequency: str) -> pd.DataFrame:
    """
    Restrict rebalancing to the start of each period (day/week/month),
    holding the position constant between rebalance dates.

    frequency: "daily" | "weekly" | "monthly"
    """
    freq_map = {"daily": "D", "weekly": "W-MON", "monthly": "MS"}
    if frequency not in freq_map:
        raise ValueError(f"Unsupported frequency: {frequency}")

    if frequency == "daily":
        return weights  # already daily, nothing to restrict

    rebalance_dates = weights.resample(freq_map[frequency]).first().index
    mask = weights.index.isin(rebalance_dates)

    held = weights.copy()
    held.loc[~mask] = pd.NA
    held = held.ffill().fillna(0)
    return held