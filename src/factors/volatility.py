"""
Volatility factors: rolling realized volatility and its percentile rank.
"""

from __future__ import annotations
import pandas as pd


def rolling_volatility(returns: pd.DataFrame, window: int = 20, trading_days: int = 252) -> pd.DataFrame:
    """
    Annualized rolling realized volatility over a trailing window.
    """
    return returns.rolling(window).std() * (trading_days ** 0.5)


def volatility_percentile(vol: pd.DataFrame, window: int = 252) -> pd.DataFrame:
    """
    Rolling percentile rank of current volatility within its own trailing
    history — useful for identifying unusually high/low vol regimes
    relative to the asset's recent past.
    """
    return vol.rolling(window).rank(pct=True)