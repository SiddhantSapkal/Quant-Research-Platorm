"""
Returns engine: simple/log returns, cumulative returns, rolling stats,
with frequency-aware annualization.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# Trading periods per year, by frequency — used for correct annualization.
PERIODS_PER_YEAR = {
    "daily": 252,
    "weekly": 52,
    "monthly": 12,
}


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Simple percentage returns: (P_t - P_t-1) / P_t-1"""
    return prices.pct_change().dropna(how="all")


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Log returns: ln(P_t / P_t-1)

    Log returns are time-additive (useful for multi-period aggregation)
    but not directly interpretable as percentage gains the way simple
    returns are.
    """
    return np.log(prices / prices.shift(1)).dropna(how="all")


def cumulative_returns(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Cumulative growth of $1, compounding simple returns."""
    return (1 + returns).cumprod()


def rolling_returns(returns: pd.DataFrame | pd.Series, window: int) -> pd.DataFrame | pd.Series:
    """
    Rolling compounded return over a trailing window
    (e.g. 21-day rolling return for daily data ~ 1 month).
    """
    return (1 + returns).rolling(window).apply(lambda x: x.prod() - 1, raw=True)


def rolling_volatility(
    returns: pd.DataFrame | pd.Series, window: int, frequency: str = "daily"
) -> pd.DataFrame | pd.Series:
    """
    Rolling annualized volatility over a trailing window.
    """
    periods = PERIODS_PER_YEAR.get(frequency, 252)
    return returns.rolling(window).std() * np.sqrt(periods)


def annualized_return(returns: pd.DataFrame | pd.Series, frequency: str = "daily") -> float | pd.Series:
    """
    Annualized return via compounded mean periodic return:
        (1 + mean_periodic_return) ** periods_per_year - 1
    """
    periods = PERIODS_PER_YEAR.get(frequency, 252)
    mean_periodic = returns.mean()
    return (1 + mean_periodic) ** periods - 1


def annualized_volatility(returns: pd.DataFrame | pd.Series, frequency: str = "daily") -> float | pd.Series:
    """
    Annualized volatility: periodic std dev scaled by sqrt(periods_per_year).
    Assumes i.i.d. returns (standard simplifying assumption).
    """
    periods = PERIODS_PER_YEAR.get(frequency, 252)
    return returns.std() * np.sqrt(periods)