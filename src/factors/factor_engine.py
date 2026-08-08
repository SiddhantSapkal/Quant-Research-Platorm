"""
Factor engine: orchestrates factor computation across the universe.

Only implements factors backed by real, retrievable data (price-based:
momentum, mean reversion, volatility). Value and Quality factors require
fundamental data (P/E, ROE, etc.) which is not reliably available via
yfinance for a broad universe — rather than fabricate these, this engine
exposes a clear extension point for user-supplied fundamental CSVs later.
"""

from __future__ import annotations
import pandas as pd

from src.factors.momentum import momentum_1m, momentum_3m, momentum_6m, momentum_12m
from src.factors.mean_reversion import distance_from_ma, zscore, rsi
from src.factors.volatility import rolling_volatility, volatility_percentile
from src.returns import simple_returns


AVAILABLE_FACTORS = [
    "momentum_1m", "momentum_3m", "momentum_6m", "momentum_12m",
    "distance_from_ma", "zscore", "rsi",
    "rolling_volatility", "volatility_percentile",
]


def compute_factor(factor_name: str, prices: pd.DataFrame, **kwargs) -> pd.DataFrame:
    """
    Compute a single named factor across the price universe.
    """
    if factor_name == "momentum_1m":
        return momentum_1m(prices)
    elif factor_name == "momentum_3m":
        return momentum_3m(prices)
    elif factor_name == "momentum_6m":
        return momentum_6m(prices)
    elif factor_name == "momentum_12m":
        return momentum_12m(prices)
    elif factor_name == "distance_from_ma":
        return distance_from_ma(prices, window=kwargs.get("window", 20))
    elif factor_name == "zscore":
        return zscore(prices, window=kwargs.get("window", 20))
    elif factor_name == "rsi":
        return rsi(prices, window=kwargs.get("window", 14))
    elif factor_name == "rolling_volatility":
        returns = simple_returns(prices)
        return rolling_volatility(returns, window=kwargs.get("window", 20))
    elif factor_name == "volatility_percentile":
        returns = simple_returns(prices)
        vol = rolling_volatility(returns, window=kwargs.get("window", 20))
        return volatility_percentile(vol, window=kwargs.get("percentile_window", 252))
    else:
        raise ValueError(f"Unknown factor: {factor_name}. Available: {AVAILABLE_FACTORS}")


def compute_all_factors(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Compute every available price-based factor for the given universe.
    Returns a dict: factor_name -> DataFrame (columns = tickers).
    """
    return {name: compute_factor(name, prices) for name in AVAILABLE_FACTORS}