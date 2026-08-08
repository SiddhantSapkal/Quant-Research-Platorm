"""
Momentum factors: past N-period return as a cross-sectional/time-series signal.

Momentum factor for period t = cumulative return over the trailing
lookback window ending at t (using price at t vs price at t-lookback).

Interview note: this is "time-series momentum" (each asset vs its own past),
not "cross-sectional momentum" (ranking assets against each other) — though
the same values feed into either approach downstream in the signal engine.
"""

from __future__ import annotations
import pandas as pd

# Approximate trading-day lookback windows for common momentum horizons.
LOOKBACK_DAYS = {
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "12m": 252,
}


def momentum(prices: pd.DataFrame, lookback_days: int) -> pd.DataFrame:
    """
    Momentum factor: percentage return over the trailing `lookback_days`.

        momentum_t = (P_t / P_{t-lookback_days}) - 1
    """
    return prices.pct_change(periods=lookback_days)


def momentum_1m(prices: pd.DataFrame) -> pd.DataFrame:
    return momentum(prices, LOOKBACK_DAYS["1m"])


def momentum_3m(prices: pd.DataFrame) -> pd.DataFrame:
    return momentum(prices, LOOKBACK_DAYS["3m"])


def momentum_6m(prices: pd.DataFrame) -> pd.DataFrame:
    return momentum(prices, LOOKBACK_DAYS["6m"])


def momentum_12m(prices: pd.DataFrame) -> pd.DataFrame:
    return momentum(prices, LOOKBACK_DAYS["12m"])