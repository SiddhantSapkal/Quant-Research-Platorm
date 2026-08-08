"""
Mean reversion factors: z-score distance from a moving average, and RSI.
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def distance_from_ma(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Percentage distance of current price from its trailing moving average.
    Positive = above average (potentially overbought),
    Negative = below average (potentially oversold).
    """
    ma = prices.rolling(window).mean()
    return (prices - ma) / ma


def zscore(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Rolling z-score of price relative to its trailing mean/std.

        z_t = (P_t - rolling_mean_t) / rolling_std_t
    """
    rolling_mean = prices.rolling(window).mean()
    rolling_std = prices.rolling(window).std()
    return (prices - rolling_mean) / rolling_std


def rsi(prices: pd.DataFrame, window: int = 14) -> pd.DataFrame:
    """
    Relative Strength Index (Wilder's RSI):

        RSI = 100 - (100 / (1 + RS))
        RS = average_gain / average_loss over the window

    Range: 0-100. Traditionally >70 = overbought, <30 = oversold.
    """
    delta = prices.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(window).mean()
    avg_loss = loss.rolling(window).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi_values = 100 - (100 / (1 + rs))
    return rsi_values