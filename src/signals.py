"""
Signal engine: converts factors into trading positions.

A signal maps a factor value to a position in {-1, 0, +1} (short/flat/long)
or a continuous weight, depending on the method chosen.

CRITICAL: signals here are NOT yet shifted forward in time. Shifting to
avoid look-ahead bias happens explicitly in the backtest engine (Phase 3),
not here — this keeps signal generation and execution-timing concerns
separably testable, which itself is worth explaining in an interview.
"""

from __future__ import annotations
import pandas as pd


def threshold_signal(factor: pd.DataFrame, buy_threshold: float, sell_threshold: float, long_only: bool = True) -> pd.DataFrame:
    """
    Simple threshold-based signal:
        factor > buy_threshold  -> +1 (long)
        factor < sell_threshold -> -1 (short) if not long_only, else 0 (flat)
        otherwise               -> 0 (flat)
    """
    signal = pd.DataFrame(0, index=factor.index, columns=factor.columns)
    signal[factor > buy_threshold] = 1

    if long_only:
        signal[factor < sell_threshold] = 0
    else:
        signal[factor < sell_threshold] = -1

    return signal


def zscore_mean_reversion_signal(zscore_factor: pd.DataFrame, threshold: float = 1.0, long_only: bool = True) -> pd.DataFrame:
    """
    Mean reversion signal from z-score:
        z < -threshold -> +1 (buy the dip)
        z > +threshold -> -1 (sell/short the spike), or 0 if long_only
    """
    signal = pd.DataFrame(0, index=zscore_factor.index, columns=zscore_factor.columns)
    signal[zscore_factor < -threshold] = 1

    if not long_only:
        signal[zscore_factor > threshold] = -1

    return signal


def ma_crossover_signal(prices: pd.DataFrame, short_window: int = 20, long_window: int = 100, long_only: bool = True) -> pd.DataFrame:
    """
    Moving average crossover signal:
        short_MA > long_MA -> +1 (long)
        short_MA < long_MA -> -1 (short), or 0 if long_only
    """
    short_ma = prices.rolling(short_window).mean()
    long_ma = prices.rolling(long_window).mean()

    signal = pd.DataFrame(0, index=prices.index, columns=prices.columns)
    signal[short_ma > long_ma] = 1

    if not long_only:
        signal[short_ma < long_ma] = -1

    return signal


def rsi_signal(rsi_factor: pd.DataFrame, oversold: float = 30, overbought: float = 70, long_only: bool = True) -> pd.DataFrame:
    """
    RSI signal:
        RSI < oversold  -> +1 (buy)
        RSI > overbought -> -1 (sell/short), or 0 if long_only
    """
    signal = pd.DataFrame(0, index=rsi_factor.index, columns=rsi_factor.columns)
    signal[rsi_factor < oversold] = 1

    if not long_only:
        signal[rsi_factor > overbought] = -1

    return signal


def top_n_momentum_signal(momentum_factor: pd.DataFrame, n: int) -> pd.DataFrame:
    """
    Cross-sectional signal: go long the top-N assets by momentum at each
    point in time, equal-weighted among them. All others get 0.
    """
    def _rank_row(row: pd.Series) -> pd.Series:
        ranked = row.rank(ascending=False, method="first")
        return (ranked <= n).astype(float) / n

    return momentum_factor.apply(_rank_row, axis=1)