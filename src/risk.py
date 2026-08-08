"""
Risk metrics for the research workflow — kept intentionally lean.

This is NOT a full standalone risk engine (see the separate Financial
Risk Engine project for that). Here, risk metrics exist to support
strategy evaluation: volatility, VaR/CVaR, drawdown, and benchmark-
relative metrics (beta, alpha, tracking error, correlation).
"""

from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def historical_var(returns: pd.Series, confidence: float = 0.95) -> float:
    """Historical VaR: empirical loss percentile."""
    return float(-np.percentile(returns, (1 - confidence) * 100))


def historical_cvar(returns: pd.Series, confidence: float = 0.95) -> float:
    """CVaR: mean loss beyond the VaR threshold."""
    var_threshold = np.percentile(returns, (1 - confidence) * 100)
    tail = returns[returns <= var_threshold]
    return float(-tail.mean()) if len(tail) > 0 else float(-var_threshold)


def downside_deviation(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """Annualized standard deviation of only negative returns."""
    downside = returns[returns < 0]
    if len(downside) == 0:
        return 0.0
    return float(downside.std() * np.sqrt(trading_days))


def beta(strategy_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    """
    Beta: sensitivity of strategy returns to benchmark returns.

        beta = Cov(strategy, benchmark) / Var(benchmark)
    """
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return 0.0
    cov = aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
    var = aligned.iloc[:, 1].var()
    return float(cov / var) if var != 0 else 0.0


def alpha(
    strategy_returns: pd.Series, benchmark_returns: pd.Series,
    risk_free_rate: float = 0.0, trading_days: int = TRADING_DAYS,
) -> float:
    """
    Jensen's Alpha (annualized): the strategy's excess return beyond
    what its beta-implied exposure to the benchmark would predict.

        alpha = (strategy_ann_return - rf) - beta * (benchmark_ann_return - rf)
    """
    b = beta(strategy_returns, benchmark_returns)
    strategy_ann = (1 + strategy_returns.mean()) ** trading_days - 1
    benchmark_ann = (1 + benchmark_returns.mean()) ** trading_days - 1
    return float((strategy_ann - risk_free_rate) - b * (benchmark_ann - risk_free_rate))


def tracking_error(strategy_returns: pd.Series, benchmark_returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """
    Annualized standard deviation of the excess return series
    (strategy - benchmark) — measures how closely the strategy tracks
    (or deviates from) the benchmark.
    """
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return 0.0
    excess = aligned.iloc[:, 0] - aligned.iloc[:, 1]
    return float(excess.std() * np.sqrt(trading_days))


def correlation_with_benchmark(strategy_returns: pd.Series, benchmark_returns: pd.Series) -> float:
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
    if len(aligned) < 2:
        return 0.0
    return float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1]))


def rolling_beta(strategy_returns: pd.Series, benchmark_returns: pd.Series, window: int = 63) -> pd.Series:
    aligned = pd.concat([strategy_returns, benchmark_returns], axis=1, join="inner").dropna()
    aligned.columns = ["strategy", "benchmark"]

    def _beta(x: pd.DataFrame) -> float:
        cov = x["strategy"].cov(x["benchmark"])
        var = x["benchmark"].var()
        return cov / var if var != 0 else np.nan

    return aligned.rolling(window).apply(lambda w: _beta(aligned.loc[w.index]), raw=False).iloc[:, 0]


def rolling_sharpe(returns: pd.Series, window: int = 63, trading_days: int = TRADING_DAYS) -> pd.Series:
    rolling_mean = returns.rolling(window).mean() * trading_days
    rolling_std = returns.rolling(window).std() * np.sqrt(trading_days)
    return rolling_mean / rolling_std