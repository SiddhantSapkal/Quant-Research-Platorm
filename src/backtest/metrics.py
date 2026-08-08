"""
Backtest performance metrics: standard quant definitions.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def total_return(returns: pd.Series) -> float:
    return float((1 + returns).prod() - 1)


def cagr(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """
    Compound Annual Growth Rate:
        CAGR = (1 + total_return) ** (trading_days / n_periods) - 1
    """
    n_periods = len(returns)
    if n_periods == 0:
        return 0.0
    growth = (1 + returns).prod()
    years = n_periods / trading_days
    if years <= 0:
        return 0.0
    return float(growth ** (1 / years) - 1)


def annualized_volatility(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    return float(returns.std() * np.sqrt(trading_days))


def sharpe_ratio(returns: pd.Series, risk_free_rate: float = 0.0, trading_days: int = TRADING_DAYS) -> float:
    """
    Sharpe Ratio = (annualized_return - risk_free_rate) / annualized_volatility
    """
    ann_ret = cagr(returns, trading_days)
    ann_vol = annualized_volatility(returns, trading_days)
    if ann_vol == 0:
        return 0.0
    return (ann_ret - risk_free_rate) / ann_vol


def sortino_ratio(returns: pd.Series, risk_free_rate: float = 0.0, trading_days: int = TRADING_DAYS) -> float:
    """
    Sortino Ratio: like Sharpe, but only penalizes downside volatility.

        downside_deviation = std(returns[returns < 0]) * sqrt(trading_days)
        Sortino = (annualized_return - risk_free_rate) / downside_deviation
    """
    downside_returns = returns[returns < 0]
    if len(downside_returns) == 0 or downside_returns.std() == 0:
        return 0.0
    downside_deviation = downside_returns.std() * np.sqrt(trading_days)
    ann_ret = cagr(returns, trading_days)
    return (ann_ret - risk_free_rate) / downside_deviation


def max_drawdown(returns: pd.Series) -> float:
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    return float(drawdown.min())


def average_drawdown(returns: pd.Series) -> float:
    """Average of all drawdown values (only negative periods count)."""
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    drawdown = (equity - peak) / peak
    negative_dd = drawdown[drawdown < 0]
    return float(negative_dd.mean()) if len(negative_dd) > 0 else 0.0


def calmar_ratio(returns: pd.Series, trading_days: int = TRADING_DAYS) -> float:
    """
    Calmar Ratio = CAGR / abs(Max Drawdown)
    """
    mdd = max_drawdown(returns)
    if mdd == 0:
        return 0.0
    return cagr(returns, trading_days) / abs(mdd)


def win_rate(returns: pd.Series) -> float:
    """Fraction of periods with a positive return."""
    nonzero = returns[returns != 0]
    if len(nonzero) == 0:
        return 0.0
    return float((nonzero > 0).sum() / len(nonzero))


def profit_factor(returns: pd.Series) -> float:
    """
    Profit Factor = sum(gains) / abs(sum(losses))
    A value > 1 means gains outweigh losses.
    """
    gains = returns[returns > 0].sum()
    losses = returns[returns < 0].sum()
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return float(gains / abs(losses))


def best_worst_day(returns: pd.Series) -> tuple[float, float]:
    return float(returns.max()), float(returns.min())


def compute_all_metrics(returns: pd.Series, risk_free_rate: float = 0.0) -> dict:
    """Convenience wrapper: compute the full standard metrics set at once."""
    best, worst = best_worst_day(returns)
    return {
        "total_return": total_return(returns),
        "cagr": cagr(returns),
        "annualized_volatility": annualized_volatility(returns),
        "sharpe_ratio": sharpe_ratio(returns, risk_free_rate),
        "sortino_ratio": sortino_ratio(returns, risk_free_rate),
        "calmar_ratio": calmar_ratio(returns),
        "max_drawdown": max_drawdown(returns),
        "average_drawdown": average_drawdown(returns),
        "win_rate": win_rate(returns),
        "profit_factor": profit_factor(returns),
        "best_day": best,
        "worst_day": worst,
    }