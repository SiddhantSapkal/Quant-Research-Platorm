"""
Tear sheet assembly: pulls together performance, risk, trading, and
attribution metrics into a single structured summary object, used by
both the tear sheet UI page and (future) PDF export.
"""

from __future__ import annotations
import pandas as pd

from src.backtest.metrics import compute_all_metrics
from src.risk import historical_var, historical_cvar
from src.backtest.costs import calculate_turnover


def build_tear_sheet_data(
    net_returns: pd.Series,
    positions_used: pd.DataFrame,
    confidence: float = 0.95,
) -> dict:
    """
    Assemble the full tear sheet metrics dict from a completed backtest.
    """
    metrics = compute_all_metrics(net_returns)
    var_val = historical_var(net_returns, confidence)
    cvar_val = historical_cvar(net_returns, confidence)

    turnover = calculate_turnover(positions_used)
    n_periods = len(net_returns)
    annualized_turnover = turnover.sum() * (252 / n_periods) if n_periods > 0 else 0.0

    n_trades = int((turnover > 0).sum())

    return {
        "performance": {
            "total_return": metrics["total_return"],
            "cagr": metrics["cagr"],
            "sharpe_ratio": metrics["sharpe_ratio"],
            "sortino_ratio": metrics["sortino_ratio"],
            "calmar_ratio": metrics["calmar_ratio"],
        },
        "risk": {
            "annualized_volatility": metrics["annualized_volatility"],
            "max_drawdown": metrics["max_drawdown"],
            "var": var_val,
            "cvar": cvar_val,
            "worst_day": metrics["worst_day"],
        },
        "trading": {
            "win_rate": metrics["win_rate"],
            "profit_factor": metrics["profit_factor"],
            "annualized_turnover": annualized_turnover,
            "n_trades": n_trades,
        },
    }