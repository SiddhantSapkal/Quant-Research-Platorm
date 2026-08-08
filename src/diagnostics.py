"""
Overfitting / research-integrity diagnostics.

These are heuristic warnings, NOT statistical proof of anything —
labeled explicitly as such wherever displayed. The purpose is to
prompt the researcher to investigate further, not to declare a
strategy valid or invalid.
"""

from __future__ import annotations
import pandas as pd


def in_sample_vs_out_of_sample_gap(in_sample_sharpe: float, out_of_sample_sharpe: float) -> dict:
    """
    Flags a large drop from in-sample to out-of-sample Sharpe as a
    classic overfitting signature.
    """
    gap = in_sample_sharpe - out_of_sample_sharpe
    flagged = gap > 0.5  # heuristic threshold, not a statistical test

    return {
        "in_sample_sharpe": in_sample_sharpe,
        "out_of_sample_sharpe": out_of_sample_sharpe,
        "gap": gap,
        "flagged": flagged,
        "message": (
            f"Out-of-sample Sharpe ({out_of_sample_sharpe:.2f}) is meaningfully "
            f"lower than in-sample Sharpe ({in_sample_sharpe:.2f}). This is a "
            f"classic sign of overfitting to the training period."
            if flagged else
            "In-sample and out-of-sample performance are reasonably consistent."
        ),
    }


def parameter_sensitivity_diagnostic(param_results: pd.DataFrame, metric_col: str = "sharpe") -> dict:
    """
    Flags strategies where performance swings wildly across nearby
    parameter values — suggesting the result is a lucky artifact of one
    specific parameter choice rather than a robust effect.
    """
    if len(param_results) < 2:
        return {"flagged": False, "message": "Not enough parameter points to assess sensitivity."}

    values = param_results[metric_col]
    value_range = values.max() - values.min()
    flagged = value_range > 1.0  # heuristic: Sharpe swinging by more than 1.0 across params

    return {
        "metric_range": float(value_range),
        "flagged": flagged,
        "message": (
            f"{metric_col} varies by {value_range:.2f} across tested parameters — "
            f"performance may be highly sensitive to one specific parameter choice."
            if flagged else
            f"{metric_col} is reasonably stable across tested parameter values."
        ),
    }


def turnover_diagnostic(turnover: pd.Series, annual_threshold: float = 20.0, trading_days: int = 252) -> dict:
    """
    Flags excessive turnover, which erodes returns through transaction
    costs and may indicate the strategy is effectively noise-trading.
    """
    n_periods = len(turnover)
    if n_periods == 0:
        return {"flagged": False, "message": "No turnover data available."}

    annualized_turnover = turnover.sum() * (trading_days / n_periods)
    flagged = annualized_turnover > annual_threshold

    return {
        "annualized_turnover": float(annualized_turnover),
        "flagged": flagged,
        "message": (
            f"Annualized turnover of {annualized_turnover:.1f}x is very high — "
            f"transaction costs may be materially eroding real-world returns."
            if flagged else
            f"Annualized turnover of {annualized_turnover:.1f}x is within a reasonable range."
        ),
    }


def sample_size_diagnostic(n_observations: int, min_observations: int = 252) -> dict:
    """
    Flags backtests run on too little data to draw reliable conclusions.
    """
    flagged = n_observations < min_observations
    return {
        "n_observations": n_observations,
        "flagged": flagged,
        "message": (
            f"Only {n_observations} observations used — under {min_observations} "
            f"periods (~1 year of daily data), results may not be statistically reliable."
            if flagged else
            f"{n_observations} observations — reasonable sample size for initial analysis."
        ),
    }


STANDARD_WARNINGS = [
    "Look-ahead bias: this engine shifts signals forward by one period before "
    "applying returns, but any custom signal logic should be checked for "
    "unintentional use of future information.",
    "Survivorship bias: using today's ticker list to backtest historical periods "
    "excludes companies that were delisted, went bankrupt, or were acquired — "
    "this tends to inflate historical performance versus what was actually "
    "investable at the time.",
    "Data snooping / overfitting: repeatedly tuning parameters against the same "
    "historical period, even unintentionally, biases results upward. Walk-forward "
    "validation mitigates but does not eliminate this risk.",
]