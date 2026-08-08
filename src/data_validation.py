"""
Data quality validation layer.

Philosophy: NEVER silently modify data. This module only inspects
and reports; the caller decides what to do with warnings.
"""

from __future__ import annotations
import numpy as np
import pandas as pd


def validate_price_data(prices: pd.DataFrame, extreme_return_threshold: float = 0.20) -> dict:
    """
    Run a data quality check on a wide price DataFrame (columns = tickers).

    Returns a report dict — does not mutate `prices`.
    """
    report: dict = {}

    report["n_observations"] = len(prices)
    report["n_assets"] = prices.shape[1]
    report["date_range"] = (
        str(prices.index.min().date()) if len(prices) else None,
        str(prices.index.max().date()) if len(prices) else None,
    )

    report["missing_values"] = int(prices.isnull().sum().sum())
    report["missing_by_asset"] = prices.isnull().sum().to_dict()

    report["duplicate_rows"] = int(prices.index.duplicated().sum())

    report["missing_trading_days"] = _count_missing_trading_days(prices)

    returns = prices.pct_change().dropna(how="all")
    extreme_mask = returns.abs() > extreme_return_threshold
    report["extreme_return_count"] = int(extreme_mask.sum().sum())
    report["extreme_return_threshold"] = extreme_return_threshold

    report["inferred_frequency"] = _infer_frequency(prices)

    report["warnings"] = _build_warnings(report)

    return report


def _count_missing_trading_days(prices: pd.DataFrame) -> int:
    """
    Rough estimate of missing weekday trading days within the observed
    date range (does not account for holidays — a known simplification).
    """
    if len(prices) < 2:
        return 0
    full_range = pd.bdate_range(prices.index.min(), prices.index.max())
    return int(len(full_range) - len(prices.index.unique()))


def _infer_frequency(prices: pd.DataFrame) -> str:
    if len(prices) < 2:
        return "unknown"
    median_gap_days = prices.index.to_series().diff().dt.days.median()
    if median_gap_days <= 1.5:
        return "daily"
    elif median_gap_days <= 8:
        return "weekly"
    elif median_gap_days <= 35:
        return "monthly"
    return "irregular"


def _build_warnings(report: dict) -> list[str]:
    warnings = []

    if report["missing_values"] > 0:
        warnings.append(f"{report['missing_values']} missing values detected across assets.")

    if report["duplicate_rows"] > 0:
        warnings.append(f"{report['duplicate_rows']} duplicate date rows detected.")

    if report["missing_trading_days"] > 5:
        warnings.append(
            f"{report['missing_trading_days']} weekday trading days appear missing "
            f"(may include holidays — verify before assuming a data issue)."
        )

    if report["extreme_return_count"] > 0:
        warnings.append(
            f"{report['extreme_return_count']} single-day returns exceed "
            f"{report['extreme_return_threshold']:.0%} — verify these are not data errors."
        )

    if report["n_observations"] < 60:
        warnings.append(
            f"Only {report['n_observations']} observations — sample size may be too small "
            f"for reliable statistical inference."
        )

    return warnings