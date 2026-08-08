"""
Performance attribution: decomposes strategy returns by asset.

Methodology: per-period contribution of asset i is its applied
position weight times its realized return that period. Summing these
simple per-period contributions over time gives an ADDITIVE
approximation of each asset's total contribution to return — this is
the standard, simple "arithmetic attribution" approach used for
readability, and is NOT exactly geometrically consistent with the
compounded total return (a known, documented simplification; exact
geometric attribution requires more complex linking methods like
Menchero/GRAP, which are out of scope here).
"""

from __future__ import annotations
import pandas as pd


def asset_contribution_timeseries(positions_used: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.DataFrame:
    """
    Per-period, per-asset contribution to strategy return:

        contribution_i,t = position_i,t * asset_return_i,t

    Uses the ALREADY-SHIFTED positions actually applied in the backtest
    (i.e. `positions_used` from run_backtest's result dict), so this is
    consistent with the returns actually realized — not the raw target
    positions before look-ahead-safe shifting.
    """
    aligned_positions, aligned_returns = positions_used.align(asset_returns, join="inner", axis=0)
    aligned_positions = aligned_positions.fillna(0)
    return aligned_positions * aligned_returns


def total_asset_contribution(contribution_df: pd.DataFrame) -> pd.Series:
    """
    Sum of per-period contributions per asset — approximate total
    contribution to cumulative return, ranked descending.
    """
    return contribution_df.sum(axis=0).sort_values(ascending=False)


def contribution_to_risk(positions_used: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.Series:
    """
    Simplified risk contribution: each asset's contribution to overall
    strategy return VOLATILITY, approximated as the volatility of its
    own contribution series relative to the volatility of total
    strategy returns. This is a simpler heuristic than the full
    covariance-based Euler decomposition used in the Financial Risk
    Engine project — appropriate here since the research workflow's
    focus is attribution, not a full risk engine.
    """
    contribution_df = asset_contribution_timeseries(positions_used, asset_returns)
    total_returns = contribution_df.sum(axis=1)
    total_vol = total_returns.std()

    if total_vol == 0:
        return pd.Series(0.0, index=contribution_df.columns)

    covariances = contribution_df.apply(lambda col: col.cov(total_returns))
    pct_contribution = covariances / (total_vol ** 2)
    return pct_contribution.sort_values(ascending=False)