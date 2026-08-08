"""
Factor regression: explains strategy returns via linear exposure to
systematic factors (CAPM-style market factor, plus self-constructed
momentum factor from the actual research universe).

IMPORTANT: We do NOT fabricate factor data (e.g. we don't invent
Fama-French Value/Size/Quality series without a real data source).
Instead:
  - Market factor: benchmark excess return (standard CAPM factor).
  - Momentum factor: a long-short "winners minus losers" (WML) basket
    constructed directly from the loaded universe's own momentum signal.

This is legitimate, real, data-driven factor construction — not
guessed numbers — but it IS a simplified academic-style factor, not
identical to a commercial factor data vendor's series.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.returns import simple_returns
from src.factors.momentum import momentum

TRADING_DAYS = 252


def construct_market_factor(benchmark_returns: pd.Series, risk_free_rate: float = 0.0, trading_days: int = TRADING_DAYS) -> pd.Series:
    """
    Market factor = benchmark excess return over the risk-free rate.
    """
    rf_daily = risk_free_rate / trading_days
    return benchmark_returns - rf_daily


def construct_momentum_factor(prices: pd.DataFrame, lookback_days: int = 252) -> pd.Series:
    """
    Self-constructed momentum factor (WML): each period, go long the
    top half of the universe by trailing momentum and short the bottom
    half, equal-weighted within each leg.

    The momentum signal is shifted by one period before being used to
    form the basket, to avoid look-ahead bias — the basket held during
    period t was decided using momentum known as of t-1.
    """
    asset_returns = simple_returns(prices)
    mom = momentum(prices, lookback_days).shift(1)

    factor_values = []
    for date in asset_returns.index:
        if date not in mom.index:
            factor_values.append(np.nan)
            continue

        row_mom = mom.loc[date].dropna()
        if len(row_mom) < 2:
            factor_values.append(np.nan)
            continue

        median = row_mom.median()
        long_assets = row_mom[row_mom >= median].index
        short_assets = row_mom[row_mom < median].index

        if len(short_assets) == 0 or len(long_assets) == 0:
            factor_values.append(0.0)
            continue

        long_return = asset_returns.loc[date, long_assets].mean()
        short_return = asset_returns.loc[date, short_assets].mean()
        factor_values.append(long_return - short_return)

    return pd.Series(factor_values, index=asset_returns.index, name="momentum_factor")


def run_factor_regression(
    strategy_returns: pd.Series,
    factor_returns: dict[str, pd.Series],
    risk_free_rate: float = 0.0,
    trading_days: int = TRADING_DAYS,
) -> dict:
    """
    Run a linear regression of strategy excess returns against one or
    more factor return series.

        strategy_excess_return_t = alpha + sum_i(beta_i * factor_i_t) + residual_t

    Returns annualized alpha, factor betas, R-squared, and annualized
    residual volatility.

    Assumption: standard OLS linear regression. Does not account for
    time-varying betas, autocorrelation-robust standard errors, or
    multicollinearity between factors — flagged as a known limitation.
    """
    rf_daily = risk_free_rate / trading_days

    combined = pd.concat(
        [strategy_returns.rename("strategy")] + [f.rename(name) for name, f in factor_returns.items()],
        axis=1, join="inner",
    ).dropna()

    if len(combined) < 30:
        raise ValueError(f"Only {len(combined)} overlapping observations — need at least 30 for a reliable regression.")

    y = (combined["strategy"] - rf_daily).values
    X = combined.drop(columns="strategy").values
    factor_names = list(factor_returns.keys())

    model = LinearRegression()
    model.fit(X, y)

    r_squared = float(model.score(X, y))
    predictions = model.predict(X)
    residuals = y - predictions
    residual_volatility = float(np.std(residuals) * np.sqrt(trading_days))

    # Intercept is a periodic (daily) alpha; annualize via compounding.
    alpha_annualized = float((1 + model.intercept_) ** trading_days - 1)

    betas = dict(zip(factor_names, model.coef_))

    return {
        "alpha": alpha_annualized,
        "betas": betas,
        "r_squared": r_squared,
        "residual_volatility": residual_volatility,
        "n_observations": len(combined),
    }