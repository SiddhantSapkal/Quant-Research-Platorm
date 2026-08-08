"""
Portfolio optimization: Equal Weight, Minimum Volatility, Maximum Sharpe,
and a risk-aware (volatility-capped) variant.

Uses scipy.optimize (SLSQP) for exact constrained solutions, consistent
with standard Markowitz mean-variance optimization.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.optimize import minimize


def expected_returns_and_cov(returns: pd.DataFrame, trading_days: int = 252) -> tuple[pd.Series, pd.DataFrame]:
    """Annualized expected returns (historical mean) and covariance matrix."""
    mean_returns = returns.mean() * trading_days
    cov_matrix = returns.cov() * trading_days
    return mean_returns, cov_matrix


def _portfolio_volatility(weights: np.ndarray, cov_matrix: np.ndarray) -> float:
    return np.sqrt(weights.T @ cov_matrix @ weights)


def _portfolio_return(weights: np.ndarray, mean_returns: np.ndarray) -> float:
    return weights @ mean_returns


def _negative_sharpe(weights: np.ndarray, mean_returns: np.ndarray, cov_matrix: np.ndarray, risk_free_rate: float) -> float:
    ret = _portfolio_return(weights, mean_returns)
    vol = _portfolio_volatility(weights, cov_matrix)
    return -(ret - risk_free_rate) / vol


def equal_weight(mean_returns: pd.Series, cov_matrix: pd.DataFrame) -> dict:
    """Naive 1/N allocation — the standard baseline to beat."""
    n = len(mean_returns)
    weights = np.repeat(1 / n, n)
    return _package_result(weights, mean_returns, cov_matrix)


def min_volatility(mean_returns: pd.Series, cov_matrix: pd.DataFrame, max_weight: float = 1.0) -> dict:
    """Exact minimum-volatility long-only portfolio."""
    n = len(mean_returns)
    init_guess = np.repeat(1 / n, n)
    bounds = tuple((0, max_weight) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)

    result = minimize(
        _portfolio_volatility, init_guess, args=(cov_matrix.values,),
        method="SLSQP", bounds=bounds, constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    return _package_result(result.x, mean_returns, cov_matrix)


def max_sharpe(mean_returns: pd.Series, cov_matrix: pd.DataFrame, risk_free_rate: float = 0.0, max_weight: float = 1.0) -> dict:
    """Exact maximum Sharpe ratio (tangency) portfolio."""
    n = len(mean_returns)
    init_guess = np.repeat(1 / n, n)
    bounds = tuple((0, max_weight) for _ in range(n))
    constraints = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)

    result = minimize(
        _negative_sharpe, init_guess,
        args=(mean_returns.values, cov_matrix.values, risk_free_rate),
        method="SLSQP", bounds=bounds, constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    return _package_result(result.x, mean_returns, cov_matrix)



def risk_aware_optimization(
    mean_returns: pd.Series, cov_matrix: pd.DataFrame,
    target_volatility: float, max_weight: float = 1.0,
) -> dict:
    """
    Maximize return subject to an explicit volatility CAP — useful when a
    researcher wants the best return achievable without exceeding a
    stated risk budget, rather than optimizing Sharpe unconstrained.
    """
    n = len(mean_returns)
    bounds = tuple((0, max_weight) for _ in range(n))

    # First check feasibility: the target can't be below the minimum
    # achievable portfolio volatility, or no solution exists.
    min_vol_result = min_volatility(mean_returns, cov_matrix, max_weight)
    if target_volatility < min_vol_result["volatility"]:
        raise ValueError(
            f"Target volatility ({target_volatility:.2%}) is below the minimum "
            f"achievable portfolio volatility ({min_vol_result['volatility']:.2%}). "
            f"Raise the target volatility cap."
        )

    # Start the search from the min-volatility portfolio — a feasible
    # point — rather than equal-weight, which may sit outside the
    # feasible region and cause SLSQP line-search failures.
    init_guess = np.array([min_vol_result["weights"][t] for t in mean_returns.index])

    def negative_return(w):
        return -_portfolio_return(w, mean_returns.values)

    constraints = (
        {"type": "eq", "fun": lambda w: np.sum(w) - 1},
        {"type": "ineq", "fun": lambda w: target_volatility - _portfolio_volatility(w, cov_matrix.values)},
    )

    result = minimize(
        negative_return, init_guess,
        method="SLSQP", bounds=bounds, constraints=constraints,
        options={"maxiter": 500, "ftol": 1e-9},
    )
    if not result.success:
        raise RuntimeError(f"Optimization failed: {result.message}")

    return _package_result(result.x, mean_returns, cov_matrix)


def _package_result(weights: np.ndarray, mean_returns: pd.Series, cov_matrix: pd.DataFrame) -> dict:
    ret = _portfolio_return(weights, mean_returns.values)
    vol = _portfolio_volatility(weights, cov_matrix.values)
    sharpe = ret / vol if vol > 0 else 0.0
    return {
        "weights": dict(zip(mean_returns.index, weights)),
        "return": float(ret),
        "volatility": float(vol),
        "sharpe": float(sharpe),
    }