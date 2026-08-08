import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.risk import historical_var, historical_cvar, beta, alpha, tracking_error


def test_cvar_greater_than_var():
    returns = pd.Series([-0.10, -0.08, -0.05, -0.02, 0.0, 0.01, 0.02, 0.03, 0.04, 0.05])
    var_95 = historical_var(returns, 0.95)
    cvar_95 = historical_cvar(returns, 0.95)
    assert cvar_95 >= var_95


def test_beta_of_perfectly_correlated_series():
    dates = pd.bdate_range("2023-01-01", periods=100)
    benchmark = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 100), index=dates)
    strategy = benchmark * 2.0  # exactly 2x benchmark -> beta should be ~2.0
    b = beta(strategy, benchmark)
    assert abs(b - 2.0) < 1e-6


def test_alpha_zero_when_strategy_equals_benchmark():
    dates = pd.bdate_range("2023-01-01", periods=100)
    benchmark = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 100), index=dates)
    a = alpha(benchmark, benchmark)
    assert abs(a) < 1e-6


def test_tracking_error_zero_when_identical():
    dates = pd.bdate_range("2023-01-01", periods=100)
    returns = pd.Series(np.random.default_rng(0).normal(0.001, 0.01, 100), index=dates)
    te = tracking_error(returns, returns)
    assert abs(te) < 1e-9