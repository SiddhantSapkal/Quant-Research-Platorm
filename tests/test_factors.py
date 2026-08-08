import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.factors.momentum import momentum
from src.factors.mean_reversion import zscore, rsi
from src.factors.factor_engine import compute_factor, AVAILABLE_FACTORS
from src.signals import threshold_signal, top_n_momentum_signal


def _synthetic_prices():
    dates = pd.bdate_range("2023-01-01", periods=300)
    rng = np.random.default_rng(0)
    data = {
        "A": 100 * (1 + rng.normal(0.0005, 0.01, 300)).cumprod(),
        "B": 100 * (1 + rng.normal(0.0003, 0.015, 300)).cumprod(),
        "C": 100 * (1 + rng.normal(0.0008, 0.02, 300)).cumprod(),
    }
    return pd.DataFrame(data, index=dates)


def test_momentum_basic():
    prices = pd.DataFrame({"A": [100, 105, 110, 121]})
    mom = momentum(prices, lookback_days=1)
    np.testing.assert_allclose(mom["A"].dropna().values, [0.05, 0.047619, 0.1], rtol=1e-4)


def test_zscore_shape():
    prices = _synthetic_prices()
    z = zscore(prices, window=20)
    assert z.shape == prices.shape


def test_rsi_range():
    prices = _synthetic_prices()
    r = rsi(prices, window=14)
    valid = r.dropna()
    assert (valid >= 0).all().all()
    assert (valid <= 100).all().all()


def test_compute_factor_all_names_run():
    prices = _synthetic_prices()
    for name in AVAILABLE_FACTORS:
        result = compute_factor(name, prices)
        assert isinstance(result, pd.DataFrame)


def test_threshold_signal_values():
    factor = pd.DataFrame({"A": [0.1, -0.1, 0.05]})
    signal = threshold_signal(factor, buy_threshold=0.03, sell_threshold=-0.03, long_only=False)
    assert signal["A"].tolist() == [1, -1, 1]


def test_top_n_momentum_signal_sums_to_one():
    momentum_factor = pd.DataFrame({
        "A": [0.10, 0.05],
        "B": [0.08, 0.20],
        "C": [0.01, 0.02],
    })
    signal = top_n_momentum_signal(momentum_factor, n=2)
    row_sums = signal.sum(axis=1)
    np.testing.assert_allclose(row_sums.values, [1.0, 1.0], rtol=1e-6)