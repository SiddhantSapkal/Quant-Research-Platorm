import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_validation import validate_price_data


def test_basic_report_keys():
    dates = pd.bdate_range("2023-01-01", periods=100)
    prices = pd.DataFrame({"A": np.linspace(100, 120, 100)}, index=dates)
    report = validate_price_data(prices)

    expected_keys = {
        "n_observations", "n_assets", "date_range", "missing_values",
        "missing_by_asset", "duplicate_rows", "missing_trading_days",
        "extreme_return_count", "extreme_return_threshold",
        "inferred_frequency", "warnings",
    }
    assert expected_keys.issubset(report.keys())
    assert report["n_observations"] == 100
    assert report["n_assets"] == 1


def test_missing_values_detected():
    dates = pd.bdate_range("2023-01-01", periods=50)
    prices = pd.DataFrame({"A": np.linspace(100, 110, 50)}, index=dates)
    prices.iloc[5, 0] = np.nan
    report = validate_price_data(prices)
    assert report["missing_values"] == 1
    assert any("missing values" in w for w in report["warnings"])


def test_extreme_returns_flagged():
    dates = pd.bdate_range("2023-01-01", periods=10)
    prices = pd.DataFrame({"A": [100, 100, 100, 100, 100, 50, 50, 50, 50, 50]}, index=dates)
    report = validate_price_data(prices, extreme_return_threshold=0.20)
    assert report["extreme_return_count"] >= 1


def test_small_sample_warning():
    dates = pd.bdate_range("2023-01-01", periods=20)
    prices = pd.DataFrame({"A": np.linspace(100, 105, 20)}, index=dates)
    report = validate_price_data(prices)
    assert any("small" in w.lower() for w in report["warnings"])