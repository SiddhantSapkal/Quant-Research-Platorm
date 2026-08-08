import pandas as pd
import numpy as np
import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.validation.walk_forward import generate_walk_forward_windows, slice_window
from src.diagnostics import in_sample_vs_out_of_sample_gap, sample_size_diagnostic


def test_windows_are_chronological():
    dates = pd.bdate_range("2015-01-01", "2024-01-01")
    windows = generate_walk_forward_windows(dates, train_years=2, validation_years=1)

    assert len(windows) > 0
    for w in windows:
        assert w.train_start < w.train_end
        assert w.validation_start == w.train_end
        assert w.validation_end > w.validation_start


def test_windows_never_overlap_train_into_future_validation():
    """
    The train window must never extend past its own validation start —
    i.e. no window trains on data from its own future validation period.
    """
    dates = pd.bdate_range("2015-01-01", "2024-01-01")
    windows = generate_walk_forward_windows(dates, train_years=2, validation_years=1)

    for w in windows:
        assert w.train_end <= w.validation_start


def test_expanding_window_grows():
    dates = pd.bdate_range("2015-01-01", "2024-01-01")
    windows = generate_walk_forward_windows(dates, train_years=2, validation_years=1, expanding=True)

    if len(windows) >= 2:
        train_length_0 = windows[0].train_end - windows[0].train_start
        train_length_1 = windows[1].train_end - windows[1].train_start
        assert train_length_1 > train_length_0


def test_slice_window_train_excludes_validation():
    dates = pd.bdate_range("2015-01-01", "2020-01-01")
    returns = pd.Series(np.random.default_rng(0).normal(0, 0.01, len(dates)), index=dates)
    windows = generate_walk_forward_windows(dates, train_years=2, validation_years=1)

    w = windows[0]
    train_slice = slice_window(returns, w, "train")
    validation_slice = slice_window(returns, w, "validation")

    assert train_slice.index.max() < validation_slice.index.min()


def test_overfitting_gap_flagged():
    result = in_sample_vs_out_of_sample_gap(in_sample_sharpe=2.0, out_of_sample_sharpe=0.5)
    assert result["flagged"] is True


def test_overfitting_gap_not_flagged():
    result = in_sample_vs_out_of_sample_gap(in_sample_sharpe=1.0, out_of_sample_sharpe=0.9)
    assert result["flagged"] is False


def test_sample_size_diagnostic():
    small = sample_size_diagnostic(n_observations=50)
    large = sample_size_diagnostic(n_observations=500)
    assert small["flagged"] is True
    assert large["flagged"] is False