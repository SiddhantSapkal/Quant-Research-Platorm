"""
Walk-forward validation.

Splits the time series into successive, expanding (or rolling) train
windows each followed by an out-of-sample validation window — never
shuffled, since financial time series has serial dependence and
shuffling would itself introduce look-ahead bias into the split.

Example (expanding window):

    Train 2018-2021 -> Validate 2022
    Train 2018-2022 -> Validate 2023
    Train 2018-2023 -> Validate 2024

This does NOT prove a strategy is robust — it's a diagnostic that
reveals whether performance degrades out-of-sample, which is evidence
of overfitting if the gap is large. Passing walk-forward validation is
necessary, not sufficient.
"""

from __future__ import annotations
import pandas as pd
from dataclasses import dataclass


@dataclass
class WalkForwardWindow:
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    validation_start: pd.Timestamp
    validation_end: pd.Timestamp


def generate_walk_forward_windows(
    dates: pd.DatetimeIndex,
    train_years: int = 3,
    validation_years: int = 1,
    expanding: bool = True,
) -> list[WalkForwardWindow]:
    """
    Generate a sequence of train/validation windows across the full
    date range.

    expanding=True: training window grows each iteration (uses all
        history up to that point).
    expanding=False: training window is a fixed rolling length.
    """
    if len(dates) == 0:
        return []

    start = dates.min()
    end = dates.max()

    windows = []
    train_start = start
    train_end = start + pd.DateOffset(years=train_years)

    while True:
        validation_end = train_end + pd.DateOffset(years=validation_years)
        if train_end >= end:
            break

        actual_validation_end = min(validation_end, end)
        windows.append(WalkForwardWindow(
            train_start=train_start,
            train_end=train_end,
            validation_start=train_end,
            validation_end=actual_validation_end,
        ))

        if validation_end >= end:
            break

        if not expanding:
            train_start = train_start + pd.DateOffset(years=validation_years)
        train_end = train_end + pd.DateOffset(years=validation_years)

    return windows


def slice_window(returns: pd.Series, window: WalkForwardWindow, phase: str) -> pd.Series:
    """
    Extract the train or validation slice of a returns series for a
    given window.

    phase: "train" | "validation"
    """
    if phase == "train":
        mask = (returns.index >= window.train_start) & (returns.index < window.train_end)
    elif phase == "validation":
        mask = (returns.index >= window.validation_start) & (returns.index < window.validation_end)
    else:
        raise ValueError("phase must be 'train' or 'validation'")
    return returns[mask]