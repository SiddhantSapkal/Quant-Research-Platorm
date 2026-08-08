"""
Market data ingestion layer.
Responsible ONLY for fetching and cleaning raw OHLCV data.
No research logic, no UI code here.
"""

from __future__ import annotations
import pandas as pd
import yfinance as yf


def fetch_ohlcv(tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    """
    Fetch OHLCV data for each ticker individually.

    Returns:
        dict mapping ticker -> DataFrame with columns
        [Open, High, Low, Close, Volume], index = dates.

    Raises:
        ValueError: if no valid data could be retrieved for ANY ticker.
    """
    if not tickers:
        raise ValueError("No tickers provided.")

    result: dict[str, pd.DataFrame] = {}
    failed: list[str] = []

    for ticker in tickers:
        try:
            raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
            if raw.empty:
                failed.append(ticker)
                continue

            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna(how="all")
            result[ticker] = raw

        except Exception:
            failed.append(ticker)

    if not result:
        raise ValueError(f"Could not retrieve data for any tickers: {tickers}")

    if failed:
        # Non-fatal: caller/UI layer decides how to warn the user.
        result["_failed_tickers"] = failed  # type: ignore[assignment]

    return result


def fetch_adjusted_close(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """
    Convenience wrapper: fetch just adjusted close prices as a single
    wide DataFrame, columns = tickers.
    """
    ohlcv = fetch_ohlcv(tickers, start, end)
    failed = ohlcv.pop("_failed_tickers", [])

    prices = pd.DataFrame({t: df["Close"] for t, df in ohlcv.items()})
    prices = prices.dropna(how="all")

    if prices.empty:
        raise ValueError("No adjusted close data could be assembled.")

    return prices


def load_csv(filepath: str, date_column: str = "Date") -> pd.DataFrame:
    """
    Load a user-supplied CSV dataset for custom research universes.
    Expects a date column and one or more price columns.
    """
    df = pd.read_csv(filepath, parse_dates=[date_column])
    df = df.set_index(date_column).sort_index()
    return df