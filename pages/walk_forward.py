import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.returns import simple_returns
from src.factors.momentum import LOOKBACK_DAYS, momentum
from src.factors.mean_reversion import zscore, rsi
from src.signals import top_n_momentum_signal, zscore_mean_reversion_signal, ma_crossover_signal, rsi_signal
from src.backtest.portfolio import equal_weight_positions, signal_weighted_positions, resample_rebalance
from src.backtest.engine import run_backtest
from src.backtest.metrics import compute_all_metrics, sharpe_ratio
from src.validation.walk_forward import generate_walk_forward_windows, slice_window
from src.diagnostics import in_sample_vs_out_of_sample_gap, sample_size_diagnostic, STANDARD_WARNINGS

st.title("Walk-Forward Validation")

for w in STANDARD_WARNINGS:
    st.info(w)

if "strategy_config" not in st.session_state:
    st.warning("Configure a strategy on the **Strategy Builder** page first.")
    st.stop()

prices = st.session_state["prices"]
config = st.session_state["strategy_config"]

st.code(config.summary())

col1, col2, col3 = st.columns(3)
with col1:
    train_years = st.number_input("Train window (years)", min_value=1, max_value=10, value=2)
with col2:
    validation_years = st.number_input("Validation window (years)", min_value=1, max_value=5, value=1)
with col3:
    expanding = st.checkbox("Expanding window", value=True)


def _build_signal(prices_slice: pd.DataFrame) -> pd.DataFrame:
    """Rebuild the configured signal on a given price slice."""
    if config.signal_type == "momentum_topn":
        lookback_days = LOOKBACK_DAYS[config.signal_params["lookback"]]
        mom = momentum(prices_slice, lookback_days)
        return top_n_momentum_signal(mom, n=config.signal_params["n"])
    elif config.signal_type == "zscore_mean_reversion":
        z = zscore(prices_slice, window=config.signal_params["window"])
        return zscore_mean_reversion_signal(z, threshold=config.signal_params["threshold"], long_only=config.long_only)
    elif config.signal_type == "ma_crossover":
        return ma_crossover_signal(
            prices_slice, short_window=config.signal_params["short_window"],
            long_window=config.signal_params["long_window"], long_only=config.long_only,
        )
    elif config.signal_type == "rsi":
        r = rsi(prices_slice, window=config.signal_params["window"])
        return rsi_signal(r, oversold=config.signal_params["oversold"], overbought=config.signal_params["overbought"], long_only=config.long_only)
    raise ValueError(f"Unknown signal type: {config.signal_type}")


def _run_strategy_on_slice(prices_slice: pd.DataFrame) -> pd.Series:
    """Full pipeline: signal -> positions -> backtest -> net returns."""
    asset_returns = simple_returns(prices_slice)
    signal = _build_signal(prices_slice)
    positions = equal_weight_positions(signal) if config.position_sizing == "equal_weight" else signal_weighted_positions(signal)
    positions = resample_rebalance(positions, config.rebalance_frequency)
    result = run_backtest(positions, asset_returns, transaction_cost_bps=config.transaction_cost_bps)
    return result["net_returns"]


if st.button("Run Walk-Forward Validation"):
    windows = generate_walk_forward_windows(prices.index, train_years, validation_years, expanding)

    if not windows:
        st.error("Not enough data to generate any walk-forward windows. Try a shorter train/validation window or load more history.")
        st.stop()

    rows = []
    all_oos_returns = []

    for i, window in enumerate(windows):
        train_prices = prices[(prices.index >= window.train_start) & (prices.index < window.train_end)]
        validation_prices = prices[(prices.index >= window.validation_start) & (prices.index < window.validation_end)]

        if len(train_prices) < 30 or len(validation_prices) < 5:
            continue

        try:
            train_returns = _run_strategy_on_slice(train_prices)
            validation_returns = _run_strategy_on_slice(validation_prices)
        except Exception as e:
            st.warning(f"Window {i+1} skipped due to error: {e}")
            continue

        train_sharpe = sharpe_ratio(train_returns)
        val_sharpe = sharpe_ratio(validation_returns)

        rows.append({
            "Window": i + 1,
            "Train Period": f"{window.train_start.date()} to {window.train_end.date()}",
            "Validation Period": f"{window.validation_start.date()} to {window.validation_end.date()}",
            "In-Sample Sharpe": train_sharpe,
            "Out-of-Sample Sharpe": val_sharpe,
        })

        all_oos_returns.append(validation_returns)

    if not rows:
        st.error("No valid windows produced enough data to backtest. Try shorter windows or a longer date range.")
        st.stop()

    results_df = pd.DataFrame(rows)
    st.subheader("Walk-Forward Results")
    display_df = results_df.astype(object).copy()
    display_df["In-Sample Sharpe"] = display_df["In-Sample Sharpe"].map(lambda x: f"{x:.2f}")
    display_df["Out-of-Sample Sharpe"] = display_df["Out-of-Sample Sharpe"].map(lambda x: f"{x:.2f}")
    st.dataframe(display_df, use_container_width=True)

    avg_in_sample = results_df["In-Sample Sharpe"].mean()
    avg_oos = results_df["Out-of-Sample Sharpe"].mean()

    st.subheader("Overfitting Diagnostics")
    gap_check = in_sample_vs_out_of_sample_gap(avg_in_sample, avg_oos)
    if gap_check["flagged"]:
        st.warning(gap_check["message"])
    else:
        st.success(gap_check["message"])

    combined_oos_returns = pd.concat(all_oos_returns)
    sample_check = sample_size_diagnostic(len(combined_oos_returns))
    if sample_check["flagged"]:
        st.warning(sample_check["message"])

    st.subheader("Combined Out-of-Sample Equity Curve")
    oos_equity = (1 + combined_oos_returns).cumprod()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=oos_equity.index, y=oos_equity.values, mode="lines", name="Out-of-Sample Equity"))
    fig.update_layout(title="Out-of-Sample Equity Curve (stitched across all validation windows)", height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("In-Sample vs Out-of-Sample Sharpe by Window")
    fig2 = go.Figure()
    fig2.add_trace(go.Bar(x=results_df["Window"], y=results_df["In-Sample Sharpe"], name="In-Sample"))
    fig2.add_trace(go.Bar(x=results_df["Window"], y=results_df["Out-of-Sample Sharpe"], name="Out-of-Sample"))
    fig2.update_layout(barmode="group", title="Sharpe Ratio: In-Sample vs Out-of-Sample", height=400)
    st.plotly_chart(fig2, use_container_width=True)

st.divider()
st.subheader("Parameter Sensitivity")
st.caption("Tests whether performance is stable across nearby parameter choices, or a lucky artifact of one specific value.")

if config.signal_type == "momentum_topn":
    test_lookbacks = st.multiselect("Lookbacks to test", ["1m", "3m", "6m", "12m"], default=["3m", "6m", "12m"])

    if st.button("Run Parameter Sensitivity") and test_lookbacks:
        from src.diagnostics import parameter_sensitivity_diagnostic

        sens_rows = []
        for lb in test_lookbacks:
            lookback_days = LOOKBACK_DAYS[lb]
            mom = momentum(prices, lookback_days)
            signal = top_n_momentum_signal(mom, n=config.signal_params["n"])
            positions = equal_weight_positions(signal)
            positions = resample_rebalance(positions, config.rebalance_frequency)
            asset_returns = simple_returns(prices)
            result = run_backtest(positions, asset_returns, transaction_cost_bps=config.transaction_cost_bps)
            metrics = compute_all_metrics(result["net_returns"])
            sens_rows.append({"lookback": lb, "cagr": metrics["cagr"], "sharpe": metrics["sharpe_ratio"], "max_drawdown": metrics["max_drawdown"]})

        sens_df = pd.DataFrame(sens_rows)
        st.dataframe(sens_df.style.format({"cagr": "{:.2%}", "sharpe": "{:.2f}", "max_drawdown": "{:.2%}"}))

        sens_check = parameter_sensitivity_diagnostic(sens_df, metric_col="sharpe")
        if sens_check["flagged"]:
            st.warning(sens_check["message"])
        else:
            st.success(sens_check["message"])

        fig3 = go.Figure(go.Bar(x=sens_df["lookback"], y=sens_df["sharpe"]))
        fig3.update_layout(title="Sharpe Ratio by Momentum Lookback", height=400)
        st.plotly_chart(fig3, use_container_width=True)
else:
    st.caption("Parameter sensitivity testing is currently implemented for momentum_topn strategies. Other signal types can be added the same way.")