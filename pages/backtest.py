import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import plotly.graph_objects as go

from src.returns import simple_returns
from src.factors.momentum import LOOKBACK_DAYS, momentum
from src.factors.mean_reversion import zscore, rsi
from src.signals import top_n_momentum_signal, zscore_mean_reversion_signal, ma_crossover_signal, rsi_signal
from src.backtest.portfolio import equal_weight_positions, signal_weighted_positions, resample_rebalance
from src.backtest.engine import run_backtest
from src.backtest.metrics import compute_all_metrics
from src.ui import inject_theme

inject_theme()
st.title("Backtest")

if "strategy_config" not in st.session_state:
    st.warning("Configure a strategy on the **Strategy Builder** page first.")
    st.stop()

prices = st.session_state["prices"]
config = st.session_state["strategy_config"]

st.code(config.summary())

if st.button("Run Backtest"):
    asset_returns = simple_returns(prices)

    # --- Build raw signal from the configured strategy ---
    if config.signal_type == "momentum_topn":
        lookback_days = LOOKBACK_DAYS[config.signal_params["lookback"]]
        mom = momentum(prices, lookback_days)
        signal = top_n_momentum_signal(mom, n=config.signal_params["n"])
    elif config.signal_type == "zscore_mean_reversion":
        z = zscore(prices, window=config.signal_params["window"])
        signal = zscore_mean_reversion_signal(z, threshold=config.signal_params["threshold"], long_only=config.long_only)
    elif config.signal_type == "ma_crossover":
        signal = ma_crossover_signal(
            prices,
            short_window=config.signal_params["short_window"],
            long_window=config.signal_params["long_window"],
            long_only=config.long_only,
        )
    elif config.signal_type == "rsi":
        r = rsi(prices, window=config.signal_params["window"])
        signal = rsi_signal(
            r,
            oversold=config.signal_params["oversold"],
            overbought=config.signal_params["overbought"],
            long_only=config.long_only,
        )
    else:
        st.error(f"Unknown signal type: {config.signal_type}")
        st.stop()

    # --- Convert signal to positions ---
    if config.position_sizing == "equal_weight":
        positions = equal_weight_positions(signal)
    else:
        positions = signal_weighted_positions(signal)

    positions = resample_rebalance(positions, config.rebalance_frequency)

    # --- Run backtest (handles look-ahead-safe shifting internally) ---
    result = run_backtest(positions, asset_returns, transaction_cost_bps=config.transaction_cost_bps)

    net_returns = result["net_returns"]
    gross_returns = result["gross_returns"]
    equity_curve = result["equity_curve"]

    metrics = compute_all_metrics(net_returns)

    st.success("Backtest complete.")

    st.subheader("Performance Summary (Net of Costs)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Return", f"{metrics['total_return']:.2%}")
    c2.metric("CAGR", f"{metrics['cagr']:.2%}")
    c3.metric("Sharpe Ratio", f"{metrics['sharpe_ratio']:.2f}")
    c4.metric("Max Drawdown", f"{metrics['max_drawdown']:.2%}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Sortino Ratio", f"{metrics['sortino_ratio']:.2f}")
    c6.metric("Calmar Ratio", f"{metrics['calmar_ratio']:.2f}")
    c7.metric("Win Rate", f"{metrics['win_rate']:.2%}")
    c8.metric("Volatility", f"{metrics['annualized_volatility']:.2%}")

    st.subheader("Gross vs Net Returns")
    total_gross = (1 + gross_returns).prod() - 1
    total_costs = result["transaction_costs"].sum()
    g1, g2, g3 = st.columns(3)
    g1.metric("Gross Total Return", f"{total_gross:.2%}")
    g2.metric("Total Transaction Costs", f"{total_costs:.2%}")
    g3.metric("Net Total Return", f"{metrics['total_return']:.2%}")

    st.subheader("Equity Curve")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=equity_curve.index, y=equity_curve.values, mode="lines", name="Strategy (Net)"))
    gross_equity = (1 + gross_returns).cumprod()
    fig.add_trace(go.Scatter(x=gross_equity.index, y=gross_equity.values, mode="lines", name="Strategy (Gross)", line=dict(dash="dot")))
    fig.update_layout(title="Equity Curve: Gross vs Net of Costs", yaxis_title="Growth of $1", height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.session_state["backtest_result"] = result
    st.session_state["backtest_metrics"] = metrics