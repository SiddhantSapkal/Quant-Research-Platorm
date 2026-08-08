import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import plotly.graph_objects as go

from src.data_loader import fetch_adjusted_close
from src.returns import simple_returns
from src.risk import (
    historical_var, historical_cvar, downside_deviation, beta, alpha,
    tracking_error, correlation_with_benchmark, rolling_beta, rolling_sharpe,
)
from src.ui import inject_theme

inject_theme()
st.title("Risk & Benchmark Comparison")

if "backtest_result" not in st.session_state:
    st.warning("Run a backtest on the **Backtest** page first.")
    st.stop()

net_returns = st.session_state["backtest_result"]["net_returns"]

st.subheader("Standalone Risk Metrics")
confidence = st.selectbox("VaR/CVaR Confidence", [0.95, 0.99], index=0)

var_val = historical_var(net_returns, confidence)
cvar_val = historical_cvar(net_returns, confidence)
dd = downside_deviation(net_returns)

c1, c2, c3 = st.columns(3)
c1.metric(f"VaR ({confidence:.0%}, 1-day)", f"{var_val:.2%}")
c2.metric(f"CVaR ({confidence:.0%}, 1-day)", f"{cvar_val:.2%}")
c3.metric("Downside Deviation (ann.)", f"{dd:.2%}")

st.divider()
st.subheader("Benchmark Comparison")

benchmark_ticker = st.text_input("Benchmark ticker", "SPY")
start = net_returns.index.min().strftime("%Y-%m-%d")
end = net_returns.index.max().strftime("%Y-%m-%d")

if st.button("Compare to Benchmark"):
    try:
        benchmark_prices = fetch_adjusted_close([benchmark_ticker], start, end)
        benchmark_returns = simple_returns(benchmark_prices)[benchmark_ticker]

        b = beta(net_returns, benchmark_returns)
        a = alpha(net_returns, benchmark_returns)
        te = tracking_error(net_returns, benchmark_returns)
        corr = correlation_with_benchmark(net_returns, benchmark_returns)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Beta", f"{b:.2f}")
        c2.metric("Alpha (ann.)", f"{a:.2%}")
        c3.metric("Tracking Error", f"{te:.2%}")
        c4.metric("Correlation", f"{corr:.2f}")

        st.subheader("Equity Curve: Strategy vs Benchmark")
        strategy_equity = (1 + net_returns).cumprod()
        benchmark_equity = (1 + benchmark_returns).cumprod()

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=strategy_equity.index, y=strategy_equity.values, mode="lines", name="Strategy"))
        fig.add_trace(go.Scatter(x=benchmark_equity.index, y=benchmark_equity.values, mode="lines", name=benchmark_ticker))
        fig.update_layout(title="Strategy vs Benchmark", yaxis_title="Growth of $1", height=450)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Rolling Sharpe (63-day)")
        rs = rolling_sharpe(net_returns, window=63)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=rs.index, y=rs.values, mode="lines", name="Rolling Sharpe"))
        fig2.update_layout(height=350)
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Rolling Beta (63-day)")
        rb = rolling_beta(net_returns, benchmark_returns, window=63)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(x=rb.index, y=rb.values, mode="lines", name="Rolling Beta"))
        fig3.update_layout(height=350)
        st.plotly_chart(fig3, use_container_width=True)

    except ValueError as e:
        st.error(str(e))