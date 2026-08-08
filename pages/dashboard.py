import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

from src.ui import inject_theme
from src.visualization import equity_curve_chart, drawdown_chart

st.title("Research Dashboard")
inject_theme()

if "backtest_result" not in st.session_state:
    st.info("Load data, build a strategy, and run a backtest to populate the dashboard.")
    st.stop()

result = st.session_state["backtest_result"]
metrics = st.session_state.get("backtest_metrics", {})
config = st.session_state.get("strategy_config")

if config:
    st.caption(f"Strategy: **{config.name}** — {config.signal_type}")

net_returns = result["net_returns"]

st.subheader("Key Metrics")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Return", f"{metrics.get('total_return', 0):.2%}")
c2.metric("CAGR", f"{metrics.get('cagr', 0):.2%}")
c3.metric("Sharpe Ratio", f"{metrics.get('sharpe_ratio', 0):.2f}")
c4.metric("Max Drawdown", f"{metrics.get('max_drawdown', 0):.2%}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Sortino Ratio", f"{metrics.get('sortino_ratio', 0):.2f}")
c6.metric("Calmar Ratio", f"{metrics.get('calmar_ratio', 0):.2f}")
c7.metric("Win Rate", f"{metrics.get('win_rate', 0):.2%}")
c8.metric("Volatility", f"{metrics.get('annualized_volatility', 0):.2%}")

st.plotly_chart(equity_curve_chart(result["equity_curve"]), use_container_width=True)
st.plotly_chart(drawdown_chart(net_returns), use_container_width=True)

st.info(
    "⚠️ This Quant Research Platform is an educational and quantitative research tool. "
    "Backtested performance is hypothetical and does not guarantee future results. "
    "Results may be affected by transaction costs, slippage, liquidity constraints, "
    "survivorship bias, look-ahead bias, data quality, and model assumptions. "
    "Nothing in this application constitutes investment advice."
)