import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.returns import simple_returns
from src.optimization import expected_returns_and_cov, equal_weight, min_volatility, max_sharpe, risk_aware_optimization
from src.ui import inject_theme

inject_theme()
st.title("Portfolio Optimization")

if "prices" not in st.session_state:
    st.warning("Load data on the **Data** page first.")
    st.stop()

prices = st.session_state["prices"]
tickers = st.session_state["tickers"]
returns = simple_returns(prices)

risk_free_rate = st.slider("Risk-free rate", 0.0, 0.10, 0.04, 0.005)
max_weight = st.slider("Max weight per asset", 0.1, 1.0, 1.0, 0.05)

if st.button("Run Optimization"):
    mean_returns, cov_matrix = expected_returns_and_cov(returns)

    eq = equal_weight(mean_returns, cov_matrix)
    min_vol = min_volatility(mean_returns, cov_matrix, max_weight)
    max_shp = max_sharpe(mean_returns, cov_matrix, risk_free_rate, max_weight)

    comparison_df = pd.DataFrame({
        "Equal Weight": [eq["return"], eq["volatility"], eq["sharpe"]],
        "Min Volatility": [min_vol["return"], min_vol["volatility"], min_vol["sharpe"]],
        "Max Sharpe": [max_shp["return"], max_shp["volatility"], max_shp["sharpe"]],
    }, index=["Return", "Volatility", "Sharpe Ratio"])

    st.subheader("Portfolio Comparison")
    display_df = comparison_df.astype(object).copy()
    display_df.loc["Return"] = display_df.loc["Return"].map(lambda x: f"{x:.2%}")
    display_df.loc["Volatility"] = display_df.loc["Volatility"].map(lambda x: f"{x:.2%}")
    display_df.loc["Sharpe Ratio"] = display_df.loc["Sharpe Ratio"].map(lambda x: f"{x:.2f}")
    st.dataframe(display_df, use_container_width=True)

    st.subheader("Allocation Comparison")
    alloc_df = pd.DataFrame({
        "Equal Weight": [eq["weights"][t] for t in tickers],
        "Min Volatility": [min_vol["weights"][t] for t in tickers],
        "Max Sharpe": [max_shp["weights"][t] for t in tickers],
    }, index=tickers)

    fig = go.Figure()
    for col in alloc_df.columns:
        fig.add_trace(go.Bar(name=col, x=alloc_df.index, y=alloc_df[col]))
    fig.update_layout(barmode="group", title="Weight Allocation by Strategy", yaxis_tickformat=".0%", height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.session_state["optimization_results"] = {"equal_weight": eq, "min_volatility": min_vol, "max_sharpe": max_shp}

st.divider()
st.subheader("Risk-Aware Optimization")
st.caption("Maximize return subject to an explicit volatility cap (risk budget).")

target_vol = st.slider("Target volatility cap (annualized)", 0.05, 0.60, 0.20, 0.01)
if st.button("Run Risk-Aware Optimization"):
    mean_returns, cov_matrix = expected_returns_and_cov(returns)
    try:
        result = risk_aware_optimization(mean_returns, cov_matrix, target_vol, max_weight)
        c1, c2, c3 = st.columns(3)
        c1.metric("Return", f"{result['return']:.2%}")
        c2.metric("Volatility", f"{result['volatility']:.2%}")
        c3.metric("Sharpe Ratio", f"{result['sharpe']:.2f}")
        st.bar_chart(pd.Series(result["weights"]))
    except (RuntimeError, ValueError) as e:
        st.error(str(e))