import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from src.data_loader import fetch_adjusted_close
from src.returns import simple_returns
from src.factor_model import construct_market_factor, construct_momentum_factor, run_factor_regression
from src.attribution import asset_contribution_timeseries, total_asset_contribution, contribution_to_risk

from src.ui import inject_theme

inject_theme()
st.title("Performance Attribution")

if "backtest_result" not in st.session_state:
    st.warning("Run a backtest on the **Backtest** page first.")
    st.stop()

result = st.session_state["backtest_result"]
net_returns = result["net_returns"]
positions_used = result["positions_used"]
prices = st.session_state["prices"]
asset_returns = simple_returns(prices)

st.subheader("Asset-Level Attribution")

contribution_df = asset_contribution_timeseries(positions_used, asset_returns)
total_contribution = total_asset_contribution(contribution_df)

fig = go.Figure(go.Bar(
    x=total_contribution.index, y=total_contribution.values,
    marker_color=[COLORS["gain"] if v >= 0 else COLORS["loss"] for v in total_contribution.values],
))
fig.update_layout(title="Total Contribution to Return by Asset", yaxis_tickformat=".1%", height=400)
st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Contribution is calculated as position weight × realized return, summed over time. "
    "This is an additive approximation — it won't sum exactly to the compounded total "
    "return, which is a standard simplification for readability."
)

st.subheader("Contribution to Risk (Volatility)")
risk_contrib = contribution_to_risk(positions_used, asset_returns)
fig2 = go.Figure(go.Bar(x=risk_contrib.index, y=risk_contrib.values, marker_color=COLORS["factor"]))
fig2.update_layout(title="% Contribution to Strategy Volatility", yaxis_tickformat=".1%", height=400)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("Cumulative Contribution Over Time")
cumulative_contribution = contribution_df.cumsum()
fig3 = go.Figure()
for col in cumulative_contribution.columns:
    fig3.add_trace(go.Scatter(x=cumulative_contribution.index, y=cumulative_contribution[col], mode="lines", name=col, stackgroup="one"))
fig3.update_layout(title="Cumulative Asset Contribution (Stacked)", height=450)
st.plotly_chart(fig3, use_container_width=True)

st.divider()
st.subheader("Factor Regression")

benchmark_ticker = st.text_input("Benchmark ticker (for market factor)", "SPY")
risk_free_rate = st.slider("Risk-free rate", 0.0, 0.10, 0.04, 0.005)
include_momentum_factor = st.checkbox("Include self-constructed momentum factor", value=True)

if st.button("Run Factor Regression"):
    try:
        start = net_returns.index.min().strftime("%Y-%m-%d")
        end = net_returns.index.max().strftime("%Y-%m-%d")
        benchmark_prices = fetch_adjusted_close([benchmark_ticker], start, end)
        benchmark_returns = simple_returns(benchmark_prices)[benchmark_ticker]

        factors = {"market": construct_market_factor(benchmark_returns, risk_free_rate)}

        if include_momentum_factor:
            factors["momentum"] = construct_momentum_factor(prices, lookback_days=252)

        reg_result = run_factor_regression(net_returns, factors, risk_free_rate)

        st.subheader("Factor Exposure")
        c1, c2, c3 = st.columns(3)
        c1.metric("Alpha (annualized)", f"{reg_result['alpha']:.2%}")
        c2.metric("R-squared", f"{reg_result['r_squared']:.2f}")
        c3.metric("Residual Volatility", f"{reg_result['residual_volatility']:.2%}")

        beta_df = pd.DataFrame(reg_result["betas"].items(), columns=["Factor", "Beta"])
        st.dataframe(beta_df.style.format({"Beta": "{:.2f}"}), use_container_width=True)

        fig4 = go.Figure(go.Bar(x=beta_df["Factor"], y=beta_df["Beta"], marker_color="#00E5C7"))
        fig4.update_layout(title="Factor Exposures (Betas)", height=350)
        st.plotly_chart(fig4, use_container_width=True)

        st.caption(
            f"Regression based on {reg_result['n_observations']} overlapping observations. "
            "R-squared indicates how much of strategy return variance is explained by the "
            "included factors — a low R-squared means most of the strategy's behavior is "
            "unexplained by these factors (could be genuine alpha, could be omitted factors, "
            "or could be noise)."
        )

    except ValueError as e:
        st.error(str(e))