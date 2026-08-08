import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

from src.ui import inject_theme
from src.tear_sheet import build_tear_sheet_data
from src.visualization import equity_curve_chart, drawdown_chart, monthly_returns_heatmap, rolling_metric_chart
from src.risk import rolling_sharpe
from src.attribution import asset_contribution_timeseries, total_asset_contribution
from src.returns import simple_returns

st.title("Tear Sheet")
inject_theme()

if "backtest_result" not in st.session_state:
    st.warning("Run a backtest on the **Backtest** page first.")
    st.stop()

result = st.session_state["backtest_result"]
net_returns = result["net_returns"]
positions_used = result["positions_used"]
prices = st.session_state["prices"]
config = st.session_state.get("strategy_config")

data = build_tear_sheet_data(net_returns, positions_used)

if config:
    st.subheader(config.name)
    st.caption(config.summary().replace("\n", " | "))

st.markdown("### Performance")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Return", f"{data['performance']['total_return']:.2%}")
c2.metric("CAGR", f"{data['performance']['cagr']:.2%}")
c3.metric("Sharpe", f"{data['performance']['sharpe_ratio']:.2f}")
c4.metric("Sortino", f"{data['performance']['sortino_ratio']:.2f}")
c5.metric("Calmar", f"{data['performance']['calmar_ratio']:.2f}")

st.markdown("### Risk")
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Volatility", f"{data['risk']['annualized_volatility']:.2%}")
c2.metric("Max Drawdown", f"{data['risk']['max_drawdown']:.2%}")
c3.metric("VaR (95%)", f"{data['risk']['var']:.2%}")
c4.metric("CVaR (95%)", f"{data['risk']['cvar']:.2%}")
c5.metric("Worst Day", f"{data['risk']['worst_day']:.2%}")

st.markdown("### Trading")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Win Rate", f"{data['trading']['win_rate']:.2%}")
c2.metric("Profit Factor", f"{data['trading']['profit_factor']:.2f}")
c3.metric("Annualized Turnover", f"{data['trading']['annualized_turnover']:.1f}x")
c4.metric("Number of Trades", data['trading']['n_trades'])

st.markdown("### Visuals")
st.plotly_chart(equity_curve_chart(result["equity_curve"]), use_container_width=True)
st.plotly_chart(drawdown_chart(net_returns), use_container_width=True)
st.plotly_chart(monthly_returns_heatmap(net_returns), use_container_width=True)

rs = rolling_sharpe(net_returns, window=63)
st.plotly_chart(rolling_metric_chart(rs, "Rolling Sharpe (63-day)"), use_container_width=True)

st.markdown("### Attribution")
asset_returns = simple_returns(prices)
contribution_df = asset_contribution_timeseries(positions_used, asset_returns)
total_contribution = total_asset_contribution(contribution_df)
st.bar_chart(total_contribution)

st.info(
    "⚠️ This Quant Research Platform is an educational and quantitative research tool. "
    "Backtested performance is hypothetical and does not guarantee future results. "
    "Results may be affected by transaction costs, slippage, liquidity constraints, "
    "survivorship bias, look-ahead bias, data quality, and model assumptions. "
    "Nothing in this application constitutes investment advice."
)