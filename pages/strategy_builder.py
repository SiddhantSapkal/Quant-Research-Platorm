import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st

from src.strategy import StrategyConfig
from src.ui import inject_theme

inject_theme()
st.title("Strategy Builder")

if "tickers" not in st.session_state:
    st.warning("Load data on the **Data** page first.")
    st.stop()

tickers = st.session_state["tickers"]

st.write("Configure a reproducible strategy definition. This gets used by the Backtest page (next phase).")

name = st.text_input("Strategy name", "12M Momentum Top-2")

signal_type = st.selectbox(
    "Signal type",
    ["momentum_topn", "zscore_mean_reversion", "ma_crossover", "rsi"],
)

signal_params = {}
if signal_type == "momentum_topn":
    signal_params["lookback"] = st.selectbox("Momentum lookback", ["1m", "3m", "6m", "12m"], index=3)
    signal_params["n"] = st.slider("Number of top assets to hold", 1, max(1, len(tickers)), min(2, len(tickers)))
elif signal_type == "zscore_mean_reversion":
    signal_params["window"] = st.slider("Z-score window", 5, 100, 20)
    signal_params["threshold"] = st.slider("Z-score threshold", 0.5, 3.0, 1.0, 0.1)
elif signal_type == "ma_crossover":
    signal_params["short_window"] = st.slider("Short MA window", 5, 50, 20)
    signal_params["long_window"] = st.slider("Long MA window", 50, 250, 100)
elif signal_type == "rsi":
    signal_params["window"] = st.slider("RSI window", 5, 30, 14)
    signal_params["oversold"] = st.slider("Oversold threshold", 10, 40, 30)
    signal_params["overbought"] = st.slider("Overbought threshold", 60, 90, 70)

long_only = st.checkbox("Long-only", value=True)
position_sizing = st.selectbox("Position sizing", ["equal_weight", "signal_weighted"])
rebalance_frequency = st.selectbox("Rebalance frequency", ["daily", "weekly", "monthly"], index=2)
transaction_cost_bps = st.number_input("Transaction cost (bps)", min_value=0.0, max_value=100.0, value=10.0, step=1.0)

if st.button("Save Strategy Configuration"):
    config = StrategyConfig(
        name=name,
        universe=tickers,
        signal_type=signal_type,
        signal_params=signal_params,
        long_only=long_only,
        position_sizing=position_sizing,
        rebalance_frequency=rebalance_frequency,
        transaction_cost_bps=transaction_cost_bps,
    )
    st.session_state["strategy_config"] = config

    st.success("Strategy configuration saved. Proceed to Backtest (coming in Phase 3).")
    st.code(config.summary())