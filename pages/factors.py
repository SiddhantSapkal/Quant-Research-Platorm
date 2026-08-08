import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import plotly.graph_objects as go

from src.factors.factor_engine import AVAILABLE_FACTORS, compute_factor
from src.ui import inject_theme

inject_theme()
st.title("Factor Engine")

if "prices" not in st.session_state:
    st.warning("Load data on the **Data** page first.")
    st.stop()

prices = st.session_state["prices"]
tickers = st.session_state["tickers"]

factor_name = st.selectbox("Choose a factor", AVAILABLE_FACTORS)

window = None
if factor_name in ["distance_from_ma", "zscore", "rsi", "rolling_volatility"]:
    window = st.slider("Window (periods)", 5, 100, 20)

if st.button("Compute Factor"):
    kwargs = {"window": window} if window else {}
    factor_df = compute_factor(factor_name, prices, **kwargs)

    st.subheader(f"{factor_name} — Time Series")
    fig = go.Figure()
    for ticker in tickers:
        if ticker in factor_df.columns:
            fig.add_trace(go.Scatter(x=factor_df.index, y=factor_df[ticker], mode="lines", name=ticker))
    fig.update_layout(title=factor_name, height=450)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Latest Factor Values")
    latest = factor_df.iloc[-1].dropna().sort_values(ascending=False)
    st.dataframe(latest.to_frame(name=factor_name))

    st.session_state["last_factor_name"] = factor_name
    st.session_state["last_factor_df"] = factor_df