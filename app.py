import streamlit as st

st.set_page_config(
    page_title="Quant Research Platform",
    page_icon="🔬",
    layout="wide",
)

st.title("🔬 Quant Research Platform")
st.caption("A mini institutional-style research terminal for systematic strategy research.")

st.markdown(
    """
    **Quant Research Platform** implements the full quantitative research
    workflow — data → factors → signals → backtest → validation →
    portfolio construction → attribution → tear sheet — as a modular,
    interview-defensible research engine.

    Use the sidebar to navigate to **Data** to get started.
    """
)

st.info(
    "⚠️ This Quant Research Platform is an educational and quantitative research tool. "
    "Backtested performance is hypothetical and does not guarantee future results. "
    "Results may be affected by transaction costs, slippage, liquidity constraints, "
    "survivorship bias, look-ahead bias, data quality, and model assumptions. "
    "Nothing in this application constitutes investment advice."
)