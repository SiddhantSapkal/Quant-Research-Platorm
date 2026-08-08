import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
from datetime import date, timedelta

import pandas as pd

from src.data_loader import fetch_adjusted_close
from src.data_validation import validate_price_data
from src.returns import simple_returns, annualized_return, annualized_volatility
from src.ui import inject_theme

inject_theme()
st.title("Market Data")

tickers_input = st.text_input("Enter tickers (comma-separated)", "AAPL, MSFT, NVDA, GOOGL, AMZN")
tickers = [t.strip().upper() for t in tickers_input.split(",") if t.strip()]

col1, col2 = st.columns(2)
with col1:
    start = st.date_input("Start date", date.today() - timedelta(days=730))
with col2:
    end = st.date_input("End date", date.today())

if st.button("Load & Validate Data"):
    try:
        prices = fetch_adjusted_close(tickers, str(start), str(end))
        report = validate_price_data(prices)

        st.session_state["prices"] = prices
        st.session_state["tickers"] = tickers

        st.success("Data loaded.")

        st.subheader("Data Quality Report")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Observations", report["n_observations"])
        c2.metric("Assets", report["n_assets"])
        c3.metric("Missing Values", report["missing_values"])
        c4.metric("Inferred Frequency", report["inferred_frequency"])

        st.caption(f"Date range: {report['date_range'][0]} to {report['date_range'][1]}")

        if report["warnings"]:
            for w in report["warnings"]:
                st.warning(w)
        else:
            st.success("No data quality issues detected.")

        st.subheader("Price Chart")
        st.line_chart(prices)

        returns = simple_returns(prices)
        st.subheader("Annualized Summary")
        summary = pd.DataFrame({
            "Annualized Return": annualized_return(returns),
            "Annualized Volatility": annualized_volatility(returns),
        })
        st.dataframe(summary.style.format("{:.2%}"))

    except ValueError as e:
        st.error(str(e))
