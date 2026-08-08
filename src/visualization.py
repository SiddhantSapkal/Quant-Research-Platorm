"""
Reusable Plotly chart builders for the research platform.
"""

from __future__ import annotations
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.ui import COLORS, plotly_theme


def equity_curve_chart(equity: pd.Series, title: str = "Equity Curve") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=equity.index, y=equity.values, mode="lines", name="Strategy",
        line=dict(color=COLORS["accent"], width=2.5),
        fill="tozeroy", fillcolor="rgba(0, 217, 255, 0.12)",
    ))
    fig.update_layout(**plotly_theme(), title=title, yaxis_title="Growth of $1", height=450)
    return fig


def drawdown_chart(returns: pd.Series) -> go.Figure:
    equity = (1 + returns).cumprod()
    peak = equity.cummax()
    dd = (equity - peak) / peak

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dd.index, y=dd.values, mode="lines", fill="tozeroy",
        line=dict(color=COLORS["risk"]), fillcolor="rgba(255, 77, 109, 0.15)",
    ))
    fig.update_layout(**plotly_theme(), title="Drawdown", yaxis_tickformat=".0%", height=350)
    return fig


def monthly_returns_heatmap(returns: pd.Series) -> go.Figure:
    monthly = (1 + returns).resample("ME").prod() - 1
    df = monthly.to_frame(name="return")
    df["year"] = df.index.year
    df["month"] = df.index.strftime("%b")

    month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot = df.pivot(index="year", columns="month", values="return").reindex(columns=month_order)

    fig = px.imshow(
        pivot,
        text_auto=".1%",
        color_continuous_scale=[[0, COLORS["loss"]], [0.5, COLORS["panel"]], [1, COLORS["gain"]]],
        zmin=-0.10, zmax=0.10,
        aspect="auto",
    )
    fig.update_layout(**plotly_theme(), title="Monthly Returns Heatmap", height=350)
    return fig


def rolling_metric_chart(series: pd.Series, title: str, color_key: str = "accent") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series.values, mode="lines", line=dict(color=COLORS[color_key], width=2)))
    fig.update_layout(**plotly_theme(), title=title, height=350)
    return fig