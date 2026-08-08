"""
Shared UI theming helper and Plotly theme tokens.
"""

from __future__ import annotations
import os
import streamlit as st

_CSS_PATH = os.path.join(os.path.dirname(__file__), "..", "assets", "style.css")

COLORS = {
    "background": "#EDEAFA",
    "panel": "#FFFFFF",
    "border": "#D9D3F0",
    "accent": "#00D9FF",        # performance / primary
    "risk": "#FF4D6D",           # risk metrics
    "factor": "#C77DFF",         # factor / attribution
    "gain": "#16A34A",           # trading / positive (darkened slightly for light-bg contrast)
    "loss": "#FF4D6D",
    "warning": "#D97706",         # darkened slightly for light-bg contrast
    "text": "#201D3A",
    "text_muted": "#6E6A90",
}

def inject_theme() -> None:
    if os.path.exists(_CSS_PATH):
        with open(_CSS_PATH) as f:
            css = f.read()
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def plotly_theme() -> dict:
    return dict(
        paper_bgcolor=COLORS["background"],
        plot_bgcolor=COLORS["panel"],
        font=dict(family="Inter, sans-serif", color=COLORS["text"], size=12),
        xaxis=dict(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"], linecolor=COLORS["border"]),
        yaxis=dict(gridcolor=COLORS["border"], zerolinecolor=COLORS["border"], linecolor=COLORS["border"]),
        legend=dict(bgcolor=COLORS["panel"], bordercolor=COLORS["border"], borderwidth=1),
        title_font=dict(family="Sora, sans-serif", size=16, color=COLORS["text"]),
        margin=dict(t=60, l=40, r=30, b=40),
        colorway=["#00D9FF", "#C77DFF", "#FF4D6D", "#A6FF00", "#FFB800", "#7DE2FF"],
    )