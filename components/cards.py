"""Reusable presentational pieces. Callers pass data; styling lives in styles.css."""
from html import escape
import streamlit as st

def kpi_card(label: str, value, icon: str = "analytics", delta: str | None = None, tone: str = "ok"):
    d = f'<div class="delta pybi-{tone}">{escape(delta)}</div>' if delta else ""
    st.markdown(f'<div class="pybi-kpi"><div class="ico">{icon}</div><div><div class="val">{escape(str(value))}</div>'
                f'<div class="lbl">{escape(label)}</div>{d}</div></div>', unsafe_allow_html=True)

def card(title: str, body: str = ""):
    st.markdown(f'<div class="pybi-card"><h3>{escape(title)}</h3><div class="pybi-muted">{escape(body)}</div></div>',
                unsafe_allow_html=True)
