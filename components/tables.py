"""Theme-aware table (st.dataframe's grid ignores runtime theme switching, so BI tables use this)."""
import pandas as pd, streamlit as st

def render_table(df: pd.DataFrame, max_rows: int = 200):
    html = df.head(max_rows).to_html(index=False, classes="pybi-table", border=0, escape=True, na_rep="–")
    st.markdown(f'<div class="pybi-table-wrap">{html}</div>', unsafe_allow_html=True)
