import pandas as pd, plotly.express as px, streamlit as st
from components import state, cards, tables
from core import quality_engine as q
from core.data_profiler import column_summary, kind_of

def render():
    ws = state.get_ws()
    if not ws.loaded:
        cards.card("Welcome to PyBI Studio", "Import a dataset to see its summary, quality score and key figures.")
        st.button("Import dataset", icon=":material/upload_file:", type="primary", on_click=state.go, args=("import",)); return
    df = ws.df; summ = column_summary(df)
    score = state.memo("score", lambda: q.quality_score(df))
    kinds = summ["Kind"].value_counts()
    k = [("Total rows", f"{len(df):,}", "table_rows"), ("Total columns", df.shape[1], "view_column"),
         ("Missing values", f"{int(df.isna().sum().sum()):,}", "help"), ("Duplicate records", f"{int(df.duplicated().sum()):,}", "content_copy"),
         ("Numerical columns", int(kinds.get("numeric", 0)), "123"), ("Categorical columns", int(kinds.get("categorical", 0) + kinds.get("text", 0)), "category"),
         ("Data quality score", f"{score['score']}/100", "verified")]
    for row in (k[:4], k[4:]):
        for col, (lbl, val, ico) in zip(st.columns(4), row):
            with col: cards.kpi_card(lbl, val, ico)
        st.write("")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Column types")
        state.plot(px.pie(names=kinds.index, values=kinds.values, hole=.55))
    with c2:
        st.markdown("#### Important warnings")
        warns = []
        if score["Completeness"] < 100: warns.append(f"Missing values: completeness {score['Completeness']}%.")
        if df.duplicated().sum(): warns.append(f"{int(df.duplicated().sum())} duplicate rows.")
        v = state.memo("val", lambda: q.validation_report(df))
        warns += [f"{r.Column}: {r.Issue} ({r.Count})" for r in v.head(4).itertuples()]
        for w in warns[:6]: st.warning(w, icon=":material/warning:")
        if not warns: st.success("No quality problems detected.")
        else: st.caption("Details and charts are in Data Quality.")
        st.markdown("#### Recent operations")
        if ws.history:
            for h in reversed(ws.history[-5:]): st.markdown(f"- {h}")
        else: st.caption("No operations applied yet.")
