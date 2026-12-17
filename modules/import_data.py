import streamlit as st
from core import data_manager as dm
from components import state, tables

def _load(df, name, meta):
    try: state.get_ws().load(df, name, meta)
    except ValueError as e: st.error(str(e)); return
    st.session_state.pop("_memo", None)
    st.success(f"Loaded **{name}** — {df.shape[0]:,} rows × {df.shape[1]} columns."); st.rerun()

def _info(name, df, meta):
    c = st.columns(4)
    c[0].metric("File", name); c[1].metric("Size", f"{meta.get('size', 0) / 1024:,.1f} KB")
    c[2].metric("Rows", f"{df.shape[0]:,}"); c[3].metric("Columns", df.shape[1])
    extra = [f"{k}: {meta[k]}" for k in ("sheet", "encoding", "separator", "decimal") if k in meta]
    if extra: st.caption(" · ".join(extra))

def render():
    ws = state.get_ws()
    if ws.loaded: st.info(f"Current dataset: **{ws.name}**. Loading another file replaces it (your original file is never modified).")
    else: st.markdown("##### Upload your dataset to begin\nPyBI Studio works only with your own data: CSV or Excel (.xlsx).")
    f = st.file_uploader("Drop a CSV or Excel (.xlsx) file here", type=["csv", "xlsx"], key=f"upload_{ws.version}")
    if not f: return
    data = f.getvalue(); sheet = None; dec = "auto"
    if f.name.lower().endswith(".csv"):
        dec = st.selectbox("Decimal separator", ["auto", ".", ","], format_func=lambda x: {"auto": "Detect automatically", ".": "Point (1234.5)", ",": "Comma (1234,5)"}[x], help="Files from many countries write 2.6 as 2,6. Automatic detection handles most cases.")
    try:
        if f.name.lower().endswith(".xlsx"):
            sheets = dm.excel_sheets(data)
            sheet = st.selectbox("Sheet", sheets) if len(sheets) > 1 else sheets[0]
        df, meta = dm.read_table(data, f.name, sheet, dec)
    except ValueError as e: st.error(str(e)); return
    _info(f.name, df, meta)
    if df.empty: st.error("This file has no rows."); return
    from core.quality_engine import empty_structure
    es = empty_structure(df)
    if es["empty_rows"] or es["empty_columns"]: st.info(f"Detected {es['empty_rows']:,} completely empty rows and {len(es['empty_columns'])} empty columns. Nothing is removed on import; see Data Quality for recommendations.", icon=":material/info:")
    st.markdown("**Preview** (first 10 rows)"); tables.render_table(df.head(10))
    if st.button("Load dataset", type="primary", icon=":material/check:"): _load(df, f.name, meta)
