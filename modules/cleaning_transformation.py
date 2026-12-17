"""Cleaning & Transforming: the ONLY place where the working dataset is changed by operations (plus explicit record edits in Explorer)."""
import numpy as np, pandas as pd, plotly.graph_objects as go, streamlit as st
from components import state, tables, theme
from config import THEMES
from core import cleaning_engine as ce, transformation_engine as te
from core.data_profiler import columns_of_kind
from core.ops_base import compare_frames
from core.quality_engine import METHODS, usable_numeric, correlation_pairs, sample_for_plot

GROUPS = {
    "clean": {"Missing values & empty structure": ["drop_empty_rows", "drop_empty_columns", "drop_missing", "impute_mean", "impute_median", "impute_mode", "impute_constant", "fill_forward", "fill_backward", "interpolate", "group_impute", "replace_with_missing"],
              "Duplicates": ["drop_duplicates"], "Outliers & limits": ["outliers_remove", "outliers_cap", "outliers_winsorize", "outliers_to_missing", "apply_limits"],
              "Categories & text": ["clean_strings", "strip_whitespace", "normalize_categories", "replace_values", "merge_categories", "rare_categories"],
              "Types & formats": ["convert_type"], "Consistency & rules": ["fix_invalid", "replace_where"]},
    "trans": {"Columns": ["create_column", "feature_engineering", "combine_date_time", "rename_column", "delete_columns"], "Math, text & dates": ["math_op", "string_op", "date_extract"],
              "Encoding & scaling": ["one_hot", "label_encode", "standardize", "minmax", "binning"], "Summaries": ["group_aggregate"]}}
OPS = {"clean": ce.OPS, "trans": te.OPS}
HIDE = {("create_column", "column_b"): lambda v: v.get("operand") != "column", ("create_column", "constant"): lambda v: v.get("operand") != "constant",
        ("string_op", "find"): lambda v: v.get("operation") != "replace", ("string_op", "replace_with"): lambda v: v.get("operation") != "replace",
        ("fix_invalid", "minimum"): lambda v: v.get("rule") != "Outside a range", ("fix_invalid", "maximum"): lambda v: v.get("rule") != "Outside a range",
        ("convert_type", "date_format"): lambda v: v.get("to") != "datetime", ("convert_type", "number_format"): lambda v: v.get("to") != "numeric",
        ("replace_with_missing", "value"): lambda v: v.get("rule") != "A specific value",
        ("replace_where", "cond_value"): lambda v: v.get("cond_op") in ("is missing", "is not missing", "is infinite", "is empty", "is not empty", "is not a valid date", "is not a valid number"),
        ("replace_where", "cond_value2"): lambda v: v.get("cond_op") not in ("between", "outside range")}

def _group_of(ns, key): return next((g for g, ks in GROUPS[ns].items() if key in ks), None)

def _apply_target(ws):
    """Preselect technique and column when the user clicked 'Open' on a recommendation."""
    t = st.session_state.pop("clean_target", None)
    if not t: return
    ns = t["tab"]; op = OPS[ns].get(t["op"]); g = _group_of(ns, t["op"])
    if not op or not g or not op.available(ws.df): st.toast("That technique is not available for the current data."); return
    st.session_state["ct_mode"] = "Data Cleaning" if ns == "clean" else "Data Transformation"; st.session_state[f"{ns}_grp"] = g; st.session_state[f"{ns}_op"] = t["op"]
    for p in op.params:
        if p.name not in t["params"]: continue
        val = t["params"][p.name]; cols = columns_of_kind(ws.df, p.kinds) if p.kinds else list(ws.df.columns)
        if p.type == "column" and val not in cols: continue
        if p.type == "columns": val = [x for x in val if x in cols]
        if p.type == "select" and val not in (p.options or []): continue
        st.session_state[f"{ns}_{op.key}_{p.name}_{ws.version}"] = val

def _widget(op, p, df, v, ns, vals):
    cols = columns_of_kind(df, p.kinds) if p.kinds else list(df.columns); key = f"{ns}_{op.key}_{p.name}_{v}"
    if p.type == "column": return st.selectbox(p.label, cols if p.required else [None] + cols, key=key, format_func=lambda x: "—" if x is None else x)
    if p.type == "columns": return st.multiselect(p.label, cols, key=key)
    if p.type == "values":
        src = vals.get(p.options); uniq = sorted(df[src].dropna().astype(str).unique())[:1000] if src in df.columns else []; return st.multiselect(p.label, uniq, key=key + f"_{src}")
    if p.type == "select": return st.selectbox(p.label, p.options, index=p.options.index(p.default), key=key)
    if p.type == "number":
        d = METHODS[vals["method"]][1] if p.name == "threshold" else p.default
        if p.name == "threshold": key += f"_{vals['method']}"
        if isinstance(d, int): return int(st.number_input(p.label, value=d, step=1, key=key))
        return st.number_input(p.label, value=float(d), key=key)
    if p.type == "bool": return st.checkbox(p.label, p.default, key=key)
    return st.text_input(p.label, p.default or "", key=key)

def _compare(b, a, vals):
    c = compare_frames(b, a); m = st.columns(4)
    for col, (lbl, key) in zip(m, [("Rows", "rows"), ("Columns", "cols"), ("Missing cells", "missing"), ("Duplicate rows", "duplicates")]):
        col.metric(lbl, f"{c[key][1]:,}", f"{c[key][1] - c[key][0]:+,}" if c[key][1] != c[key][0] else "no change", delta_color="off")
    notes = []
    if c["rows"][0] != c["rows"][1]: notes.append(f"{abs(c['rows'][0] - c['rows'][1]):,} rows {'removed' if c['rows'][1] < c['rows'][0] else 'added'}")
    if c["cells_changed"]: notes.append(f"{c['cells_changed']:,} values changed")
    if c["added"]: notes.append("new columns: " + ", ".join(map(str, c["added"])))
    if c["removed"]: notes.append("removed columns: " + ", ".join(map(str, c["removed"])))
    col = vals.get("column") or (vals.get("columns") or [None])[0]
    if col in b.columns and col in a.columns: notes.append(f"missing in '{col}': {int(b[col].isna().sum()):,} → {int(a[col].isna().sum()):,}")
    if notes: st.caption(" · ".join(notes))
    if col in b.columns and col in a.columns and pd.api.types.is_numeric_dtype(b[col]) and pd.api.types.is_numeric_dtype(a[col]) and (c["cells_changed"] or c["rows"][0] != c["rows"][1]):
        p = THEMES[theme.get_theme()]; fig = go.Figure()
        fig.add_trace(go.Histogram(x=sample_for_plot(b[[col]].dropna(), 50000)[0][col], name="Before", marker_color=p["muted"], opacity=.6)); fig.add_trace(go.Histogram(x=sample_for_plot(a[[col]].dropna(), 50000)[0][col], name="After", marker_color=p["primary"], opacity=.7))
        fig.update_layout(barmode="overlay"); state.plot(fig, f"Distribution of {col}: before vs after")
    show = (c["changed"] or list(a.columns))[:6]; l, r = st.columns(2)
    with l: st.markdown("**Before**"); tables.render_table(b[[x for x in show if x in b.columns]].head(8) if any(x in b.columns for x in show) else b.iloc[:8, :4])
    with r: st.markdown("**After**"); tables.render_table(a[show].head(8))

def _corr_helper(df, v):
    ok, _ = usable_numeric(df)
    with st.expander("Feature selection helper: highly correlated columns"):
        if len(ok) < 2: st.caption("Needs at least two numeric columns with variation."); return
        thr = st.slider("Show pairs with |r| at least", .5, .99, .8, key=f"fs_thr_{v}"); p = correlation_pairs(df, ok); p = p[p["|r|"] >= thr]
        if p.empty: st.success("No pairs at this level.")
        else: tables.render_table(p.head(15)); st.caption("Highly related columns overlap in information (multicollinearity). It is a modelling consideration, not a data error: drop a column only if YOU judge it redundant, then use *Delete columns*.")

def _workbench(ws, ns):
    df, v = ws.df, ws.version; ops = OPS[ns]
    groups = {g: [k for k in ks if k in ops and ops[k].available(df)] for g, ks in GROUPS[ns].items()}; groups = {g: ks for g, ks in groups.items() if ks}
    if not groups: st.info("No technique applies to this dataset's column types."); return
    g = st.selectbox("Category", list(groups), key=f"{ns}_grp"); key = st.selectbox("Technique", groups[g], format_func=lambda k: ops[k].label, key=f"{ns}_op")
    if key not in groups[g]: key = groups[g][0]
    op = ops[key]; st.caption(f"ℹ️ {op.desc}")
    if op.hint: st.caption(f"💡 {op.hint}")
    if ns == "trans" and op.key == "delete_columns": _corr_helper(df, v)
    vals = {}
    for p in op.params:
        if HIDE.get((op.key, p.name), lambda _: False)(vals): continue
        vals[p.name] = _widget(op, p, df, v, ns, vals)
    if op.insight:
        try:
            ins = op.insight(df, **vals); note = ins.pop("note", None)
            if ins: st.markdown("  ·  ".join(f"**{k}:** {x}" for k, x in ins.items()))
            if note: st.caption(note)
        except Exception: pass
    sig = (ws.dataset_id, op.key, v, repr(sorted(vals.items(), key=lambda kv: kv[0]))); pk = f"{ns}_prev"; prev = st.session_state.get(pk)
    if prev and prev["sig"][:3] != sig[:3]:
        st.session_state.pop(pk, None); prev = None
    c = st.columns([2, 2, 3])
    if c[0].button("Preview", key=f"{ns}_pv", icon=":material/visibility:"):
        try: res = op.fn(df.copy(), **vals); st.session_state[pk] = {"sig": sig, "res": res, "vals": vals, "op": op}; prev = st.session_state[pk]
        except ValueError as e: st.session_state.pop(pk, None); prev = None; st.error(str(e))
        except Exception as e: st.session_state.pop(pk, None); prev = None; st.error(f"This operation cannot be applied here: {e}")
    if prev and prev["sig"][:3] == sig[:3] and prev["sig"] != sig: st.warning("Settings changed since the preview. Click Preview again.")
    elif prev and prev["sig"] == sig:
        st.markdown("##### Before / after"); _compare(df, prev["res"], prev["vals"]); a, b, _ = st.columns([2, 2, 3])
        if a.button("Apply", type="primary", key=f"{ns}_ap", icon=":material/check:"):
            detail = ", ".join(f"{k}={x}" for k, x in vals.items() if x not in (None, "", []))
            cols = [x for k in ("column", "columns", "cond_column", "group_by") for x in ([vals[k]] if isinstance(vals.get(k), str) else (vals.get(k) or []))]
            ws.apply(prev["res"], f"{op.label} ({detail})"[:110], {"operation": op.label, "columns": cols, "params": dict(vals)}); st.session_state.pop(pk, None); st.session_state.pop("_memo", None); st.rerun()
        if b.button("Cancel", key=f"{ns}_cn"): st.session_state.pop(pk, None); st.rerun()
    with st.expander("All techniques explained"): tables.render_table(pd.DataFrame({"Category": [_group_of(ns, k) or "Other" for k in ops], "Technique": [o.label for o in ops.values()], "Short explanation": [o.desc for o in ops.values()]}))

def _history(ws):
    st.markdown("#### Operation history")
    if ws.last_history_notice: st.info(ws.last_history_notice)
    c = st.columns(3)
    if c[0].button("Undo", disabled=not ws.can_undo(), icon=":material/undo:", width="stretch"): ws.undo(); st.session_state.pop("_memo", None); st.rerun()
    if c[1].button("Redo", disabled=not ws.can_redo(), icon=":material/redo:", width="stretch"): ws.redo(); st.session_state.pop("_memo", None); st.rerun()
    if c[2].button("Reset", disabled=not ws.history, icon=":material/restart_alt:", width="stretch"): ws.reset_to_original(); st.session_state.pop("_memo", None); st.rerun()
    if ws.audit:
        tables.render_table(ws.audit_table().drop(columns=["New columns", "Removed columns"]))
        with st.expander("Step details and parameters"):
            for i, r in enumerate(ws.audit, 1):
                st.markdown(f"**{i}. {r['operation']}** · {r['time']}  \nColumns: {r['columns'] or '—'} · rows {r['rows_before']:,} → {r['rows_after']:,} · cells changed {r['cells_changed'] if r['cells_changed'] is not None else '–'} · missing {r['missing_before']:,} → {r['missing_after']:,}" +
                            (f"  \nNew columns: {', '.join(map(str, r['columns_added']))}" if r["columns_added"] else "") + (f"  \nRemoved columns: {', '.join(map(str, r['columns_removed']))}" if r["columns_removed"] else "") +
                            (f"  \nParameters: `{ {k: x for k, x in r['params'].items() if x not in (None, '', [])} }`" if r["params"] else ""))
    else: st.caption("No operations yet.")
    if ws.audit_persistence_error: st.warning(ws.audit_persistence_error)
    if ws.archived_audit:
        with st.expander("Earlier saved audit events for this upload"):
            tables.render_table(pd.DataFrame(ws.archived_audit).drop(columns=["params"],errors="ignore").tail(200))
            st.caption("These are audit records from earlier sessions with the same source fingerprint. They are not replayed into the current working data.")
    st.caption("Your uploaded file is never modified. Reset returns the working data to the original upload.")
    stem = (ws.name or "dataset").rsplit(".", 1)[0]
    st.download_button("Download current data (CSV)", ws.df.to_csv(index=False).encode("utf-8"), f"{stem}_cleaned.csv", "text/csv", icon=":material/download:")

def render():
    ws = state.require()
    if not ws: return
    _apply_target(ws); main, side = st.columns([3, 2], gap="large")
    with main:
        st.session_state.setdefault("ct_mode", "Data Cleaning")
        mode = st.segmented_control("Workspace", ["Data Cleaning", "Data Transformation"], key="ct_mode", label_visibility="collapsed") or "Data Cleaning"
        _workbench(ws, "trans" if mode == "Data Transformation" else "clean")
    with side: _history(ws)
