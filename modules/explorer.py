"""Data Explorer: browse, filter, search, sort, inspect and (explicitly) edit records. Filtering NEVER changes data."""
import io, json, math
import numpy as np, pandas as pd, plotly.express as px, streamlit as st
from components import state, tables
from core import filter_engine as fe, edit_engine as ee
from core.data_profiler import column_summary, column_profile, kind_of

PAGE_SIZES = [50, 100, 250, 500, 1000]

# ------------------------------------------------------------------ filter builder state
def _new_fb(): return {"groups": [{"id": 0, "match": "all", "cids": [0]}], "next": 1}
def _add_cond(gi): fb = st.session_state["fb"]; fb["groups"][gi]["cids"].append(fb["next"]); fb["next"] += 1
def _add_group(): fb = st.session_state["fb"]; fb["groups"].append({"id": fb["next"], "match": "all", "cids": [fb["next"] + 1]}); fb["next"] += 2
def _rm_cond(gi, cid):
    g = st.session_state["fb"]["groups"][gi]; g["cids"].remove(cid)
    if not g["cids"] and len(st.session_state["fb"]["groups"]) > 1: st.session_state["fb"]["groups"].pop(gi)
    elif not g["cids"]: g["cids"].append(st.session_state["fb"]["next"]); st.session_state["fb"]["next"] += 1
def _rm_group(gi): st.session_state["fb"]["groups"].pop(gi)
def _move(gi, cid, d):
    c = st.session_state["fb"]["groups"][gi]["cids"]; i = c.index(cid); j = i + d
    if 0 <= j < len(c): c[i], c[j] = c[j], c[i]
def _reset_filters():
    st.session_state["fb"] = _new_fb(); st.session_state.pop("ex_applied", None); st.session_state["fb_epoch"] = st.session_state.get("fb_epoch", 0) + 1

def _uniques(df, col, v): return state.memo(f"uniq_{col}", lambda: list(df[col].dropna().astype(str).value_counts().head(500).index))

def _cond_row(df, pre, gi, cid, v):
    cols = list(df.columns); c = st.columns([3, 3, 4, .7, .7, .7], vertical_alignment="bottom")
    col = c[0].selectbox("Column", cols, key=f"{pre}{cid}_c", label_visibility="collapsed")
    kind = fe.filter_kind(df, col); ops = fe.ops_for(kind); labels = dict(ops)
    op = c[1].selectbox("Operator", [k for k, _ in ops], format_func=lambda k: labels[k], key=f"{pre}{cid}_o", label_visibility="collapsed")
    cond = {"col": col, "op": op, "value": None, "value2": None, "values": [], "cs": False}
    with c[2]:
        if op in fe.NO_VALUE: st.caption("no value needed")
        elif kind == "numeric":
            cond["value"] = st.number_input("v", value=None, format="%g", key=f"{pre}{cid}_v", label_visibility="collapsed", placeholder="value")
            if op in fe.TWO_VALUE: cond["value2"] = st.number_input("v2", value=None, format="%g", key=f"{pre}{cid}_v2", label_visibility="collapsed", placeholder="and")
        elif kind == "datetime":
            if op == "lastdays": cond["value"] = st.number_input("days", value=None, min_value=0.0, format="%g", key=f"{pre}{cid}_v", label_visibility="collapsed", placeholder="days")
            else:
                cond["value"] = st.date_input("d", value=None, key=f"{pre}{cid}_v", label_visibility="collapsed")
                if op == "between": cond["value2"] = st.date_input("d2", value=None, key=f"{pre}{cid}_v2", label_visibility="collapsed")
        elif op in ("in", "notin"): cond["values"] = st.multiselect("vals", _uniques(df, col, v), key=f"{pre}{cid}_m", label_visibility="collapsed", placeholder="choose values (top 500 shown)")
        else:
            cond["value"] = st.text_input("t", key=f"{pre}{cid}_t", label_visibility="collapsed", placeholder="regular expression (advanced)" if op == "regex" else "text")
            if op in ("eq", "ne", "contains", "notcontains", "startswith", "endswith", "regex"): cond["cs"] = st.checkbox("Match case", key=f"{pre}{cid}_cs")
    c[3].button("↑", key=f"{pre}{cid}_up", on_click=_move, args=(gi, cid, -1), help="Move up")
    c[4].button("↓", key=f"{pre}{cid}_dn", on_click=_move, args=(gi, cid, 1), help="Move down")
    c[5].button("✕", key=f"{pre}{cid}_rm", on_click=_rm_cond, args=(gi, cid), help="Remove condition")
    return cond

def _builder(df, ws):
    fb = st.session_state.setdefault("fb", _new_fb()); pre = f"fb{ws.load_id}_{st.session_state.get('fb_epoch', 0)}_"; spec = {"groups": [], "between": "AND"}
    if len(fb["groups"]) > 1: spec["between"] = st.radio("Combine groups with", ["AND", "OR"], index=1, horizontal=True, key=pre + "between", help="OR = a record matches if it satisfies ANY group.")
    for gi, g in enumerate(fb["groups"]):
        with st.container(border=True):
            h = st.columns([4, 3, 1], vertical_alignment="center"); h[0].markdown(f"**Group {gi + 1}**" + ("" if len(fb["groups"]) == 1 else ""))
            match = h[1].radio("Match", ["all", "any"], horizontal=True, key=f"{pre}g{g['id']}_m", format_func=lambda x: "ALL conditions (AND)" if x == "all" else "ANY condition (OR)", label_visibility="collapsed")
            if len(fb["groups"]) > 1: h[2].button("Remove group", key=f"{pre}g{g['id']}_rm", on_click=_rm_group, args=(gi,))
            conds = [_cond_row(df, pre, gi, cid, ws.version) for cid in g["cids"]]
            st.button("＋ Add condition", key=f"{pre}g{g['id']}_add", on_click=_add_cond, args=(gi,))
        spec["groups"].append({"match": match, "conditions": conds})
    st.button("＋ Add another group", key=pre + "addg", on_click=_add_group)
    return spec

def _clean_spec(spec):
    """Drop conditions that are still empty (no value chosen) so half-built rows do not raise errors."""
    out = {"groups": [], "between": spec["between"]}
    for g in spec["groups"]:
        conds = [c for c in g["conditions"] if c["op"] in fe.NO_VALUE or (c["op"] in ("in", "notin") and c["values"]) or (c["op"] not in ("in", "notin") and c["value"] not in (None, ""))]
        if conds: out["groups"].append({"match": g["match"], "conditions": [{**c, "value": (str(c["value"]) if hasattr(c["value"], "isoformat") else c["value"]), "value2": (str(c["value2"]) if hasattr(c["value2"], "isoformat") else c["value2"])} for c in conds]})
    return out

def _chips(df, spec):
    parts = []
    for i, g in enumerate(spec["groups"]):
        j = f' <span class="pybi-logic">{"AND" if g["match"] == "all" else "OR"}</span> '.join(f'<span class="pybi-chip">{fe.describe(df, c)}</span>' for c in g["conditions"])
        parts.append(j)
    return f' <span class="pybi-logic">{spec["between"]}</span> '.join(parts)

def _active_mask(df, ws):
    ap = st.session_state.get("ex_applied")
    if not ap or not fe.count_conditions(ap["spec"]): return None, None
    try: return state.memo("mask_" + json.dumps(ap["spec"], default=str, sort_keys=True), lambda: fe.evaluate(df, ap["spec"])), None
    except ValueError as e: return None, str(e)

# ------------------------------------------------------------------ view pipeline
def _view(df, mask, q, sort_keys):
    view = df if mask is None else df[mask]
    if q:
        hit = pd.Series(False, index=view.index)
        for c in view.columns: hit |= view[c].astype("string").str.contains(q, case=False, regex=False, na=False)
        view = view[hit]
    if sort_keys:
        view = view.sort_values(by=[c for c, _ in sort_keys], ascending=[a for _, a in sort_keys], kind="mergesort", na_position="last")
    return view

def _page(view, key, v):
    c = st.columns([1.2, 1, 3], vertical_alignment="center"); size = c[0].selectbox("Rows per page", PAGE_SIZES, index=1, key=f"{key}_ps_{v}")
    pages = max(1, math.ceil(len(view) / size)); page = int(c[1].number_input("Page", 1, pages, 1, key=f"{key}_pg_{v}_{pages}")); a = (page - 1) * size
    c[2].caption(f"Rows {a + 1:,}–{min(a + size, len(view)):,} of {len(view):,} · page {page} of {pages}" if len(view) else "No rows")
    return view.iloc[a:a + size]

def _with_row(page): return page.reset_index().rename(columns={page.index.name or "index": "Row"})

def _commit(ws, new_df, label, op, cols, params):
    ws.apply(new_df, label, {"operation": op, "columns": cols, "params": params}); st.session_state.pop("_memo", None); st.session_state["ed_epoch"] = st.session_state.get("ed_epoch", 0) + 1; st.rerun()

# ------------------------------------------------------------------ page
def render():
    ws = state.require()
    if not ws: return
    df, v = ws.df, ws.version
    if st.session_state.get("ex_load") != ws.load_id:
        for k in ("fb", "ex_applied", "saved_filters"): st.session_state.pop(k, None)
        st.session_state["ex_load"] = ws.load_id
    with st.expander("Filters", expanded=st.session_state.get("ex_filters_open", False)):
        spec = _builder(df, ws); clean = _clean_spec(spec)
        try:
            live = int(fe.evaluate(df, clean).sum()) if fe.count_conditions(clean) else len(df); err = None
        except ValueError as e: live, err = None, str(e)
        a = st.columns([1.2, 1.2, 2, 3], vertical_alignment="center")
        if a[0].button("Apply filters", type="primary", key="ex_apply", disabled=err is not None):
            st.session_state["ex_applied"] = {"spec": clean}; st.session_state["ex_filters_open"] = True; st.rerun()
        a[1].button("Clear all filters", key="ex_clear", on_click=_reset_filters)
        a[2].caption(f"Preview: {live:,} of {len(df):,} rows would match" if live is not None else "")
        if err: st.error(err)
        s = st.columns([2, 1, 2, 1], vertical_alignment="bottom"); nm = s[0].text_input("Save this filter as", key="fb_name", placeholder="name")
        if s[1].button("Save", key="fb_save", disabled=not nm.strip() or not fe.count_conditions(clean)): st.session_state.setdefault("saved_filters", {})[nm.strip()] = clean; st.toast(f"Saved filter '{nm.strip()}'")
        saved = st.session_state.get("saved_filters", {}); pick = s[2].selectbox("Saved filters", [""] + list(saved), key="fb_pick")
        if s[3].button("Apply saved", key="fb_load", disabled=not pick): st.session_state["ex_applied"] = {"spec": saved[pick]}; st.rerun()
    mask, merr = _active_mask(df, ws); ap = st.session_state.get("ex_applied")
    if merr: st.error(f"The applied filter can no longer run: {merr}"); st.button("Remove filter", on_click=_reset_filters, key="ex_rm_broken")
    elif mask is not None:
        n = int(mask.sum()); st.markdown(_chips(df, ap["spec"]), unsafe_allow_html=True)
        m = st.columns(4); m[0].metric("Original records", f"{len(df):,}"); m[1].metric("Matching filter", f"{n:,}"); m[2].metric("Excluded", f"{len(df) - n:,}"); m[3].metric("% excluded", f"{(len(df) - n) / max(len(df), 1) * 100:.1f}%")
        if n == 0:
            st.warning("No records match all of these conditions. Check which condition removes everything:")
            tables.render_table(pd.DataFrame([{"Condition": fe.describe(df, c), "Matches alone": int(fe.condition_mask(df, c).sum())} for g in ap["spec"]["groups"] for c in g["conditions"]]))
        with st.expander("How many records does each condition match on its own?"):
            tables.render_table(pd.DataFrame([{"Condition": fe.describe(df, c), "Matches alone": int(fe.condition_mask(df, c).sum())} for g in ap["spec"]["groups"] for c in g["conditions"]]))
    t_data, t_cols, t_prof, t_edit = st.tabs(["Data", "Columns", "Column profile", "Edit records"])
    with t_data: _data_tab(df, ws, mask)
    with t_cols: tables.render_table(column_summary(df))
    with t_prof: _profile_tab(df, v)
    with t_edit: _edit_tab(df, ws, mask)

def _data_tab(df, ws, mask):
    v = ws.version; c = st.columns(3)
    q = c[0].text_input("Search all values", key=f"ex_q_{v}", placeholder="Type to search every cell"); cq = c[1].text_input("Search column names", key=f"ex_cs_{v}", placeholder="Filter column names")
    chosen = c[2].multiselect("Columns to show (in this order)", [x for x in df.columns if cq.lower() in x.lower()] if cq else list(df.columns), key=f"ex_cols_{v}_{cq}", placeholder="All columns")
    shown = chosen or ([x for x in df.columns if cq.lower() in x.lower()] if cq else list(df.columns))
    keys = []
    with st.expander("Sort (up to 3 columns)"):
        for i in range(3):
            r = st.columns([3, 2]); col = r[0].selectbox(f"Sort {i + 1}", [None] + list(df.columns), key=f"ex_sc{i}_{v}", format_func=lambda x: "— none —" if x is None else x)
            asc = r[1].radio("Order", ["Ascending", "Descending"], horizontal=True, key=f"ex_so{i}_{v}", label_visibility="collapsed")
            if col and col not in [k for k, _ in keys]: keys.append((col, asc == "Ascending"))
    view = _view(df, mask, q, keys)
    if not shown: st.info("Choose at least one column."); return
    if len(view) == 0: st.info("No rows to show." if (q or mask is not None) else "The dataset has no rows."); return
    st.caption(f"{len(view):,} of {len(df):,} records" + (" (filtered/searched)" if len(view) != len(df) else ""))
    page = _page(view, "ex", v); tables.render_table(_with_row(page[shown]), max_rows=len(page))
    e = st.columns(3); stem = (ws.name or "data").rsplit(".", 1)[0]
    e[0].download_button("Download CSV (filtered rows, shown columns)", lambda: view[shown].to_csv(index=False).encode("utf-8"), f"{stem}_filtered.csv", "text/csv", icon=":material/download:")
    if len(view) <= 200_000:
        def _xlsx():
            b = io.BytesIO(); view[shown].to_excel(b, index=False, engine="openpyxl"); return b.getvalue()
        e[1].download_button("Download Excel", _xlsx, f"{stem}_filtered.xlsx", icon=":material/download:")
    else: e[1].caption("Excel export is limited to 200,000 rows; use CSV.")

def _profile_tab(df, v):
    col = st.selectbox("Column", list(df.columns), key=f"ex_pc_{v}"); p = column_profile(df, col)
    m = st.columns(4); m[0].metric("Kind", p["kind"]); m[1].metric("Type", p["dtype"]); m[2].metric("Missing", f"{p['missing']:,} ({p['missing_pct']}%)"); m[3].metric("Unique", f"{p['unique']:,}")
    if "stats" in p: tables.render_table(pd.DataFrame([{k: (round(x, 4) if isinstance(x, float) else x) for k, x in p["stats"].items()}]))
    if p["kind"] == "numeric" and df[col].notna().any(): state.plot(px.histogram(state_sample(df[[col]].dropna()), x=col), f"Distribution of {col}")
    with st.expander("Unique values and frequencies"):
        s = st.text_input("Search values", key=f"ex_uv_{v}_{col}"); vc = df[col].astype("string").value_counts(dropna=False).rename_axis("Value").reset_index(name="Count")
        vc["Value"] = vc["Value"].astype("string").fillna("(missing)")
        if s: vc = vc[vc["Value"].str.contains(s, case=False, regex=False, na=False)]
        st.caption(f"{len(vc):,} distinct values" + (" (showing top 300)" if len(vc) > 300 else "")); tables.render_table(vc.head(300))

def state_sample(d): 
    from core.quality_engine import sample_for_plot
    s, was = sample_for_plot(d, 50000)
    if was: st.caption("Chart uses a random sample of 50,000 rows; statistics above use all rows.")
    return s

# ------------------------------------------------------------------ editing
def _edit_tab(df, ws, mask):
    v = ws.version; ep = st.session_state.get("ed_epoch", 0)
    st.info("Editing changes the working dataset (never the uploaded file). Every change is recorded in the history and can be undone.", icon=":material/shield:")
    mode = st.segmented_control("Action", ["Edit cells", "Add record", "Delete records", "Bulk update"], default="Edit cells", key=f"ed_mode_{v}")
    view = df if mask is None else df[mask]
    if mode == "Edit cells":
        if len(view) == 0: st.info("No records to edit."); return
        page = _page(view, "ed", v); st.caption("Double-click a cell to edit. Changes are applied only after you review and confirm.")
        edited = st.data_editor(page, key=f"ed_grid_{v}_{ep}_{hash(tuple(page.index[:3]))}_{len(page)}", num_rows="fixed", width="stretch")
        edits = ee.diff_cells(page, edited)
        if not edits: st.caption("No changes yet."); return
        st.markdown(f"**{len(edits)} cell(s) changed**"); tables.render_table(pd.DataFrame([{"Row": i, "Column": c, "Old": o, "New": n} for i, c, o, n in edits[:200]]))
        a, b = st.columns([1, 1])
        if a.button("Apply changes", type="primary", key="ed_apply"):
            try: new, _ = ee.apply_cell_edits(df, [(i, c, n) for i, c, o, n in edits])
            except ValueError as e: st.error(str(e)); return
            _commit(ws, new, f"Edit cells ({len(edits)})", "Edit cells", sorted({c for _, c, _, _ in edits}), {"cells": len(edits)})
        if b.button("Discard", key="ed_discard"): st.session_state["ed_epoch"] = ep + 1; st.rerun()
    elif mode == "Add record":
        if df.shape[1] > 40: st.warning("Adding records is limited to datasets with 40 columns or fewer."); return
        st.caption("Leave a field empty for a missing value."); vals = {}; cols = st.columns(3)
        for i, c in enumerate(df.columns): vals[c] = cols[i % 3].text_input(f"{c}  ·  {df[c].dtype}", key=f"ed_add_{v}_{ep}_{c}")
        try: _, prev = ee.add_record(df, vals); ok = True; tables.render_table(prev)
        except ValueError as e: ok = False; st.error(str(e))
        if st.button("Add record", type="primary", disabled=not ok or not any(x.strip() for x in vals.values()), key="ed_add_btn"):
            new, _ = ee.add_record(df, vals); _commit(ws, new, "Add record", "Add record", list(df.columns), {"rows": 1})
    elif mode == "Delete records":
        if len(view) == 0: st.info("No records to delete."); return
        st.markdown("**Delete selected records** (tick rows on this page)"); page = _page(view, "dl", v)
        sel = st.data_editor(page.assign(**{"✓ Delete": False}), key=f"dl_grid_{v}_{ep}_{len(page)}", num_rows="fixed", disabled=list(page.columns), width="stretch")
        labels = list(sel.index[sel["✓ Delete"]])
        if labels:
            st.warning(f"{len(labels)} record(s) will be deleted.", icon=":material/warning:"); tables.render_table(_with_row(page.loc[labels]).head(20))
            if st.checkbox(f"I confirm deleting these {len(labels)} records", key=f"dl_ok_{v}_{ep}") and st.button("Delete selected", type="primary", key="dl_btn"):
                new, _ = ee.delete_rows(df, labels); _commit(ws, new, f"Delete {len(labels)} records", "Delete records", [], {"rows": len(labels)})
        if mask is not None and int(mask.sum()):
            st.divider(); n = int(mask.sum()); st.markdown(f"**Delete ALL {n:,} records matching the applied filter**")
            tables.render_table(_with_row(view.head(10))); st.caption(f"Preview of the first 10 of {n:,} records that would be deleted.")
            if st.checkbox(f"I confirm deleting all {n:,} filtered records", key=f"dla_ok_{v}_{ep}") and st.button("Delete all filtered records", type="primary", key="dla_btn"):
                new, _ = ee.delete_rows(df, list(view.index)); _commit(ws, new, f"Delete {n} filtered records", "Delete filtered records", [], {"rows": n})
    else:
        c = st.columns(2); col = c[0].selectbox("Column to update", list(df.columns), key=f"bu_c_{v}"); val = c[1].text_input("New value (empty = missing)", key=f"bu_v_{v}_{ep}")
        m = mask if mask is not None else pd.Series(True, index=df.index)
        st.write(f"This will update **{int(m.sum()):,}** record(s)" + (" matching the applied filter." if mask is not None else " (NO filter applied: every record!)."))
        try:
            new, info = ee.bulk_update(df, m, col, val); st.write(f"{info['changed']:,} would actually change (the rest already have this value)."); st.markdown("**Current values being replaced**")
            tables.render_table(info["old_values"].rename_axis("Old value").reset_index(name="Records").astype({"Old value": "string"}))
            sample = df[m].head(5)[[col]].assign(**{"New value": [info["new_value"]] * min(5, int(m.sum()))}); tables.render_table(_with_row(sample))
            ok = st.checkbox("I confirm this bulk update" + (" on ALL records" if mask is None else ""), key=f"bu_ok_{v}_{ep}")
            if ok and st.button("Apply bulk update", type="primary", key="bu_btn"): _commit(ws, new, f"Bulk update {col} ({info['matched']} records)", "Bulk update", [col], {"value": str(val), "records": info["matched"]})
        except ValueError as e: st.warning(str(e))
