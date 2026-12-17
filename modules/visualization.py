"""Interactive chart workspace and locally saved dashboard builder."""
import json
import uuid
import pandas as pd
import streamlit as st

from components import state, cards, tables, theme
from core import storage
from core import visualization_engine as ve
from core import filter_engine as fe
from core.data_profiler import parse_dates


def _spec_from_recommendation(item):
    return {k: item[k] for k in ("kind","x","y","title","columns","method","top_n","aggregation","frequency","score","why","learn") if k in item}


def _render_chart(df, spec, key):
    try:
        limit=storage.get_preferences({"viz_sample_limit":50000}).get("viz_sample_limit",50000)
        fig, data, sampled = ve.build_chart(df, spec, max_points=int(limit))
        state.plot(fig, spec.get("title"), key=state.widget_key("viz", f"{key}_plot"))
        if sampled: st.caption(f"Chart rendered from a reproducible sample of {int(limit):,} rows. Summary calculations use the full filtered data where supported.")
        with st.expander(f"Chart data · {key}", expanded=False):
            tables.render_table(data.head(200))
            if len(data) > 200: st.caption(f"Showing 200 of {len(data):,} rows here. Download for the complete chart data.")
            st.download_button("Download chart data (CSV)", data.to_csv(index=False).encode("utf-8"), f"{key}_chart_data.csv", "text/csv", key=f"dl_{key}")
    except (ValueError, KeyError, TypeError) as exc:
        st.warning(f"This dashboard component needs attention: {exc}")


def _filtered_data(df, draft, uid):
    all_cols = list(df.columns)
    st.markdown("#### Dashboard filters")
    if not all_cols:
        return df
    existing = draft.get("filters", [])
    count = st.select_slider("Number of active filters", options=[0, 1, 2, 3], value=min(3, len(existing)), key=state.widget_key("viz", "filter_count"))
    filters, date_columns = [], set()
    for i in range(count):
        old = existing[i] if i < len(existing) else {}
        old_col = old.get("col")
        default_index = all_cols.index(old_col) if old_col in all_cols else min(i, len(all_cols)-1)
        with st.container(border=True):
            col = st.selectbox(f"Filter {i+1} column", all_cols, index=default_index, key=state.widget_key("viz", f"filter_col_{i}"))
            kind = fe.filter_kind(df, col)
            if kind == "numeric":
                vals = pd.to_numeric(df[col], errors="coerce").replace([float("inf"),float("-inf")],pd.NA).dropna()
                if len(vals):
                    lo, hi = float(vals.min()), float(vals.max())
                    selected = st.slider(f"Filter {i+1} range", lo, hi, (lo,hi), key=state.widget_key("viz", f"filter_num_{i}", versioned=True)) if lo < hi else (lo,hi)
                    filters.append({"col":col,"op":"between","value":selected[0],"value2":selected[1]})
            elif kind == "datetime":
                dates = df[col] if pd.api.types.is_datetime64_any_dtype(df[col]) else parse_dates(df[col])[0]
                valid = dates.dropna()
                if len(valid):
                    date_range = st.date_input(f"Filter {i+1} dates", value=(valid.min().date(),valid.max().date()), key=state.widget_key("viz", f"filter_date_{i}", versioned=True))
                    if isinstance(date_range, tuple) and len(date_range)==2:
                        filters.append({"col":col,"op":"between","value":str(date_range[0]),"value2":str(date_range[1])}); date_columns.add(col)
            else:
                mode=st.radio(f"Filter {i+1} type",["Category selection","Text search"],horizontal=True,key=state.widget_key("viz",f"filter_text_mode_{i}"))
                if mode=="Text search":
                    query=st.text_input(f"Filter {i+1} contains",key=state.widget_key("viz",f"filter_search_{i}",versioned=True))
                    if query: filters.append({"col":col,"op":"contains","value":query,"cs":False})
                else:
                    values=df[col].dropna().astype(str).value_counts().head(1000).index.tolist()
                    selected=st.multiselect(f"Filter {i+1} categories",values,key=state.widget_key("viz",f"filter_cat_{i}",versioned=True))
                    if selected: filters.append({"col":col,"op":"in","values":selected})
    draft["filters"] = filters
    if count and st.button("Clear filters", key=state.widget_key("viz", "clear_filters")):
        draft["filters"] = []; st.rerun()
    if filters:
        try:
            mask = pd.Series(True,index=df.index)
            for spec in filters:
                if spec["col"] in date_columns:
                    d=df[spec["col"]] if pd.api.types.is_datetime64_any_dtype(df[spec["col"]]) else parse_dates(df[spec["col"]])[0]
                    start,end=pd.Timestamp(spec["value"]),pd.Timestamp(spec["value2"])+pd.Timedelta(days=1)-pd.Timedelta(1,"ns")
                    mask &= d.between(start,end).fillna(False)
                else: mask &= fe.condition_mask(df,spec)
            filtered=df.loc[mask]
            st.caption(f"{len(filtered):,} of {len(df):,} rows match all {len(filters)} active filters (AND logic).")
            return filtered
        except (ValueError,KeyError) as exc: st.warning(f"Filter could not be applied: {exc}")
    return df


def _add_component(df, draft, uid):
    st.markdown("#### Add a dashboard component")
    groups = ve.column_groups(df)
    typ = st.selectbox("Component", ["Chart", "KPI", "Table", "Text"], key=state.widget_key("viz", "component_type"))
    if typ == "Text":
        body = st.text_area("Text", key=state.widget_key("viz", "text_body"), placeholder="Add a note or interpretation")
        if st.button("Add text block", key=state.widget_key("viz", "add_text"), disabled=not body.strip()):
            draft["components"].append({"id": uuid.uuid4().hex, "type": "text", "text": body.strip(), "title": "Note"}); st.rerun()
        return
    if typ == "Table":
        cols = st.multiselect("Columns", list(df.columns), default=list(df.columns[:min(6, len(df.columns))]), key=state.widget_key("viz", "table_cols"))
        title = st.text_input("Title", "Data table", key=state.widget_key("viz", "table_title"))
        row_limit=st.slider("Rows to show",10,500,100,10,key=state.widget_key("viz","table_limit"))
        precision=st.slider("Numeric decimal places",0,8,3,key=state.widget_key("viz","table_precision"))
        sort_col=st.selectbox("Sort by",["(source order)"]+cols,key=state.widget_key("viz","table_sort")) if cols else "(source order)"
        if st.button("Add table", key=state.widget_key("viz", "add_table"), disabled=not cols):
            draft["components"].append({"id": uuid.uuid4().hex, "type": "table", "columns": cols, "title": title,"row_limit":row_limit,"precision":precision,"sort_by":None if sort_col=="(source order)" else sort_col,"ascending":True,"width":1}); st.rerun()
        return
    if typ == "KPI":
        col = st.selectbox("Numeric measure", groups["numeric"], key=state.widget_key("viz", "kpi_col")) if groups["numeric"] else None
        agg = st.selectbox("Aggregation", ["sum", "mean", "median", "min", "max", "count", "std"], key=state.widget_key("viz", "kpi_agg"))
        title = st.text_input("KPI label", value=f"{agg.title()} {col}" if col else "KPI", key=state.widget_key("viz", "kpi_title"))
        if st.button("Add KPI", key=state.widget_key("viz", "add_kpi"), disabled=not col):
            draft["components"].append({"id": uuid.uuid4().hex, "type": "kpi", "column": col, "aggregation": agg, "title": title}); st.rerun()
        return
    kinds = ["histogram", "density", "ecdf", "box", "violin", "strip", "bar", "pareto", "lollipop", "pie", "donut", "treemap", "sunburst", "scatter", "bubble", "hexbin", "joint", "line", "area", "calendar_heatmap", "time_box", "correlation", "correlation_pairs", "scatter_matrix", "qq", "lag", "autocorrelation", "missingness", "waterfall"]
    kind = st.selectbox("Chart type", kinds, key=state.widget_key("viz", "chart_kind"))
    if kind in {"correlation","correlation_pairs"}:
        numeric = st.multiselect("Numeric columns", groups["numeric"], default=groups["numeric"][:min(5, len(groups["numeric"]))], key=state.widget_key("viz", "corr_cols"))
        spec = {"kind": kind, "columns": numeric, "method": st.selectbox("Method", ["pearson", "spearman", "kendall"], key=state.widget_key("viz", "corr_method")), "title": "Correlation"}
        x = y = None
    elif kind=="sunburst":
        hierarchy=st.multiselect("Hierarchy levels (2–4)",groups["categorical"],default=groups["categorical"][:min(2,len(groups["categorical"]))],key=state.widget_key("viz","sunburst_path"))
        measure=st.selectbox("Values",["Record count"]+groups["numeric"],key=state.widget_key("viz","sunburst_measure"))
        spec={"kind":kind,"columns":hierarchy,"title":st.text_input("Chart title","Hierarchical composition",key=state.widget_key("viz","sunburst_title"))}
        if measure!="Record count": spec["y"]=measure;spec["aggregation"]=st.selectbox("Aggregation",["sum","mean","median","min","max"],key=state.widget_key("viz","sunburst_agg"))
        x=y=None
    else:
        xchoices = groups["numeric"] if kind in ("histogram", "density", "ecdf", "box", "violin", "strip", "qq", "lag", "autocorrelation") else groups["categorical"] if kind in ("pie", "donut", "treemap", "pareto","lollipop","waterfall") else groups["datetime"] if kind in ("calendar_heatmap","time_box") else list(df.columns)
        x = st.selectbox("X variable", xchoices, key=state.widget_key("viz", "chart_x")) if xchoices else None
        ychoices = groups["numeric"]
        y = st.selectbox("Y variable", ychoices, key=state.widget_key("viz", "chart_y")) if kind in ("scatter", "bubble", "hexbin", "joint", "line", "area","time_box") and ychoices else None
        spec = {"kind": kind, "x": x, "y": y, "title": st.text_input("Chart title", value=f"{kind.title()} of {x}" if x else "Chart", key=state.widget_key("viz", "chart_title"))}
        if kind == "bubble" and groups["numeric"]:
            spec["size"] = st.selectbox("Bubble size", groups["numeric"], key=state.widget_key("viz", "bubble_size"))
        if kind in {"bar","waterfall","lollipop"}:
            agg = st.selectbox("Aggregate measure (optional)", ["Record count"] + groups["numeric"], key=state.widget_key("viz", "bar_measure"))
            if agg != "Record count":
                spec["y"] = agg
                spec["aggregation"] = st.selectbox("Aggregation", ["sum", "mean", "median", "min", "max", "std"], key=state.widget_key("viz", "bar_agg"))
                spec["barmode"] = st.selectbox("Grouping", ["group", "stack", "relative", "percent"], format_func=lambda value:{"group":"Grouped","stack":"Stacked","relative":"Stacked with positive/negative","percent":"100% stacked"}[value],key=state.widget_key("viz", "bar_mode"))
            else: spec["horizontal"] = st.checkbox("Horizontal bars", value=True, key=state.widget_key("viz", "bar_horizontal"))
            order=st.selectbox("Order",["Value descending","Value ascending","Source category order"],key=state.widget_key("viz","bar_order"))
            spec["sort_order"]={"Value descending":"value_desc","Value ascending":"value_asc","Source category order":"category"}[order]
            spec["descending"]=order!="Value ascending"
            spec["top_n"] = st.slider("Top categories", 5, 50, 20, key=state.widget_key("viz", "top_n"))
        if kind in {"scatter","bubble"}: spec["trendline"] = st.checkbox("Add linear trend", key=state.widget_key("viz", "trendline"))
        if kind in {"line","area","time_box"} and x and (y or kind!="time_box"):
            spec["aggregate_by_time"] = st.checkbox("Aggregate over time", key=state.widget_key("viz", "time_agg_toggle"))
            if spec.pop("aggregate_by_time"):
                spec["aggregation"] = st.selectbox("Aggregation", ["mean", "sum", "median", "min", "max", "count"], key=state.widget_key("viz", "time_agg"))
                spec["frequency"] = st.selectbox("Interval", ["D", "W", "MS", "QS", "YS"], format_func=lambda v: {"D":"Day", "W":"Week", "MS":"Month", "QS":"Quarter", "YS":"Year"}[v], key=state.widget_key("viz", "time_freq"))
            rolling=st.number_input("Moving-average window (0 disables)",min_value=0,max_value=365,value=0,key=state.widget_key("viz","rolling_window"))
            if rolling>=2: spec["rolling_window"]=int(rolling)
        if kind in {"scatter_matrix","correlation","correlation_pairs"}:
            spec["columns"]=st.multiselect("Numeric columns",groups["numeric"],default=groups["numeric"][:min(5,len(groups["numeric"]))],key=state.widget_key("viz","matrix_cols"))
        if kind in {"qq","lag","autocorrelation"}:
            spec["lag"]=st.slider("Lag",1,30,1,key=state.widget_key("viz","lag"))
            spec["max_lag"]=st.slider("Maximum autocorrelation lag",5,60,30,key=state.widget_key("viz","max_lag"))
        if kind in {"histogram","hexbin"}: spec["bins"]=st.slider("Bins",5,100,30,key=state.widget_key("viz","bins"))
        colors = [None] + list(df.columns)
        if kind not in {"qq","lag","autocorrelation","missingness","scatter_matrix","correlation","pareto","waterfall"}:
            spec["color"] = st.selectbox("Color group (optional)", colors, key=state.widget_key("viz", "chart_color"))
    spec["x_label"]=st.text_input("X-axis label (optional)",key=state.widget_key("viz","x_label"))
    spec["y_label"]=st.text_input("Y-axis label (optional)",key=state.widget_key("viz","y_label"))
    spec["height"]=st.slider("Chart height",250,800,400,50,key=state.widget_key("viz","chart_height"))
    spec["legend_position"]=st.selectbox("Legend",["default","bottom"],key=state.widget_key("viz","legend_position"))
    if st.button("Add component", type="primary", key=state.widget_key("viz", "add_chart")):
        try:
            ve.build_chart(df, spec)
            draft["components"].append({"id": uuid.uuid4().hex, "type": "chart", **spec}); st.rerun()
        except (ValueError, KeyError, TypeError) as exc: st.error(str(exc))


def _render_component(df, component, index):
    typ = component.get("type")
    if typ == "chart": _render_chart(df, component, f"dashboard_{index}")
    elif typ == "kpi":
        col, agg = component.get("column"), component.get("aggregation")
        if col not in df: st.warning(f"KPI column '{col}' is missing from this dataset."); return
        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if not len(values): st.info("No numeric values are available for this KPI."); return
        value = values.agg(agg) if agg != "count" else values.count()
        cards.kpi_card(component.get("title", col), f"{value:,.3g}", "analytics")
    elif typ == "table":
        cols = [c for c in component.get("columns", []) if c in df.columns]
        missing = set(component.get("columns", [])) - set(cols)
        if missing: st.warning("Missing table columns: " + ", ".join(sorted(missing)))
        if cols:
            st.markdown(f"**{component.get('title', 'Data table')}**")
            shown=df[cols].copy()
            if component.get("sort_by") in cols: shown=shown.sort_values(component["sort_by"],ascending=bool(component.get("ascending",True)),na_position="last")
            shown=shown.head(int(component.get("row_limit",200)))
            precision=int(component.get("precision",3))
            for c in shown.select_dtypes(include="number"): shown[c]=shown[c].round(precision)
            shown=shown.rename(columns=component.get("labels",{}))
            tables.render_table(shown)
            if len(df) > len(shown): st.caption(f"Table preview shows {len(shown):,} of {len(df):,} filtered rows.")
    elif typ == "text": st.markdown(f"**{component.get('title', 'Note')}**\n\n{component.get('text', '')}")


def _edit_component(df, component, index):
    with st.expander("Edit component",expanded=False):
        with st.form(state.widget_key("viz",f"edit_form_{index}")):
            updated=dict(component)
            updated["title"]=st.text_input("Title",component.get("title",component.get("kind","Component")),key=state.widget_key("viz",f"edit_title_{index}"))
            updated["width"]=st.selectbox("Width in dashboard columns",[1,2,3],index=min(2,max(0,int(component.get("width",1))-1)),key=state.widget_key("viz",f"edit_width_{index}"))
            if component.get("type")=="chart":
                groups=ve.column_groups(df)
                chart_kinds=["histogram","density","ecdf","box","violin","strip","bar","pareto","lollipop","pie","donut","treemap","sunburst","scatter","bubble","hexbin","joint","line","area","calendar_heatmap","time_box","correlation","correlation_pairs","scatter_matrix","qq","lag","autocorrelation","missingness","waterfall"]
                old_kind=component.get("kind","bar")
                updated["kind"]=st.selectbox("Chart",chart_kinds,index=chart_kinds.index(old_kind) if old_kind in chart_kinds else 0,key=state.widget_key("viz",f"edit_kind_{index}"))
                kind=updated["kind"]
                if kind in {"correlation","correlation_pairs","scatter_matrix"}:
                    updated["columns"]=st.multiselect("Numeric columns",groups["numeric"],default=[c for c in component.get("columns",[]) if c in groups["numeric"]],key=state.widget_key("viz",f"edit_columns_{index}"))
                elif kind=="sunburst":
                    updated["columns"]=st.multiselect("Hierarchy levels",groups["categorical"],default=[c for c in component.get("columns",[]) if c in groups["categorical"]],key=state.widget_key("viz",f"edit_columns_{index}"))
                elif kind!="missingness":
                    options=groups["numeric"] if kind in {"histogram","density","ecdf","box","violin","strip","qq","lag","autocorrelation"} else groups["categorical"] if kind in {"pie","donut","treemap","pareto","lollipop","waterfall"} else groups["datetime"] if kind in {"calendar_heatmap","time_box"} else list(df.columns)
                    old_x=component.get("x"); x=st.selectbox("X variable",options,index=options.index(old_x) if old_x in options else 0,key=state.widget_key("viz",f"edit_x_{index}")) if options else None
                    updated["x"]=x
                    ys=groups["numeric"]
                    if kind in {"scatter","bubble","hexbin","joint","line","area","time_box","waterfall","lollipop"} and ys:
                        old_y=component.get("y"); updated["y"]=st.selectbox("Y variable",ys,index=ys.index(old_y) if old_y in ys else 0,key=state.widget_key("viz",f"edit_y_{index}"))
                    if kind=="bubble" and ys:
                        size=component.get("size"); updated["size"]=st.selectbox("Bubble size",ys,index=ys.index(size) if size in ys else 0,key=state.widget_key("viz",f"edit_size_{index}"))
                updated["x_label"]=st.text_input("X-axis label",component.get("x_label",""),key=state.widget_key("viz",f"edit_xlabel_{index}"))
                updated["y_label"]=st.text_input("Y-axis label",component.get("y_label",""),key=state.widget_key("viz",f"edit_ylabel_{index}"))
                color_options=[None]+list(df.columns);old_color=component.get("color")
                updated["color"]=st.selectbox("Color group",color_options,index=color_options.index(old_color) if old_color in color_options else 0,key=state.widget_key("viz",f"edit_color_{index}"))
                updated["height"]=st.slider("Chart height",250,800,int(component.get("height",400)),50,key=state.widget_key("viz",f"edit_height_{index}"))
                if kind=="scatter": updated["trendline"]=st.checkbox("Linear trend",value=component.get("trendline",False),key=state.widget_key("viz",f"edit_trend_{index}"))
            elif component.get("type")=="table":
                updated["columns"]=st.multiselect("Visible columns, in display order",list(df.columns),default=[c for c in component.get("columns",[]) if c in df.columns],key=state.widget_key("viz",f"edit_tablecols_{index}"))
                updated["row_limit"]=st.slider("Rows",10,500,int(component.get("row_limit",200)),10,key=state.widget_key("viz",f"edit_rows_{index}"))
                updated["precision"]=st.slider("Numeric decimal places",0,8,int(component.get("precision",3)),key=state.widget_key("viz",f"edit_precision_{index}"))
                sort_opts=["(source order)"]+updated["columns"];old_sort=component.get("sort_by") or "(source order)"
                sort_by=st.selectbox("Sort rows by",sort_opts,index=sort_opts.index(old_sort) if old_sort in sort_opts else 0,key=state.widget_key("viz",f"edit_sort_{index}"))
                updated["sort_by"]=None if sort_by=="(source order)" else sort_by
                updated["ascending"]=st.checkbox("Ascending order",value=component.get("ascending",True),key=state.widget_key("viz",f"edit_asc_{index}"))
                labels=dict(component.get("labels",{}))
                with st.expander("Rename displayed columns"):
                    for col_name in updated["columns"]: labels[col_name]=st.text_input(f"Label for {col_name}",labels.get(col_name,col_name),key=state.widget_key("viz",f"label_{index}_{col_name}"))
                updated["labels"]={c:v for c,v in labels.items() if c in updated["columns"] and v.strip()!=c}
            elif component.get("type")=="kpi":
                nums=ve.column_groups(df)["numeric"]
                if nums:
                    old=component.get("column");updated["column"]=st.selectbox("Measure",nums,index=nums.index(old) if old in nums else 0,key=state.widget_key("viz",f"edit_kpi_col_{index}"))
                    aggs=["sum","mean","median","min","max","count","std"];oldagg=component.get("aggregation","sum")
                    updated["aggregation"]=st.selectbox("Aggregation",aggs,index=aggs.index(oldagg) if oldagg in aggs else 0,key=state.widget_key("viz",f"edit_kpi_agg_{index}"))
            elif component.get("type")=="text": updated["text"]=st.text_area("Text",component.get("text",""),key=state.widget_key("viz",f"edit_text_{index}"))
            submitted=st.form_submit_button("Apply component edits")
        if submitted:
            try:
                if updated.get("type")=="chart": ve.build_chart(df,updated)
                component.clear();component.update(updated);st.success("Component updated.");st.rerun()
            except (ValueError,KeyError,TypeError) as exc: st.error(f"Could not apply these chart settings: {exc}")


def render():
    ws = state.require()
    if ws is None: return
    bucket = state.dataset_state("visualization")
    draft = bucket.setdefault("dashboard", {"name": "Untitled dashboard", "components": [], "filters": [], "layout": 2})
    # Migrate older saved/in-session definitions and repair accidental repeated IDs.
    seen_ids = set()
    for component in draft.setdefault("components", []):
        component_id = component.get("id")
        if not component_id or component_id in seen_ids:
            component["id"] = uuid.uuid4().hex
        seen_ids.add(component["id"])
    saved = storage.list_objects("dashboard")
    st.markdown("Build and save dashboards from the active dataset. Filters affect dashboard components only; they never change workspace data.")
    saved_names = [o["name"] for o in saved]
    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        pick = st.selectbox("Saved dashboard", [""] + saved_names, key=state.widget_key("viz", "saved_pick"))
    with c2:
        if st.button("Load dashboard", key=state.widget_key("viz", "load_saved"), disabled=not pick):
            record = storage.get_object("dashboard", pick)
            if record:
                draft.clear(); draft.update(record["payload"]); draft["saved_name"] = record["name"]; draft["saved_fingerprint"] = record["fingerprint"]
                if record["fingerprint"] != ws.content_fingerprint: st.warning("This dashboard was saved for different data. Components will be checked for compatible columns.")
                st.rerun()
    with c3:
        layout = st.selectbox("Columns", [1, 2, 3], index=int(draft.get("layout", 2)) - 1, key=state.widget_key("viz", "layout"))
        draft["layout"] = layout
    draft["name"] = st.text_input("Dashboard name", draft.get("name", "Untitled dashboard"), key=state.widget_key("viz", "dashboard_name"))
    active_saved=draft.get("saved_name")
    if active_saved:
        current_saved=storage.get_object("dashboard",active_saved)
        payload_now={k:v for k,v in draft.items() if k not in ("saved_name","saved_fingerprint")}
        if current_saved and payload_now!=current_saved["payload"]: st.warning("Unsaved dashboard changes")
        else: st.caption("All dashboard changes are saved.")
    st.markdown("### Recommendations")
    raw_recs = ve.recommend(ws.df)
    recs, rejected = [], []
    for candidate in raw_recs:
        try:
            ve.build_chart(ws.df, _spec_from_recommendation(candidate))
            recs.append(candidate)
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append(f"{candidate.get('title', candidate.get('kind', 'Chart'))}: {exc}")
    if rejected:
        with st.expander(f"{len(rejected)} chart recommendation(s) skipped"):
            for reason in rejected: st.caption(reason)
    if not recs: st.info("No compatible chart recommendations were found. Check that the dataset has usable columns.")
    else:
        for i, rec in enumerate(recs):
            rec_id=f"{rec.get('kind')}:{rec.get('x')}:{rec.get('y')}:{rec['title']}"
            if rec_id in draft.setdefault("rejected_recommendations",[]): continue
            already_added = any(c.get("type") == "chart" and c.get("recommendation_id") == rec_id
                                for c in draft.get("components", []))
            with st.container(border=True):
                a,b,c=st.columns([4,1,1]);a.markdown(f"**{rec['title']}**  \n{rec['why']}  \n*{rec['learn']}*")
                if already_added:
                    b.caption("Added")
                elif b.button("Add", key=state.widget_key("viz", f"rec_{i}")):
                    try:
                        spec = _spec_from_recommendation(rec); ve.build_chart(ws.df, spec)
                        draft["components"].append({"id": uuid.uuid4().hex, "type": "chart", "width":1, "recommendation_id":rec_id, **spec}); st.rerun()
                    except (ValueError, KeyError, TypeError) as exc: st.error(str(exc))
                if c.button("Dismiss",key=state.widget_key("viz",f"dismiss_{i}")):
                    draft["rejected_recommendations"].append(rec_id);st.rerun()
    with st.expander("Add components", expanded=True): _add_component(ws.df, draft, ws.dataset_id)
    filtered = _filtered_data(ws.df, draft, ws.dataset_id)
    st.markdown(f"### {draft['name']}  ·  {len(filtered):,} filtered rows")
    if not draft["components"]: cards.card("Your dashboard is empty", "Add a recommended chart, KPI, table, or note above.")
    else:
        rows=[];current=[];used=0
        for idx,component in enumerate(draft["components"]):
            span=min(layout,max(1,int(component.get("width",1))))
            if current and used+span>layout: rows.append((current,layout-used));current=[];used=0
            current.append((idx,component,span));used+=span
        if current: rows.append((current,layout-used))
        for row,remaining in rows:
            weights=[span for _,_,span in row]+([remaining] if remaining else [])
            columns=st.columns(weights)
            for (idx,component,span),col in zip(row,columns):
                with col:
                    st.markdown(f"#### {idx + 1}. {component.get('title', component.get('kind', component.get('type', 'Component')))}")
                    _render_component(filtered, component, component.get("id", f"component_{idx}"))
                    _edit_component(filtered,component,idx)
                    c = st.columns(4)
                    if c[0].button("↑", key=state.widget_key("viz", f"up_{idx}"), disabled=idx == 0):
                        draft["components"][idx - 1], draft["components"][idx] = draft["components"][idx], draft["components"][idx - 1]; st.rerun()
                    if c[1].button("↓", key=state.widget_key("viz", f"down_{idx}"), disabled=idx == len(draft["components"]) - 1):
                        draft["components"][idx + 1], draft["components"][idx] = draft["components"][idx], draft["components"][idx + 1]; st.rerun()
                    if c[2].button("Duplicate", key=state.widget_key("viz", f"dup_{idx}")):
                        clone = dict(component); clone["id"] = uuid.uuid4().hex
                        draft["components"].insert(idx + 1, clone); st.rerun()
                    if c[3].button("Remove", key=state.widget_key("viz", f"remove_{idx}")):
                        draft["components"].pop(idx); st.rerun()
    st.divider()
    s1, s2 = st.columns(2)
    new_name = s1.text_input("Save as new dashboard", draft.get("name", ""), key=state.widget_key("viz", "save_as_name"))
    if s1.button("Save new", type="primary", key=state.widget_key("viz", "save_new"), disabled=not new_name.strip()):
        try:
            payload = {k: v for k, v in draft.items() if k not in ("saved_name", "saved_fingerprint")}
            storage.save_object("dashboard", new_name, payload, ws.content_fingerprint)
            draft["saved_name"] = new_name; draft["saved_fingerprint"] = ws.content_fingerprint; st.success("Dashboard saved.")
        except (ValueError, FileExistsError) as exc: st.error(str(exc))
    saved_name = draft.get("saved_name")
    if s2.button("Update saved dashboard", key=state.widget_key("viz", "save_update"), disabled=not saved_name):
        try:
            payload = {k: v for k, v in draft.items() if k not in ("saved_name", "saved_fingerprint")}
            storage.save_object("dashboard", saved_name, payload, ws.content_fingerprint, update=True)
            draft["saved_fingerprint"] = ws.content_fingerprint; st.success("Saved dashboard updated.")
        except (ValueError, FileExistsError) as exc: st.error(str(exc))
    if saved_name:
        with st.expander("Rename or duplicate saved dashboard"):
            rn1,rn2=st.columns(2)
            rename_to=rn1.text_input("New dashboard name",saved_name,key=state.widget_key("viz","rename_dashboard"))
            if rn1.button("Rename saved dashboard",key=state.widget_key("viz","rename_dashboard_go"),disabled=not rename_to.strip() or rename_to.strip()==saved_name):
                try:
                    storage.rename_object("dashboard",saved_name,rename_to.strip());draft["saved_name"]=rename_to.strip();st.success("Dashboard renamed.");st.rerun()
                except (KeyError,ValueError) as exc: st.error(str(exc))
            duplicate_to=rn2.text_input("Copy name",f"{saved_name} copy",key=state.widget_key("viz","duplicate_dashboard"))
            if rn2.button("Duplicate dashboard",key=state.widget_key("viz","duplicate_dashboard_go"),disabled=not duplicate_to.strip()):
                try:
                    payload={k:v for k,v in draft.items() if k not in ("saved_name","saved_fingerprint")}
                    storage.save_object("dashboard",duplicate_to.strip(),payload,ws.content_fingerprint)
                    st.success("Dashboard copy saved.")
                except (ValueError,FileExistsError) as exc: st.error(str(exc))
    raw = json.dumps({"dataset_fingerprint": ws.content_fingerprint, "dashboard": draft}, ensure_ascii=False, indent=2)
    st.download_button("Export dashboard definition (JSON)", raw.encode("utf-8"), f"{draft['name'].strip().replace(' ', '_') or 'dashboard'}.json", "application/json", key=state.widget_key("viz", "export_json"))
    try:
        dashboard_html=ve.dashboard_to_html(filtered,draft,max_points=int(storage.get_preferences({"viz_sample_limit":50000}).get("viz_sample_limit",50000)))
        st.download_button("Export dashboard as HTML",dashboard_html.encode("utf-8"),f"{draft['name'].strip().replace(' ','_') or 'dashboard'}.html","text/html",key=state.widget_key("viz","export_html"))
    except (ValueError,TypeError) as exc: st.warning(f"HTML export could not be prepared: {exc}")
