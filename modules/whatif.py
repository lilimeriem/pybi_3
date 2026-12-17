"""What-if analysis runs on copies and never commits scenario data to Workspace."""
import json
import pandas as pd
import plotly.express as px
import streamlit as st
from components import state, tables, cards
from core import scenario_engine as se, storage

def _k(name):
    ws=state.get_ws(); bucket=state.dataset_state("whatif") if ws.loaded else {}
    return state.widget_key("whatif", f"{name}_{bucket.get('epoch',0)}", versioned=True)

def _add_operation(ws, draft):
    st.markdown("#### Add an assumption")
    typ = st.selectbox("Change type", ["Increase by percent", "Decrease by percent", "Add fixed amount", "Subtract fixed amount", "Multiply by factor", "Set value", "Formula / derived KPI"], key=_k("op_type"))
    nums = [c for c in ws.df.columns if pd.api.types.is_numeric_dtype(ws.df[c])]
    if typ == "Formula / derived KPI":
        name = st.text_input("New KPI column", key=_k("formula_name"))
        st.caption("Use [Column names] with +, -, *, /, **, and parentheses. No functions or executable code are accepted.")
        expression = st.text_input("Formula", key=_k("formula_expression"), placeholder="[Quantity] * [Unit Price]")
        op = {"type":"formula", "name":name.strip(), "expression":expression}
        disabled = not name.strip() or not expression.strip()
    else:
        col = st.selectbox("Numeric column", nums, key=_k("op_column")) if nums else None
        operation = {"Increase by percent":"percent", "Decrease by percent":"percent", "Add fixed amount":"add", "Subtract fixed amount":"subtract", "Multiply by factor":"multiply", "Set value":"set"}[typ]
        value = st.number_input("Value", value=10.0 if operation in ("percent", "add", "subtract") else 1.0, key=_k("op_value"))
        if typ == "Decrease by percent": value = -abs(value)
        where_cols = ["All rows"] + list(ws.df.columns)
        where_col = st.selectbox("Apply to", where_cols, key=_k("where_col"))
        where = None
        if where_col != "All rows":
            series = ws.df[where_col]
            if pd.api.types.is_numeric_dtype(series):
                cmp = st.selectbox("Condition", ["greater than", "at least", "less than", "at most", "equals"], key=_k("where_op"))
                val = st.number_input("Condition value", value=0.0, key=_k("where_value"))
                where = {"col":where_col, "op":{"greater than":"gt", "at least":"ge", "less than":"lt", "at most":"le", "equals":"eq"}[cmp], "value":val}
            else:
                categories = series.dropna().astype(str).value_counts().head(1000).index.tolist()
                cat = st.selectbox("Category", categories, key=_k("where_category")) if categories else None
                if cat is not None: where = {"col":where_col, "op":"eq", "value":cat}
        op = {"type":operation, "column":col, "value":float(value), "where":where}
        disabled = col is None
    if st.button("Add assumption", key=_k("add_op"), disabled=disabled):
        try: se.apply_operation(ws.df, op); draft["operations"].append(op); st.rerun()
        except (ValueError, KeyError, TypeError) as exc: st.error(str(exc))

def _render_ops(draft):
    if not draft["operations"]: st.caption("No assumptions added yet."); return
    for i, op in enumerate(draft["operations"]):
        label = f"{op.get('type')} · {op.get('column', op.get('name', ''))} · {op.get('value', op.get('expression',''))}"
        a,b,c=st.columns([5,1,1]); a.write(label)
        if b.button("↑", key=_k(f"up_{i}"), disabled=i==0): draft["operations"][i-1],draft["operations"][i]=draft["operations"][i],draft["operations"][i-1]; st.rerun()
        if c.button("↓",key=_k(f"down_{i}"),disabled=i==len(draft["operations"])-1): draft["operations"][i+1],draft["operations"][i]=draft["operations"][i],draft["operations"][i+1]; st.rerun()
        if c.button("Remove", key=_k(f"remove_{i}")): draft["operations"].pop(i); st.rerun()

def render():
    ws=state.require()
    if ws is None:return
    bucket=state.dataset_state("whatif")
    draft=bucket.setdefault("scenario", {"name":"Untitled scenario","operations":[]})
    bucket.setdefault("epoch",0)
    st.markdown("Scenarios use isolated copies of the active working data. Simulated values do not update your dataset.")
    saved=storage.list_objects("scenario"); names=[s["name"] for s in saved]
    a,b=st.columns([3,1]); pick=a.selectbox("Saved scenario", [""]+names, key=_k("saved_pick"))
    if b.button("Load", key=_k("load_saved"), disabled=not pick):
        record=storage.get_object("scenario",pick); draft.clear(); draft.update(record["payload"]); draft["saved_name"]=record["name"]
        draft["saved_fingerprint"]=record["fingerprint"]; bucket.pop("preview",None); bucket["epoch"]+=1; st.rerun()
    if draft.get("saved_fingerprint") and draft["saved_fingerprint"]!=ws.content_fingerprint:
        st.warning("This scenario was saved for a different dataset. Review its target columns before running it.")
    draft["name"]=st.text_input("Scenario name", draft.get("name","Untitled scenario"), key=_k("scenario_name"))
    c=st.columns(3)
    if c[0].button("New scenario", key=_k("new")): bucket["scenario"]={"name":"Untitled scenario","operations":[]}; bucket.pop("preview",None); bucket["epoch"]+=1; st.rerun()
    if c[1].button("Duplicate scenario", key=_k("duplicate")):
        bucket["scenario"]={"name":draft["name"]+" copy","operations":[dict(x) for x in draft["operations"]]}; bucket.pop("preview",None); bucket["epoch"]+=1; st.rerun()
    if c[2].button("Reset assumptions", key=_k("reset")): draft["operations"].clear(); bucket.pop("preview",None); bucket["epoch"]+=1; st.rerun()
    _add_operation(ws,draft); _render_ops(draft)
    numeric=[c for c in ws.df.columns if pd.api.types.is_numeric_dtype(ws.df[c])]
    numeric += [o["name"] for o in draft["operations"] if o.get("type")=="formula" and o.get("name") and o["name"] not in numeric]
    if not numeric: st.info("Select a dataset with numerical measures to compare scenario outcomes."); return
    kpi=st.multiselect("KPIs to compare", numeric, default=numeric[:min(3,len(numeric))], key=_k("kpis"))
    agg=st.selectbox("KPI calculation",["sum","mean","median","min","max"],key=_k("kpi_aggregation"))
    if st.button("Run scenario",type="primary",key=_k("run")):
        try:
            frame,log=se.run(ws.df,draft["operations"])
            bucket["preview"]={"dataset_id":ws.dataset_id,"version":ws.version,"frame":frame,"log":log}
            run_specs=bucket.setdefault("runs",{})
            run_specs[draft["name"]]={"operations":[dict(x) for x in draft["operations"]],"version":ws.version}
            while len(run_specs)>8: run_specs.pop(next(iter(run_specs)))
        except (ValueError,KeyError,TypeError,OverflowError) as exc: st.error(str(exc))
    preview=bucket.get("preview")
    if preview and (preview["dataset_id"]!=ws.dataset_id or preview["version"]!=ws.version): bucket.pop("preview",None); preview=None
    if preview:
        frame=preview["frame"]
        st.markdown("#### Scenario impact")
        rows={"Baseline":ws.df}
        for name,spec in bucket.get("runs",{}).items():
            if spec["version"]==ws.version:
                try: rows[name]=se.run(ws.df,spec["operations"])[0]
                except (ValueError,KeyError,TypeError): pass
        comparison=se.compare(ws.df,{k:v for k,v in rows.items() if k!="Baseline"},kpi,agg)
        if len(comparison):
            table=comparison.copy()
            for col in kpi:
                base=table.loc[table["Scenario"]=="Baseline",col].iloc[0]
                table[f"{col} change"] = table[col]-base
                table[f"{col} change %"] = (table[col]-base)/abs(base)*100 if pd.notna(base) and base!=0 else float("nan")
            tables.render_table(table.round(3))
            long=comparison.melt(id_vars="Scenario",var_name="KPI",value_name=agg.title())
            state.plot(px.bar(long,x="KPI",y=agg.title(),color="Scenario",barmode="group",title="Baseline and scenario KPI comparison"))
        st.markdown("#### Assumptions applied"); tables.render_table(pd.DataFrame(preview["log"]))
        st.caption("These results are hypothetical and are not forecasts or guaranteed real-world outcomes.")
        st.download_button("Download simulated data (CSV)",frame.to_csv(index=False).encode("utf-8"),"pybi_scenario.csv","text/csv",key=_k("download"))
    st.divider()
    n=st.text_input("Save as new scenario",draft["name"],key=_k("save_name"))
    x,y=st.columns(2)
    if x.button("Save new",key=_k("save_new"),disabled=not n.strip()):
        try:
            storage.save_object("scenario",n,draft,ws.content_fingerprint); draft["saved_name"]=n; st.success("Scenario saved.")
        except (ValueError,FileExistsError) as exc: st.error(str(exc))
    if y.button("Update saved scenario",key=_k("update"),disabled=not draft.get("saved_name")):
        try: storage.save_object("scenario",draft["saved_name"],draft,ws.content_fingerprint,update=True); st.success("Scenario updated.")
        except (ValueError,FileExistsError) as exc: st.error(str(exc))
