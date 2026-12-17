"""Editable report snapshots with live preview and exports from the edited state."""
from copy import deepcopy
import json
import base64
import uuid
import pandas as pd
import plotly.io as pio
import plotly.express as px
import streamlit as st
from components import state, tables
from core import report_engine as re, storage, visualization_engine as ve

def _k(rid, epoch, name): return state.widget_key("reports", f"{rid}_{name}_{epoch}")

def _record_edit(bucket, report):
    bucket.setdefault("undo", []).append(deepcopy(report)); bucket["undo"] = bucket["undo"][-30:]; bucket["redo"] = []

def _render_section(report, section, epoch, bucket):
    sid=section["id"]
    section["title"]=st.text_input("Section heading",section.get("title","Section"),key=_k(report["report_id"],epoch,f"title_{sid}"))
    section["hidden"]=st.checkbox("Hide this section",value=section.get("hidden",False),key=_k(report["report_id"],epoch,f"hide_{sid}"))
    section["page_break_before"]=st.checkbox("Start on a new page",value=section.get("page_break_before",False),key=_k(report["report_id"],epoch,f"break_{sid}"))
    section["text"]=st.text_area("Text",section.get("text",""),height=90,key=_k(report["report_id"],epoch,f"body_{sid}"))
    if section.get("kind")=="chart" and section.get("figure_json"):
        c1,c2=st.columns(2)
        height=c1.slider("Chart height",250,800,int(section.get("chart_height",420)),25,key=_k(report["report_id"],epoch,f"chart_height_{sid}"))
        palette=c2.selectbox("Chart palette",["PyBI","Plotly","Safe","Set2","Pastel"],index=["PyBI","Plotly","Safe","Set2","Pastel"].index(section.get("chart_palette","PyBI")),key=_k(report["report_id"],epoch,f"chart_palette_{sid}"))
        section["chart_height"]=height; section["chart_palette"]=palette
        fig=pio.from_json(json.dumps(section["figure_json"]))
        colors={"PyBI":["#8650C8","#E77AB7","#4E9BD3","#8C74C8","#67B9A5"],"Plotly":px.colors.qualitative.Plotly,"Safe":px.colors.qualitative.Safe,"Set2":px.colors.qualitative.Set2,"Pastel":px.colors.qualitative.Pastel}
        fig.update_layout(title=section["title"],height=height,colorway=colors[palette])
        section["figure_json"]=json.loads(fig.to_json())
        state.plot(fig)
        if section.get("sampled"): st.caption("This chart uses a reproducible sample for display.")
    if section.get("kind")=="table" and section.get("columns") and section.get("rows"):
        cols=section["columns"]
        section["display_columns"]=st.multiselect("Displayed columns",cols,default=section.get("display_columns",cols),key=_k(report["report_id"],epoch,f"cols_{sid}"))
        section["precision"]=st.slider("Numeric precision",0,8,int(section.get("precision",3)),key=_k(report["report_id"],epoch,f"precision_{sid}"))
        with st.expander("Edit column labels"):
            labels=section.setdefault("column_labels",{})
            for col in section.get("display_columns",cols): labels[col]=st.text_input(f"Label: {col}",labels.get(col,col),key=_k(report["report_id"],epoch,f"label_{sid}_{col}"))
        frame=pd.DataFrame(section["rows"])
        visible=[c for c in section.get("display_columns",cols) if c in frame]
        if visible: tables.render_table(frame[visible].head(100))
        if len(frame)>100: st.caption(f"Preview shows 100 of {len(frame):,} records; exports contain all rows.")
    controls=st.columns(4)
    if controls[0].button("Move up",key=_k(report["report_id"],epoch,f"up_{sid}"),disabled=report["sections"].index(section)==0):
        i=report["sections"].index(section); _record_edit(bucket,report); report["sections"][i-1],report["sections"][i]=report["sections"][i],report["sections"][i-1]; bucket["epoch"]+=1; st.rerun()
    if controls[1].button("Move down",key=_k(report["report_id"],epoch,f"down_{sid}"),disabled=report["sections"].index(section)==len(report["sections"])-1):
        i=report["sections"].index(section); _record_edit(bucket,report); report["sections"][i+1],report["sections"][i]=report["sections"][i],report["sections"][i+1]; bucket["epoch"]+=1; st.rerun()
    if controls[2].button("Duplicate",key=_k(report["report_id"],epoch,f"dup_{sid}")):
        i=report["sections"].index(section); _record_edit(bucket,report); clone=deepcopy(section); clone["id"]=uuid.uuid4().hex; clone["title"] += " (copy)"; report["sections"].insert(i+1,clone); bucket["epoch"]+=1; st.rerun()
    if controls[3].button("Delete",key=_k(report["report_id"],epoch,f"del_{sid}")):
        _record_edit(bucket,report); report["sections"].remove(section); bucket["epoch"]+=1; st.rerun()

def render():
    ws=state.require()
    if ws is None:return
    bucket=state.dataset_state("reports")
    saved=storage.list_objects("report"); names=[x["name"] for x in saved]
    c1,c2=st.columns([3,1]); selected=c1.selectbox("Saved report",[""]+names,key=state.widget_key("reports","saved_pick"))
    if c2.button("Load",key=state.widget_key("reports","load"),disabled=not selected):
        obj=storage.get_object("report",selected); bucket["draft"]=obj["payload"]; bucket["saved_name"]=selected; bucket["saved_fingerprint"]=obj["fingerprint"]
        bucket["undo"],bucket["redo"],bucket["epoch"]=[],[],bucket.get("epoch",0)+1
        st.rerun()
    report=bucket.get("draft")
    if report:
        if report.get("fingerprint")!=ws.content_fingerprint or report.get("version")!=ws.version:
            st.warning("This report is a snapshot of another dataset version. Its exports remain tied to the report contents shown below.")
    else:
        st.markdown("Generate an editable report from real dataset results. Only selected sections with available evidence are included.")
        analyses={}
        ml_bucket=state.dataset_state("ml")
        ml_result=ml_bucket.get("supervised")
        if ml_result and ml_result.get("identity")==ws.dataset_id and ml_result.get("version")==ws.version: analyses["model"]=ml_result
        comparison=ml_bucket.get("comparison")
        if comparison and comparison.get("identity")==ws.dataset_id and comparison.get("version")==ws.version: analyses["comparison"]=comparison.get("table")
        viz_bucket=state.dataset_state("visualization"); dashboard=viz_bucket.get("dashboard") or {}
        analyses["dashboard"]=dashboard
        analyses["dashboard_frame"]=ve.apply_filters(ws.df,dashboard.get("filters",[]))
        templates={"General Data Analysis":["profile","quality","statistics","correlation"],"Data Quality Assessment":["profile","quality","duplicates","outliers"],
            "Statistical Analysis":["profile","statistics","correlation"],"Machine Learning Evaluation":["profile","model_evaluation","model_comparison","feature_importance","predictions"],
            "Business Intelligence":["profile","quality","statistics","correlation","visualizations","model_comparison"],"Comprehensive Dataset Analysis":["profile","quality","duplicates","outliers","columns","statistics","correlation","operations","visualizations","model_evaluation","model_comparison","feature_importance","predictions"]}
        selectable=["profile","quality","duplicates","outliers","columns","statistics","correlation","operations"]
        if any(c.get("type")=="chart" for c in dashboard.get("components",[])): selectable += ["visualizations"]
        if "model" in analyses: selectable += ["model_evaluation","feature_importance","predictions"]
        if "comparison" in analyses: selectable += ["model_comparison"]
        pref=storage.get_preferences({"report_template":"General Data Analysis"}).get("report_template","General Data Analysis")
        if pref not in templates: pref="General Data Analysis"
        template=st.selectbox("Report template",list(templates),index=list(templates).index(pref),key=state.widget_key("reports","template"))
        defaults=[x for x in templates[template] if x in selectable]
        selected_sections=st.multiselect("Sections",selectable,default=defaults,format_func=lambda k:re.SECTION_LABELS[k],key=state.widget_key("reports","sections"))
        if st.button("Generate report snapshot",type="primary",key=state.widget_key("reports","generate")):
            report=re.generate(ws.df,ws.name,ws.content_fingerprint,ws.version,ws.audit,selected_sections,analyses); report["report_id"]=uuid.uuid4().hex
            report["template"]=template; report["theme"]=storage.get_preferences({"report_theme":"light"}).get("report_theme","light")
            bucket["draft"]=report; bucket["generated"]=deepcopy(report); bucket["undo"],bucket["redo"],bucket["epoch"]=[],[],bucket.get("epoch",0)+1; st.rerun()
        return
    report=bucket["draft"]
    if "report_id" not in report: report["report_id"]=uuid.uuid4().hex
    epoch=bucket.setdefault("epoch",0)
    editor_col, preview_col = st.columns([1, 1], gap="large")
    preview_slot = preview_col.empty()
    with editor_col:
        st.markdown("### Report editor")
        controls=st.columns([1,1,2,2])
        if controls[0].button("Undo",key=_k(report["report_id"],epoch,"undo"),disabled=not bucket.get("undo")):
            bucket.setdefault("redo",[]).append(deepcopy(report)); bucket["draft"]=bucket["undo"].pop(); bucket["epoch"]+=1; st.rerun()
        if controls[1].button("Redo",key=_k(report["report_id"],epoch,"redo"),disabled=not bucket.get("redo")):
            bucket.setdefault("undo",[]).append(deepcopy(report)); bucket["draft"]=bucket["redo"].pop(); bucket["epoch"]+=1; st.rerun()
        before=deepcopy(report)
        report["title"]=st.text_input("Report title",report.get("title","Analysis report"),key=_k(report["report_id"],epoch,"report_title"))
        report["subtitle"]=st.text_input("Subtitle",report.get("subtitle",""),key=_k(report["report_id"],epoch,"subtitle"))
        report["cover_page"]=st.checkbox("Include a cover page",value=report.get("cover_page",True),key=_k(report["report_id"],epoch,"cover_page"))
        with st.expander("Page design", expanded=False):
            report["theme"]=st.selectbox("Report theme",["light","dark"],index=0 if report.get("theme")=="light" else 1,key=_k(report["report_id"],epoch,"theme"))
            accents=["#8650C8","#A84D88","#245EAA","#287A61","#B45A28"]
            report["accent"]=st.selectbox("Accent color",accents,index=accents.index(report.get("accent")) if report.get("accent") in accents else 0,key=_k(report["report_id"],epoch,"accent"))
            styles=st.columns(2)
            fonts=["Arial","Georgia","Times New Roman","Courier New"]
            report["font_family"]=styles[0].selectbox("Font",fonts,index=fonts.index(report.get("font_family")) if report.get("font_family") in fonts else 0,key=_k(report["report_id"],epoch,"font_family"))
            report["font_size"]=styles[1].slider("Body font size",9,16,int(report.get("font_size",11)),key=_k(report["report_id"],epoch,"font_size"))
            report["margin_mm"]=st.slider("Page margins (mm)",10,30,int(report.get("margin_mm",18)),key=_k(report["report_id"],epoch,"margin_mm"))
            report["header"]=st.text_input("Page header",report.get("header","PyBI Studio"),key=_k(report["report_id"],epoch,"header"))
            report["footer"]=st.text_input("Page footer",report.get("footer",""),key=_k(report["report_id"],epoch,"footer"))
            logo=st.file_uploader("Cover logo (PNG or JPEG, up to 1 MB)",type=["png","jpg","jpeg"],key=_k(report["report_id"],epoch,"logo_upload"))
            if logo is not None:
                raw=logo.getvalue()
                if len(raw)>1_000_000: st.error("Logo must be 1 MB or smaller.")
                elif raw.startswith(b"\x89PNG\r\n\x1a\n"): report["logo"]={"mime":"image/png","data":base64.b64encode(raw).decode("ascii")}
                elif raw.startswith(b"\xff\xd8\xff"): report["logo"]={"mime":"image/jpeg","data":base64.b64encode(raw).decode("ascii")}
                else: st.error("The uploaded file is not a valid PNG or JPEG image.")
            if report.get("logo") and st.button("Remove cover logo",key=_k(report["report_id"],epoch,"logo_remove")): report.pop("logo",None); st.rerun()
        st.caption(f"Source: {report.get('dataset_name')} Â· generated {report.get('generated_at')} Â· fingerprint {str(report.get('fingerprint',''))[:12]}")
        for section in list(report["sections"]):
            with st.expander(section.get("title","Section"),expanded=not section.get("hidden")):_render_section(report,section,epoch,bucket)
        c=st.columns([2,1])
        new_title=c[0].text_input("New section title",key=_k(report["report_id"],epoch,"new_section_title"))
        new_body=c[1].text_input("New section text",key=_k(report["report_id"],epoch,"new_section_body"))
        if c[0].button("Add section",key=_k(report["report_id"],epoch,"add_section"),disabled=not new_title.strip()):
            _record_edit(bucket,report); report["sections"].append({"id":uuid.uuid4().hex,"kind":"text","title":new_title.strip(),"text":new_body,"rows":[]}); bucket["epoch"]+=1; st.rerun()
        if report!=before:
            bucket.setdefault("undo",[]).append(before); bucket["undo"]=bucket["undo"][-30:]; bucket["redo"]=[]
        saved_name=bucket.get("saved_name")
        saved_obj=storage.get_object("report",saved_name) if saved_name else None
        if saved_obj and saved_obj.get("payload")!=report: st.warning("Unsaved changes")
        elif saved_name: st.caption("All report changes are saved.")
        s1,s2=st.columns(2); save_as=s1.text_input("Save as new report",saved_name or report["title"],key=_k(report["report_id"],epoch,"save_as"))
        if s1.button("Save new",key=_k(report["report_id"],epoch,"save_new"),disabled=not save_as.strip()):
            try: storage.save_object("report",save_as,report,report.get("fingerprint")); bucket["saved_name"]=save_as; st.success("Report saved.")
            except (ValueError,FileExistsError) as exc: st.error(str(exc))
        if s2.button("Update saved report",key=_k(report["report_id"],epoch,"update"),disabled=not saved_name):
            try: storage.save_object("report",saved_name,report,report.get("fingerprint"),update=True); st.success("Saved report updated.")
            except (ValueError,FileExistsError) as exc: st.error(str(exc))
        r1,r2=st.columns(2)
        if saved_name:
            rename_to=r1.text_input("Rename saved report",saved_name,key=_k(report["report_id"],epoch,"rename"))
            if r1.button("Rename",key=_k(report["report_id"],epoch,"rename_go"),disabled=not rename_to.strip() or rename_to.strip()==saved_name):
                try: storage.rename_object("report",saved_name,rename_to.strip()); bucket["saved_name"]=rename_to.strip(); st.rerun()
                except (ValueError,FileExistsError) as exc: st.error(str(exc))
            duplicate_to=r2.text_input("Duplicate report as",f"{saved_name} copy",key=_k(report["report_id"],epoch,"duplicate"))
            if r2.button("Duplicate",key=_k(report["report_id"],epoch,"duplicate_go"),disabled=not duplicate_to.strip()):
                try: storage.save_object("report",duplicate_to.strip(),report,report.get("fingerprint")); st.success("Report duplicated.")
                except (ValueError,FileExistsError) as exc: st.error(str(exc))
        if bucket.get("generated") and st.button("Reset to generated version",key=_k(report["report_id"],epoch,"reset_generated")):
            bucket["draft"]=deepcopy(bucket["generated"]); bucket["draft"]["report_id"]=report["report_id"]; bucket["undo"],bucket["redo"]=[],[]; bucket["epoch"]+=1; st.rerun()
        if st.button("Start a new report",key=_k(report["report_id"],epoch,"new_report")):
            bucket.pop("draft",None); bucket.pop("saved_name",None); bucket["epoch"]+=1; st.rerun()
    with preview_slot.container():
        st.markdown("### Live report preview")
        st.html(re.to_html(report))
    with preview_col:
        with st.expander("Export this edited report", expanded=True):
            st.caption("Exports use the edited sections, text, tables, and page design shown in the preview.")
            try:
                exports=st.columns(3)
                exports[0].download_button("HTML report",re.to_html(report).encode("utf-8"),"pybi_report.html","text/html",key=_k(report["report_id"],epoch,"html"),use_container_width=True)
                exports[1].download_button("Excel tables",re.to_excel(report),"pybi_report.xlsx","application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",key=_k(report["report_id"],epoch,"xlsx"),use_container_width=True)
                exports[2].download_button("PDF report",re.to_pdf(report),"pybi_report.pdf","application/pdf",key=_k(report["report_id"],epoch,"pdf"),use_container_width=True)
            except (ValueError,RuntimeError,OSError) as exc: st.error(f"Export could not be generated: {exc}")
