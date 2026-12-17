"""Generate factual report snapshots and render their current edited state."""
from __future__ import annotations
from datetime import datetime
import base64
from html import escape
from io import BytesIO
import re as regex
import zipfile
import json
import re
import pandas as pd
from core import quality_engine
from core.data_profiler import column_summary

SECTION_LABELS = {"profile":"Dataset profile", "quality":"Data quality", "columns":"Column summary", "operations":"Operation history",
    "duplicates":"Duplicate rows", "outliers":"Outlier screening", "statistics":"Descriptive statistics", "correlation":"Correlation analysis",
    "model_evaluation":"Model evaluation", "model_comparison":"Model comparison", "feature_importance":"Feature importance", "predictions":"Held-out predictions"}
SECTION_LABELS["visualizations"]="Dashboard visualizations"
SECTION_LABELS.update({"dataset_description":"Dataset description","interpretation":"Analysis interpretation","conclusion":"Conclusion","recommendations":"Recommendations"})

def _safe(value):
    if value is None: return None
    if pd.isna(value): return None
    if hasattr(value,"isoformat"): return value.isoformat()
    if hasattr(value,"item"):
        try: return value.item()
        except (ValueError,TypeError): pass
    return value if isinstance(value,(str,int,float,bool)) else str(value)

def _records(frame):
    clean=frame.copy()
    return [{str(k):_safe(v) for k,v in row.items()} for row in clean.to_dict(orient="records")]

def generate(df: pd.DataFrame, dataset_name: str, fingerprint: str, version: int, operations: list[dict], sections: list[str], analyses: dict | None = None) -> dict:
    """Capture computed source values. User-written copy remains separately editable."""
    out=[]
    if "profile" in sections:
        out.append({"id":"profile","kind":"text","title":SECTION_LABELS["profile"],"text":f"{len(df):,} rows and {df.shape[1]:,} columns in {dataset_name}.","rows":[]})
    if "quality" in sections:
        score=quality_engine.quality_score(df); val=quality_engine.validation_report(df)
        missing=quality_engine.missing_table(df).sort_values("Missing",ascending=False)
        out.append({"id":"quality","kind":"table","title":SECTION_LABELS["quality"],
            "text":f"Quality score {score['score']}/100. This is a documented heuristic, not an objective standard.",
            "columns":["Dimension","Score %"],"rows":[{"Dimension":k,"Score %":v} for k,v in score.items() if k!="score" and k!="Outlier-free"]})
        if len(missing): out.append({"id":"missing","kind":"table","title":"Missing values","text":"Missing counts are calculated from the active working dataset.",
            "columns":list(missing.columns),"rows":_records(missing.head(30))})
        if len(val): out.append({"id":"validation","kind":"table","title":"Validation findings","text":"Findings are evidence-based checks; they may require domain review.",
            "columns":list(val.columns),"rows":_records(val.head(50))})
    if "columns" in sections:
        summary=column_summary(df)
        out.append({"id":"columns","kind":"table","title":SECTION_LABELS["columns"],"text":"Column types and inferred conversions.",
            "columns":list(summary.columns),"rows":_records(summary.head(200))})
    if "operations" in sections and operations:
        frame=pd.DataFrame(operations)
        out.append({"id":"operations","kind":"table","title":SECTION_LABELS["operations"],"text":"Operations applied during this workspace session.",
            "columns":list(frame.columns),"rows":_records(frame)})
    if "duplicates" in sections:
        dup=quality_engine.duplicate_info(df)
        out.append({"id":"duplicates","kind":"text","title":SECTION_LABELS["duplicates"],"text":f"{dup['rows']:,} duplicate rows ({dup['pct']:.2f}%). Duplicate detection uses all columns and does not remove rows.","rows":[]})
    if "outliers" in sections:
        frame=quality_engine.outlier_summary(df)
        out.append({"id":"outliers","kind":"table","title":SECTION_LABELS["outliers"],"text":"IQR screening flags potential extremes for review; it does not determine whether a value is an error.","columns":list(frame.columns),"rows":_records(frame)})
    if "statistics" in sections:
        frame=df.select_dtypes(include="number").replace([float("inf"),float("-inf")],pd.NA).describe().T.reset_index(names="Column")
        if len(frame): out.append({"id":"statistics","kind":"table","title":SECTION_LABELS["statistics"],"text":"Descriptive statistics use all non-missing finite numeric observations in the active dataset.","columns":list(frame.columns),"rows":_records(frame.head(100))})
    if "correlation" in sections:
        nums=df.select_dtypes(include="number").replace([float("inf"),float("-inf")],pd.NA)
        if nums.shape[1]>=2:
            corr_matrix=nums.corr(method="spearman")
            corr=corr_matrix.reset_index(names="Variable")
            out.append({"id":"correlation","kind":"table","title":SECTION_LABELS["correlation"],"text":"Spearman rank correlations use pairwise available observations; association does not imply causation.","columns":list(corr.columns),"rows":_records(corr.head(50))})
            try:
                import plotly.express as px
                heat=px.imshow(corr_matrix, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale="RdBu_r",
                               title="Correlation matrix (Spearman)")
                out.append({"id":"correlation_heatmap","kind":"chart","title":"Correlation matrix","text":"Color and values show Spearman rank association. Correlation does not imply causation.",
                            "figure_json":json.loads(heat.to_json()),"columns":[],"rows":[]})
            except (ImportError, ValueError, TypeError):
                pass
    # Add a useful category composition chart when the active dataset supports one.
    categorical=[c for c in df.select_dtypes(include=["object","category","bool"]).columns if 2 <= df[c].nunique(dropna=True) <= 10]
    if categorical:
        col=categorical[0]
        counts=df[col].fillna("(Missing)").astype(str).value_counts().head(10).rename_axis(col).reset_index(name="Count")
        try:
            import plotly.express as px
            pie=px.pie(counts,names=col,values="Count",title=f"{col} distribution",hole=0.28)
            out.append({"id":"category_pie","kind":"chart","title":f"{col} distribution","text":f"Share of records by {col}; only the ten most frequent categories are shown.",
                        "figure_json":json.loads(pie.to_json()),"columns":list(counts.columns),"rows":_records(counts)})
        except (ImportError, ValueError, TypeError):
            pass
    analyses=analyses or {}
    model=analyses.get("model")
    if model:
        if "model_evaluation" in sections:
            frame=model.get("evaluation")
            if isinstance(frame,pd.DataFrame): out.append({"id":"model_evaluation","kind":"table","title":SECTION_LABELS["model_evaluation"],"text":f"{model.get('algorithm','Model')} {model.get('problem','')}; held-out rows: {model.get('test_rows','unknown')}. Metrics apply to the recorded evaluation split.","columns":["Metric","Value"],"rows":[{"Metric":str(k),"Value":_safe(v)} for k,v in frame["Value"].items()]})
        if "feature_importance" in sections and isinstance(model.get("permutation_importance"),pd.DataFrame):
            frame=model["permutation_importance"].head(30)
            out.append({"id":"feature_importance","kind":"table","title":SECTION_LABELS["feature_importance"],"text":"Permutation importance on held-out data. Predictive association does not establish causality.","columns":list(frame.columns),"rows":_records(frame)})
        if "predictions" in sections and isinstance(model.get("predictions"),pd.DataFrame):
            frame=model["predictions"].head(500)
            out.append({"id":"predictions","kind":"table","title":SECTION_LABELS["predictions"],"text":f"First {len(frame):,} of {model.get('test_rows',len(frame)):,} held-out predictions.","columns":list(frame.columns),"rows":_records(frame.reset_index(names="Source row"))})
    comparison=analyses.get("comparison")
    if "model_comparison" in sections and isinstance(comparison,pd.DataFrame) and len(comparison):
        out.append({"id":"model_comparison","kind":"table","title":SECTION_LABELS["model_comparison"],"text":"Candidate models were evaluated using a consistent holdout split. Review metric tradeoffs before selecting a model.","columns":list(comparison.columns),"rows":_records(comparison)})
    if "visualizations" in sections:
        dashboard=analyses.get("dashboard") or {}
        frame=analyses.get("dashboard_frame",df)
        chart_items=[c for c in dashboard.get("components",[]) if c.get("type")=="chart"]
        if chart_items:
            from core.visualization_engine import build_chart
            for n,component in enumerate(chart_items,1):
                spec={k:v for k,v in component.items() if k not in ("type","width")}
                try:
                    fig,data,sampled=build_chart(frame,spec)
                    out.append({"id":f"visualization_{n}","kind":"chart","title":str(spec.get("title") or f"Visualization {n}"),
                        "text":"Dashboard chart snapshot. Sampled points are marked; aggregated calculations use the chart's configured full-data aggregation.",
                        "figure_json":json.loads(fig.to_json()),"columns":list(data.columns),"rows":_records(data.head(2000)),"sampled":bool(sampled),"chart_config":spec})
                except (ValueError,TypeError,KeyError) as exc:
                    out.append({"id":f"visualization_{n}","kind":"text","title":str(spec.get("title") or f"Visualization {n}"),"text":f"This saved dashboard chart could not be reconstructed from the report snapshot: {exc}","rows":[]})
    # Narrative blocks are deliberately editable: AI-generated text is a draft, not a fixed result.
    profile_text = (f"{dataset_name} contains {len(df):,} rows and {df.shape[1]:,} columns. "
                    f"It includes {len(df.select_dtypes(include='number').columns)} numerical columns, "
                    f"{len(df.select_dtypes(include=['object','category','bool']).columns)} categorical columns, "
                    f"and {int(df.isna().sum().sum()):,} missing cells.")
    narrative = [
        {"id":"executive_summary","kind":"text","title":"Executive summary","text":"Generate an AI-assisted interpretation or write your own summary here.","rows":[]},
        {"id":"dataset_description","kind":"text","title":SECTION_LABELS["dataset_description"],"text":profile_text,"rows":[]},
        {"id":"interpretation","kind":"text","title":SECTION_LABELS["interpretation"],"text":"Use “Generate AI narrative” in the editor to draft an interpretation from the computed report evidence. You can edit or replace it.","rows":[]},
        {"id":"conclusion","kind":"text","title":SECTION_LABELS["conclusion"],"text":"Add the main conclusion supported by the results, or generate an AI draft and edit it.","rows":[]},
        {"id":"recommendations","kind":"text","title":SECTION_LABELS["recommendations"],"text":"Add practical next steps based on the findings. Review AI suggestions before sharing.","rows":[]},
    ]
    out = narrative + out
    return {"title":f"Analysis report — {dataset_name}","subtitle":"","cover_page":True,"header":"PyBI Studio","footer":"",
        "dataset_name":dataset_name,"fingerprint":fingerprint,"version":version,
        "generated_at":datetime.now().astimezone().isoformat(timespec="seconds"),"theme":"light","accent":"#28666E","sections":out}

def to_html(report: dict) -> str:
    dark=report.get("theme")=="dark"
    bg,surface,fg,muted,default_accent=("#172326","#243538","#F4F7F7","#B7C5C6","#78A9A7") if dark else ("#F5F7F7","#FFFFFF","#253235","#647477","#28666E")
    allowed_accents={"#28666E","#46545A","#24476B","#356859","#A65E43"}
    accent=report.get("accent") if report.get("accent") in allowed_accents else default_accent
    fonts={"Arial":"Arial, sans-serif","Georgia":"Georgia, serif","Times New Roman":"'Times New Roman', serif","Courier New":"'Courier New', monospace"}
    font=fonts.get(report.get("font_family"),fonts["Arial"]); font_size=min(16,max(9,int(report.get("font_size",11))))
    parts=[f"<!doctype html><html><head><meta charset='utf-8'><title>{escape(str(report.get('title','PyBI report')))}</title>",
        f"<style>body{{font:{font_size}px/1.55 {font};background:{bg};color:{fg};max-width:1000px;margin:2rem auto;padding:0 1.5rem}}h1,h2{{color:{accent}}}section{{background:{surface};border:1px solid {muted}44;border-radius:12px;padding:1.2rem;margin:1rem 0}}section.page-break{{break-before:page;page-break-before:always}}.meta{{color:{muted}}}table{{border-collapse:collapse;width:100%;display:block;overflow:auto}}th,td{{padding:.55rem .7rem;text-align:left;border-bottom:1px solid {muted}55;white-space:nowrap}}th{{color:{accent}}}</style></head><body>",
        f"<p class='meta'>{escape(str(report.get('header','')))}</p>"]
    if report.get("cover_page"):
        logo=report.get("logo",{}); logo_html=""
        if logo.get("mime") in ("image/png","image/jpeg") and len(str(logo.get("data","")))<=1_400_000:
            try: base64.b64decode(logo["data"],validate=True); logo_html=f"<img alt='Report logo' style='max-width:180px;max-height:90px' src='data:{logo['mime']};base64,{logo['data']}'>"
            except (ValueError,KeyError): pass
        parts.append(f"<section class='cover'>{logo_html}<h1>{escape(str(report.get('title','PyBI report')))}</h1><h2>{escape(str(report.get('subtitle','')))}</h2><p class='meta'>{escape(str(report.get('dataset_name','')))} · Generated {escape(str(report.get('generated_at','')))}</p></section>")
    else: parts.append(f"<h1>{escape(str(report.get('title','PyBI report')))}</h1><p class='meta'>{escape(str(report.get('dataset_name','')))} · Generated {escape(str(report.get('generated_at','')))}</p>")
    plotly_included=False
    for section in report.get("sections",[]):
        if section.get("hidden"): continue
        cls=" class='page-break'" if section.get("page_break_before") else ""
        parts.append(f"<section{cls}><h2>{escape(str(section.get('title','Section')))}</h2><p>{escape(str(section.get('text',''))).replace(chr(10),'<br>')}</p>")
        if section.get("kind")=="chart" and section.get("figure_json"):
            import plotly.io as pio
            fig=pio.from_json(json.dumps(section["figure_json"]))
            fig.update_layout(title=str(section.get("title",fig.layout.title.text or "")))
            parts.append(pio.to_html(fig,full_html=False,include_plotlyjs=not plotly_included,config={"displayModeBar":True,"displaylogo":False}))
            plotly_included=True
        cols=section.get("display_columns") or section.get("columns",[]); rows=section.get("rows",[])
        if cols and rows:
            labels=section.get("column_labels",{})
            parts.append("<table><thead><tr>"+"".join(f"<th>{escape(str(labels.get(c,c)))}</th>" for c in cols)+"</tr></thead><tbody>")
            for row in rows:
                cells=[]
                for c in cols:
                    value=row.get(c,'')
                    if isinstance(value,(float,int)) and not isinstance(value,bool): value=f"{value:,.{int(section.get('precision',3))}f}"
                    cells.append(f"<td>{escape(str(value)) if value is not None else ''}</td>")
                parts.append("<tr>"+"".join(cells)+"</tr>")
            parts.append("</tbody></table>")
        parts.append("</section>")
    if report.get("footer"): parts.append(f"<footer>{escape(str(report['footer']))}</footer>")
    parts.append("</body></html>")
    return "".join(parts)

def to_excel(report: dict) -> bytes:
    buf=BytesIO()
    with pd.ExcelWriter(buf,engine="openpyxl") as writer:
        pd.DataFrame([{"Report":report.get("title"),"Dataset":report.get("dataset_name"),"Fingerprint":report.get("fingerprint"),"Generated":report.get("generated_at")}]).to_excel(writer,sheet_name="Report",index=False)
        used={"Report"}
        for i,section in enumerate(report.get("sections",[]),1):
            if section.get("hidden") or (not section.get("rows") and section.get("kind")!="chart"): continue
            name="".join(c for c in str(section.get("title",f"Section {i}")) if c not in "[]:*?/\\")[:25] or f"Section{i}"
            base=name; suffix=2
            while name in used: name=f"{base[:27]}{suffix}"; suffix+=1
            used.add(name)
            cols=section.get("display_columns") or section.get("columns")
            frame=pd.DataFrame(section["rows"])
            if cols: frame=frame[[c for c in cols if c in frame.columns]]
            if section.get("column_labels"): frame=frame.rename(columns=section["column_labels"])
            precision=section.get("precision")
            if precision is not None:
                for col in frame.select_dtypes(include="number"): frame[col]=frame[col].round(int(precision))
            if section.get("kind")=="chart" and not frame.empty:
                frame.to_excel(writer,sheet_name=name,index=False)
            elif not frame.empty: frame.to_excel(writer,sheet_name=name,index=False)
    return buf.getvalue()


def _chart_png_fallback(figure_json: dict) -> bytes | None:
    """Render common Plotly chart types with Matplotlib when Plotly's image backend is unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
        import plotly.io as pio
        from io import BytesIO as _BytesIO
        plotly_figure=pio.from_json(json.dumps(figure_json))
        if not plotly_figure.data:
            return None
        trace=plotly_figure.data[0]
        kind=trace.type
        def array_values(value):
            if isinstance(value,dict) and {"dtype","bdata"} <= set(value):
                raw=base64.b64decode(value["bdata"])
                arr=np.frombuffer(raw,dtype=np.dtype(value["dtype"]))
                shape=value.get("shape")
                return arr.reshape(tuple(int(x.strip()) for x in shape.split(","))) if shape else arr
            return np.asarray(value)
        fig,ax=plt.subplots(figsize=(8,4.5),constrained_layout=True)
        if kind=="heatmap":
            z=np.asarray(array_values(trace.z),dtype=float)
            image=ax.imshow(z,aspect="auto",cmap="RdYlBu_r",vmin=-1,vmax=1)
            x_labels=list(trace.x or [])
            y_labels=list(trace.y or [])
            ax.set_xticks(range(len(x_labels)),x_labels,rotation=45,ha="right")
            ax.set_yticks(range(len(y_labels)),y_labels)
            fig.colorbar(image,ax=ax,shrink=.8)
        elif kind=="pie":
            labels=list(trace.labels or [])
            values=np.asarray(array_values(trace.values),dtype=float)
            ax.pie(values,labels=labels,autopct="%1.1f%%",startangle=90)
            ax.axis("equal")
        elif kind=="bar":
            ax.bar([str(v) for v in list(trace.x or [])],list(trace.y or []))
            ax.tick_params(axis="x",rotation=35)
        elif kind=="scatter":
            ax.scatter(list(trace.x or []),list(trace.y or []),alpha=.75)
        else:
            plt.close(fig)
            return None
        title=plotly_figure.layout.title.text if plotly_figure.layout.title else ""
        if title: ax.set_title(str(title))
        output=_BytesIO()
        fig.savefig(output,format="png",dpi=160,bbox_inches="tight")
        plt.close(fig)
        return output.getvalue()
    except Exception:
        return None


def to_pdf(report: dict) -> bytes:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib.units import mm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
    except ImportError as exc: raise RuntimeError("PDF export requires reportlab. Install the project requirements and retry.") from exc
    margin=min(30,max(10,int(report.get("margin_mm",18))))*mm
    buf=BytesIO(); doc=SimpleDocTemplate(buf,pagesize=A4,rightMargin=margin,leftMargin=margin,topMargin=margin,bottomMargin=margin)
    styles=getSampleStyleSheet(); dark=False  # PDF is a print document: always use a white page.
    allowed_accents={"#28666E","#46545A","#24476B","#356859","#A65E43"}
    accent=report.get("accent") if report.get("accent") in allowed_accents else "#28666E"
    font_size=min(16,max(9,int(report.get("font_size",11))))
    styles["BodyText"].fontSize=font_size; styles["BodyText"].leading=font_size*1.4
    styles["Title"].fontSize=font_size+12; styles["Heading2"].fontSize=font_size+4
    styles["Title"].textColor=colors.HexColor("#253235")
    styles["Heading2"].textColor=colors.HexColor(accent)
    styles["BodyText"].textColor=colors.HexColor("#253235")
    story=[]
    if report.get("cover_page"):
        logo=report.get("logo",{}); logo_bytes=None
        if logo.get("mime") in ("image/png","image/jpeg") and len(str(logo.get("data","")))<=1_400_000:
            try: logo_bytes=BytesIO(base64.b64decode(logo["data"],validate=True))
            except (ValueError,KeyError): logo_bytes=None
        story.append(Spacer(1,25*mm))
        if logo_bytes:
            try: story.extend([Image(logo_bytes,width=45*mm,height=25*mm,kind="proportional"),Spacer(1,10*mm)])
            except Exception: pass
        story.extend([Paragraph(escape(str(report.get("title","PyBI report"))),styles["Title"]),
            Paragraph(escape(str(report.get("subtitle",""))),styles["Heading2"]),
            Paragraph(escape(f"{report.get('dataset_name','')} · Generated {report.get('generated_at','')}"),styles["Normal"]),PageBreak()])
    else: story.extend([Paragraph(escape(str(report.get("title","PyBI report"))),styles["Title"]),
        Paragraph(escape(f"{report.get('dataset_name','')} · Generated {report.get('generated_at','')}"),styles["Normal"]),Spacer(1,8*mm)])
    for section in report.get("sections",[]):
        if section.get("hidden"):continue
        if section.get("page_break_before"): story.append(PageBreak())
        story.extend([Paragraph(escape(str(section.get("title","Section"))),styles["Heading2"]),Paragraph(escape(str(section.get("text",""))).replace("\n","<br/>"),styles["BodyText"]),Spacer(1,3*mm)])
        cols=section.get("display_columns") or section.get("columns",[]); rows=section.get("rows",[])
        if section.get("kind")=="chart":
            try:
                import plotly.io as pio
                figure = pio.from_json(json.dumps(section.get("figure_json", {})))
                try:
                    image_bytes = pio.to_image(figure, format="png", width=1100, height=620, scale=1)
                except Exception:
                    image_bytes = _chart_png_fallback(section.get("figure_json", {}))
                if image_bytes:
                    from reportlab.platypus import Image as RLImage
                    image = RLImage(BytesIO(image_bytes), width=165*mm, height=92*mm, kind="proportional")
                    story.extend([image, Spacer(1,4*mm)])
                else:
                    story.append(Paragraph("The interactive chart is available in the HTML export. The data preview is included below when available.",styles["BodyText"]))
            except Exception:
                story.append(Paragraph("The interactive chart is available in the HTML export. The data preview is included below when available.",styles["BodyText"]))
        if cols and rows:
            labels=section.get("column_labels",{})
            data=[[Paragraph(escape(str(labels.get(x,x))),styles["BodyText"]) for x in cols]]
            data += [[Paragraph(escape((f"{row.get(c):,.{int(section.get('precision',3))}f}" if isinstance(row.get(c),(float,int)) and not isinstance(row.get(c),bool) else str(row.get(c,""))) if row.get(c) is not None else ""),styles["BodyText"]) for c in cols] for row in rows[:500]]
            table=Table(data,repeatRows=1,hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor(accent)),("TEXTCOLOR",(0,0),(-1,0),colors.white),
                ("GRID",(0,0),(-1,-1),.25,colors.lightgrey),("VALIGN",(0,0),(-1,-1),"TOP"),("FONTSIZE",(0,0),(-1,-1),7)]))
            story.extend([table,Spacer(1,4*mm)])
    def decorate(canvas, document):
        canvas.saveState()
        canvas.setFillColor(colors.HexColor("#647477")); canvas.setFont("Helvetica",8)
        canvas.drawString(document.leftMargin,9*mm,str(report.get("footer") or report.get("dataset_name","PyBI Studio"))[:90])
        canvas.drawString(document.leftMargin,A4[1]-9*mm,str(report.get("header","PyBI Studio"))[:90])
        canvas.drawRightString(A4[0]-document.rightMargin,9*mm,f"Page {document.page}")
        canvas.restoreState()
    doc.build(story,onFirstPage=decorate,onLaterPages=decorate); return buf.getvalue()


def to_csv_zip(report: dict) -> bytes:
    """Export each visible report table/chart data block as a CSV in one ZIP."""
    buffer = BytesIO()
    written = 0
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for section in report.get("sections", []):
            if section.get("hidden") or section.get("kind") not in ("table", "chart") or not section.get("rows"):
                continue
            frame = pd.DataFrame(section.get("rows", []))
            configured = section.get("display_columns") or section.get("columns") or list(frame.columns)
            visible = [column for column in configured if column in frame.columns]
            if not visible:
                continue
            frame = frame[visible].copy()
            labels = section.get("column_labels", {})
            frame = frame.rename(columns={column: labels.get(column, column) for column in visible})
            slug = regex.sub(r"[^A-Za-z0-9_-]+", "_", str(section.get("title") or section.get("id") or "report_table")).strip("_")[:60] or f"table_{written + 1}"
            archive.writestr(f"{slug}.csv", frame.to_csv(index=False).encode("utf-8-sig"))
            written += 1
        if not written:
            archive.writestr("README.txt", "This report has no visible table or chart data to export as CSV.\n")
    return buffer.getvalue()


def to_txt(report: dict) -> bytes:
    """Export the visible report narrative and tables as a readable UTF-8 text file."""
    lines = [str(report.get("title", "PyBI report")), "=" * max(8, len(str(report.get("title", "PyBI report")))),
             f"Dataset: {report.get('dataset_name', '')}", f"Generated: {report.get('generated_at', '')}", ""]
    if report.get("subtitle"):
        lines.extend([str(report["subtitle"]), ""])
    for section in report.get("sections", []):
        if section.get("hidden"):
            continue
        title = str(section.get("title", "Section"))
        lines.extend([title, "-" * max(4, len(title))])
        if section.get("text"):
            lines.append(str(section["text"]))
        if section.get("kind") == "chart":
            lines.append("[Chart included in HTML/PDF export]")
        cols = section.get("display_columns") or section.get("columns") or []
        rows = section.get("rows") or []
        if cols and rows:
            lines.append(" | ".join(str(c) for c in cols))
            lines.append("-+-".join("-" * max(3, len(str(c))) for c in cols))
            for row in rows:
                lines.append(" | ".join("" if row.get(c) is None else str(row.get(c)) for c in cols))
        lines.append("")
    if report.get("footer"):
        lines.extend([str(report["footer"]), ""])
    return "\n".join(lines).encode("utf-8-sig")
