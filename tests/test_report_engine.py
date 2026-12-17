import pandas as pd
from core import ml_engine
from core import report_engine as reports

def test_report_snapshot_html_and_excel_use_actual_edited_content():
    df=pd.DataFrame({"Revenue":[10,20,None],"Region":["North","South","North"]})
    report=reports.generate(df,"sales.csv","fingerprint",3,[],["profile","quality","columns"])
    assert report["fingerprint"]=="fingerprint" and any(s["id"]=="quality" for s in report["sections"])
    report["title"]="Edited <Report>"; report["sections"][0]["text"]="User supplied & reviewed"
    html=reports.to_html(report)
    assert "Edited &lt;Report&gt;" in html and "User supplied &amp; reviewed" in html
    assert reports.to_excel(report)[:2]==b"PK"
    assert reports.to_pdf(report).startswith(b"%PDF")

def test_report_exports_respect_hidden_sections_and_display_columns():
    report={"title":"R","dataset_name":"d","generated_at":"now","fingerprint":"fp","theme":"dark","sections":[
        {"id":"a","title":"Visible","kind":"table","text":"","columns":["A","B"],"display_columns":["B"],"rows":[{"A":1,"B":2}]},
        {"id":"b","title":"Hidden secret","kind":"text","text":"no","hidden":True,"rows":[]} ]}
    html=reports.to_html(report)
    assert "<th>B</th>" in html and "<th>A</th>" not in html and "Hidden secret" not in html
    assert reports.to_excel(report)[:2]==b"PK"
    assert reports.to_pdf(report).startswith(b"%PDF")


def test_report_contains_only_requested_real_quality_and_model_results():
    df=pd.DataFrame({"x":[1.,2.,3.,4.,5.,6.,7.,8.,9.,10.], "z":[3.,1.,4.,2.,5.,3.,7.,2.,9.,4.], "group":["a","b"]*5,
                     "target":["no","yes"]*5})
    model=ml_engine.train_supervised(df,problem="classification",target="target",features=["x","group"],algorithm="Logistic Regression")
    comparison=pd.DataFrame([{"Model":"Logistic Regression","F1 (macro)":.5}])
    report=reports.generate(df,"sample.csv","fp",1,[],["duplicates","outliers","statistics","correlation","model_evaluation","model_comparison"],
        {"model":model,"comparison":comparison})
    ids={s["id"] for s in report["sections"]}
    assert {"duplicates","outliers","statistics","correlation","model_evaluation","model_comparison"} <= ids
    assert "feature_importance" not in ids
    assert "held-out rows" in next(s["text"].lower() for s in report["sections"] if s["id"]=="model_evaluation")


def test_report_can_snapshot_real_dashboard_charts_and_export_each_format():
    df=pd.DataFrame({"value":[1,2,2,3,4,5]})
    analyses={"dashboard":{"components":[{"type":"chart","kind":"histogram","x":"value","title":"Observed values"}]},"dashboard_frame":df}
    report=reports.generate(df,"data.csv","fp",1,[],["visualizations"],analyses)
    chart=next(s for s in report["sections"] if s["kind"]=="chart")
    assert chart["title"]=="Observed values" and chart["rows"]
    html=reports.to_html(report)
    assert "plotly.js" in html and "Observed values" in html
    assert reports.to_pdf(report).startswith(b"%PDF")
    assert reports.to_excel(report)[:2]==b"PK"


def test_report_csv_zip_exports_visible_tables_and_respects_editor_settings():
    import io
    import zipfile

    report = {"sections": [
        {"id": "quality", "title": "Quality Findings", "kind": "table", "columns": ["Field", "Missing"],
         "display_columns": ["Field"], "column_labels": {"Field": "Column"},
         "rows": [{"Field": "Revenue", "Missing": 2}]},
        {"id": "hidden", "title": "Hidden table", "kind": "table", "hidden": True,
         "columns": ["Secret"], "rows": [{"Secret": "not exported"}]},
    ]}
    archive = zipfile.ZipFile(io.BytesIO(reports.to_csv_zip(report)))
    assert archive.namelist() == ["Quality_Findings.csv"]
    csv = archive.read("Quality_Findings.csv").decode("utf-8-sig")
    assert "Column" in csv and "Revenue" in csv and "Missing" not in csv


def test_report_adds_editable_narrative_sections_and_text_export():
    df=pd.DataFrame({"Area":["North","South","North","East"],"Sales":[10,20,15,30],"Margin":[2,4,3,6]})
    report=reports.generate(df,"sales.csv","fp",1,[],["profile","statistics","correlation"])
    by_id={section["id"]:section for section in report["sections"]}
    assert {"executive_summary","dataset_description","interpretation","conclusion","recommendations"} <= set(by_id)
    by_id["conclusion"]["text"]="Reviewed conclusion"
    text=reports.to_txt(report).decode("utf-8-sig")
    assert "Dataset description" in text and "Reviewed conclusion" in text
    assert "Correlation matrix" in reports.to_html(report)
    assert "Area distribution" in reports.to_html(report)
    assert reports.to_pdf(report).startswith(b"%PDF")
    assert len(reports.to_pdf(report)) > 10000  # matrix and pie chart images are embedded
