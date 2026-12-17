import pandas as pd, numpy as np, pytest
from pathlib import Path
from tests import fixtures as fx
from core import data_manager as dm, quality_engine as q, cleaning_engine as ce, transformation_engine as te
from core.data_profiler import kind_of, column_summary, suggested_conversion
from core.ops_base import compare_frames
FX = {"retail_sales.csv": fx.make_retail, "student_performance.xlsx": fx.make_students, "sensor_measurements.csv": fx.make_sensors}
def load(n):
    return FX[n]()

def test_read_csv_xlsx_and_separator(tmp_path):
    r, m = dm.read_table(fx.to_csv_bytes(fx.make_sensors(), ";"), "x.csv"); assert r.shape[1] == 7 and m["separator"] == "';'"
    assert dm.read_table(fx.to_csv_bytes(fx.make_retail()), "r.csv")[0].shape == (815, 11)
    xb = fx.to_xlsx_bytes(fx.make_students()); assert dm.excel_sheets(xb) == ["Students", "Notes"]
    s, m = dm.read_table(xb, "s.xlsx", "Notes"); assert len(s) == 1 and m["sheet"] == "Notes"
    assert dm.read_table(xb, "s.xlsx")[0].shape == (600, 12)

def test_bad_files():
    for bad in [(b"", "a.csv"), (b"x", "a.txt")]:
        with pytest.raises(ValueError): dm.read_table(*bad)
    with pytest.raises(ValueError): dm.Workspace().load(pd.DataFrame(), "e")

def test_latin1_csv():
    df, m = dm.read_table("name;v\ncafé;1\n".encode("latin-1"), "a.csv"); assert df.iloc[0, 0] == "café"

def test_workspace_undo_redo_original_protected():
    ws = dm.Workspace(); df = pd.DataFrame({"a": [1, 2, None]}); ws.load(df, "d")
    ws.apply(ce.impute_mean(ws.df.copy(), "a"), "mean"); assert ws.df["a"].isna().sum() == 0 and ws.original["a"].isna().sum() == 1
    assert ws.undo() and ws.df["a"].isna().sum() == 1 and ws.redo() and ws.history == ["mean"]
    ws.reset_to_original(); assert ws.history == [] and not ws.can_undo()

def test_workspace_identity_and_original_is_defensively_copied():
    df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    ws = dm.Workspace(); ws.load(df, "a.csv", {"fingerprint": "source-a"})
    first_id = ws.dataset_id
    assert ws.content_fingerprint == "source-a"
    exposed = ws.original; exposed.loc[0, "a"] = 99
    assert ws.original.loc[0, "a"] == 1
    candidate = ws.df.copy(); candidate.loc[0, "a"] = 3
    ws.apply(candidate, "edit"); candidate.loc[1, "a"] = 88
    assert ws.df.loc[1, "a"] == 2
    ws.load(df, "a.csv", {"fingerprint": "source-a"})
    assert ws.dataset_id != first_id and ws.content_fingerprint == "source-a"

def test_source_fingerprint_includes_import_choices():
    raw = b"a,b\n1,2\n"
    assert dm.source_fingerprint(raw, "data.csv") == dm.source_fingerprint(raw, "renamed.csv")
    assert dm.source_fingerprint(raw, "data.csv", decimal="auto") != dm.source_fingerprint(raw, "data.csv", decimal=",")
    assert dm.source_fingerprint(raw, "data.xlsx", sheet="Sheet1") != dm.source_fingerprint(raw, "data.xlsx", sheet="Sheet2")

def test_workspace_history_is_bounded_and_redo_accounting_stays_valid():
    ws = dm.Workspace(max_history_steps=2, max_history_bytes=100_000)
    ws.load(pd.DataFrame({"n": [0, 1, 2]}), "d")
    for value in (10, 20, 30):
        new = ws.df.copy(); new.loc[0, "n"] = value; ws.apply(new, f"set {value}")
    assert len(ws._undo) == 2 and ws.history_truncated
    assert ws._history_bytes <= ws.max_history_bytes
    assert ws.undo() and ws.can_redo()
    assert ws._history_bytes <= ws.max_history_bytes
    assert ws.redo() and ws._history_bytes <= ws.max_history_bytes
    assert ws.df.loc[0, "n"] == 30

def test_oversized_workspace_snapshot_remains_applied_but_not_undoable():
    ws = dm.Workspace(max_history_steps=5, max_history_bytes=1)
    ws.load(pd.DataFrame({"n": [1, 2, 3]}), "d")
    new = ws.df.copy(); new.loc[0, "n"] = 9
    ws.apply(new, "large edit")
    assert ws.df.loc[0, "n"] == 9 and not ws.can_undo()
    assert ws.last_history_notice and "cannot" not in ws.last_history_notice.lower()

def test_operation_audit_is_reopened_as_history_not_replayed():
    df=pd.DataFrame({"n":[1,2]})
    first=dm.Workspace(); first.load(df,"d",{"fingerprint":"audit-fp"})
    changed=df.copy(); changed.loc[0,"n"]=9; first.apply(changed,"set value",{"params":{"value":9}})
    second=dm.Workspace(); second.load(df,"d",{"fingerprint":"audit-fp"})
    assert second.df.loc[0,"n"]==1
    assert second.archived_audit[-1]["operation"]=="set value"

def test_quality_on_retail():
    df = load("retail_sales.csv")
    assert q.duplicate_info(df)["rows"] >= 15
    v = q.validation_report(df); issues = set(v["Issue"])
    assert "Invalid dates" in issues and any("Negative" in i for i in issues) and any("Inconsistent" in i for i in issues)
    s = q.quality_score(df); assert 0 < s["score"] < 100
    assert q.missing_table(df).set_index("Column").loc["Quantity", "Missing"] >= 40

def test_outlier_methods_find_attendance_250():
    df = load("student_performance.xlsx")
    for m in ("iqr", "zscore", "mad"): assert q.outlier_mask(df["Attendance %"], m).sum() >= 1
    assert q.outlier_mask(pd.Series([5.0] * 10), "mad").sum() == 0

def test_stats():
    df = load("student_performance.xlsx")
    assert len(q.descriptive(df)) >= 5 and q.correlation(df).shape[0] >= 5
    assert q.compare_groups(df, "Final Grade", "Scholarship")["test"] == "Welch t-test"
    assert q.compare_groups(df, "Final Grade", "Class")["test"] == "One-way ANOVA"
    r = q.regression(df, "Study Hours Per Week", "Math Score"); assert r["slope"] > 0 and 0 <= r["r2"] <= 1
    m, lo, hi = q.confidence_interval(df["Final Grade"]); assert lo < m < hi
    with pytest.raises(ValueError): q.correlation(df[["Gender"]])

def test_cleaning_ops():
    df = load("retail_sales.csv")
    assert ce.drop_duplicates(df.copy()).shape[0] < len(df)
    assert ce.impute_median(df.copy(), "Quantity")["Quantity"].isna().sum() == 0
    assert ce.impute_mode(df.copy(), "Region")["Region"].isna().sum() == 0
    assert ce.normalize_categories(df.copy(), "Category")["Category"].nunique() == 2
    assert (ce.fix_invalid(df.copy(), "Quantity", "Negative values")["Quantity"].dropna() >= 0).all()
    c = ce.convert_type(df.copy(), "Order Date", "datetime"); assert c["Order Date"].isna().sum() == 2
    with pytest.raises(ValueError): ce.impute_mean(df.copy(), "Region")
    with pytest.raises(ValueError): ce.impute_constant(df.copy(), "Quantity", "abc")
    assert len(ce.outliers_remove(df.copy(), "Revenue", "IQR", 1.5)) <= len(df)
    capped = ce.outliers_cap(df.copy(), "Revenue", "IQR", 1.5); assert capped["Revenue"].max() <= df["Revenue"].max()

def test_transformation_ops():
    df = load("retail_sales.csv"); df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    assert "margin" in te.create_column(df.copy(), "margin", "Profit", "÷", "column", "Revenue")
    assert "Order Date_year" in te.date_extract(df.copy(), "Order Date", "year")
    g = te.group_aggregate(df.copy(), ["Region"], "Revenue", "sum"); assert "sum_Revenue" in g
    assert any(c.startswith("Category_") for c in te.one_hot(df.copy(), "Category"))
    z = te.standardize(df.copy(), ["Revenue"]); assert abs(z["Revenue"].mean()) < 1e-9
    m = te.minmax(df.copy(), ["Revenue"], 0, 1); assert m["Revenue"].min() == 0 and m["Revenue"].max() == 1
    assert te.binning(df.copy(), "Revenue", 4, "equal width")["Revenue_bin"].nunique() == 4
    assert "Quantity" not in te.delete_columns(df.copy(), ["Quantity"])
    assert "Qty" in te.rename_column(df.copy(), "Quantity", "Qty")
    with pytest.raises(ValueError): te.rename_column(df.copy(), "Quantity", "Revenue")
    with pytest.raises(ValueError): te.math_op(df.copy(), "Quantity", "log")
    with pytest.raises(ValueError): te.one_hot(df.copy(), "Order ID")

def test_every_op_has_description_and_availability():
    df = load("sensor_measurements.csv")
    for ops in (ce.OPS, te.OPS):
        for o in ops.values(): assert o.desc and isinstance(o.available(df), bool)

def test_empty_and_unsupported():
    e = pd.DataFrame({"a": []}); assert q.quality_score(e)["score"] == 0
    assert q.missing_table(e)["Missing"].sum() == 0
    assert compare_frames(e, e)["rows"] == (0, 0)
