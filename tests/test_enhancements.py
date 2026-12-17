import numpy as np, pandas as pd, pytest
from pathlib import Path
from tests import fixtures as fx
from core import quality_engine as q, cleaning_engine as ce, transformation_engine as te
from core.ops_base import compare_frames
ROOT = Path(__file__).resolve().parent.parent

# ---- policy: no bundled datasets ----
def test_no_sample_datasets_in_app():
    assert not (ROOT / "sample_datasets").exists()
    for p in list((ROOT / "modules").glob("*.py")) + list((ROOT / "components").glob("*.py")) + [ROOT / "app.py"]:
        # Source files are UTF-8; make the test independent of the Windows locale.
        source = p.read_text(encoding="utf-8")
        assert "sample_datasets" not in source and "Load sample" not in source, p
    # A local virtualenv contains sklearn's bundled example CSVs; they are not app fixtures.
    assert not any(p.suffix in (".csv", ".xlsx") for p in ROOT.rglob("*")
                   if ".git" not in p.parts and "tests" not in p.parts and ".venv" not in p.parts)

# ---- missing ----
def test_missing_analysis():
    df = pd.DataFrame({"a": [1, None, 3, None, 5], "b": [None, None, 3, 4, 5], "c": [1, 2, 3, 4, 5]})
    d = q.row_missing_distribution(df); assert d["Rows"].tolist() == [2, 2, 1, 0] and d["Rows"].sum() == 5
    p = q.missing_patterns(df); assert set(p["Columns missing together"]) == {"a", "b", "a, b"}
    assert q.missing_cooccurrence(df).shape == (2, 2)
    with pytest.raises(ValueError): q.missing_cooccurrence(df[["a", "c"]])
    clean = pd.DataFrame({"x": [1, 2, 3]}); assert q.missing_patterns(clean).empty and q.row_missing_distribution(clean)["Rows"].tolist() == [3, 0, 0, 0]

def test_sampling_for_large_data():
    big = pd.DataFrame({"a": np.arange(60_000)}); s, was = q.sample_for_plot(big); assert was and len(s) == q.MAX_PLOT_ROWS and s.index.is_monotonic_increasing
    s2, was2 = q.sample_for_plot(big.head(100)); assert not was2 and len(s2) == 100

# ---- duplicates ----
def test_duplicate_groups_distinguish_extra_from_group_rows():
    df = pd.DataFrame({"k": [1, 1, 1, 2, 2, 3]}); g = q.duplicate_groups(df)
    assert (g["groups"], g["rows_in_groups"], g["extra_rows"], g["unique_rows"]) == (2, 5, 3, 1)
    assert g["sizes"].to_dict() == {2: 1, 3: 1}
    assert q.duplicate_groups(pd.DataFrame({"k": [1, 2, 3]}))["groups"] == 0
    assert q.duplicate_groups(pd.DataFrame())["extra_rows"] == 0
    df2 = pd.DataFrame({"id": [1, 1, 2], "v": [1, 2, 3]}); assert q.duplicate_groups(df2, ["id"])["extra_rows"] == 1 and q.duplicate_groups(df2)["extra_rows"] == 0

# ---- outliers ----
def test_outlier_methods_compare_and_constant():
    s = pd.Series(list(np.random.default_rng(0).normal(0, 1, 500)) + [40.0])
    t = q.compare_methods(s); assert {"IQR", "Z-score", "MAD"} <= set(t["Method"]) and (t["Outliers"] >= 1).all()
    c = q.compare_methods(pd.Series([5.0] * 30)); assert (c["Outliers"] == 0).all()
    assert q.compare_methods(pd.Series([], dtype=float))["Outliers"].sum() == 0
    skew = pd.Series(np.random.default_rng(1).exponential(1, 1000)); assert q.compare_methods(skew)["Outliers"].nunique() > 1

# ---- correlation ----
def test_correlation_helpers():
    df = fx.make_students(); ok, ex = q.usable_numeric(df); assert "Final Grade" in ok
    p = q.correlation_pairs(df, ok); assert p["|r|"].is_monotonic_decreasing and (p["Valid observations"] > 3).all()
    df2 = df[["Math Score", "Science Score"]].assign(const=1.0); ok2, ex2 = q.usable_numeric(df2); assert ex2 == ["const"]
    assert q.correlation_pairs(df2, ["Math Score", "const"]).empty
    v = q.vif(df, ["Math Score", "Science Score", "English Score", "Final Grade"]); assert v.iloc[0]["Interpretation"] == "high"
    with pytest.raises(ValueError): q.vif(df, ["Math Score"])
    with pytest.raises(ValueError): q.vif(df.head(3), ["Math Score", "Science Score", "English Score"])
    assert q.strength(.9) == "very strong" and q.strength(-.1) == "very weak"

# ---- validation ----
def test_sentinel_detected_and_negative_not_double_reported():
    a = fx.make_air_quality(); v = q.validation_report(a)
    assert v[v["Column"] == "CO"]["Issue"].str.contains("missing-value code").any() and not v["Issue"].str.contains("Negative").any()
    assert (v["Fix with"] != "").all()
    assert q.sentinel_candidates(pd.Series([1, 2, 3]))== []
    legit = pd.Series(np.r_[np.random.default_rng(0).integers(0, 1000, 300), [999] * 3]); assert q.sentinel_candidates(legit) == []

def test_numeric_format_and_dates_validation():
    df = pd.DataFrame({"n": ["1,5", "2,5"] + [str(i) for i in range(40)] + ["abc"], "d": ["2024-01-0%d" % (i % 9 + 1) for i in range(42)] + ["bad"]})
    v = q.validation_report(df); issues = " | ".join(v["Issue"])
    assert "unexpected format" in issues and "not a number" in issues and "Invalid dates" in issues

# ---- cleaning ----
def test_new_cleaning_ops():
    df = pd.DataFrame({"x": [1.0, None, 3.0, None, 5.0], "c": ["a", None, "b", None, "b"]})
    assert ce.fill_forward(df.copy(), "x")["x"].tolist() == [1, 1, 3, 3, 5]
    assert ce.fill_backward(df.copy(), "x")["x"].tolist() == [1, 3, 3, 5, 5]
    assert ce.interpolate(df.copy(), "x")["x"].tolist() == [1, 2, 3, 4, 5]
    with pytest.raises(ValueError): ce.interpolate(df.copy(), "c")
    assert ce.fill_forward(df.copy(), "c")["c"].tolist() == ["a", "a", "b", "b", "b"]

def test_outlier_treatments():
    df = pd.DataFrame({"x": list(np.random.default_rng(0).normal(10, 1, 200)) + [100.0]})
    n0 = len(df); assert len(ce.outliers_remove(df.copy(), "x", "IQR", 1.5)) < n0
    assert ce.outliers_cap(df.copy(), "x", "MAD", 3.5)["x"].max() < 100
    m = ce.outliers_to_missing(df.copy(), "x", "Z-score", 3); assert m["x"].isna().sum() >= 1 and len(m) == n0
    w = ce.outliers_winsorize(df.copy(), "x", 1, 99); assert w["x"].max() < 100 and len(w) == n0
    with pytest.raises(ValueError): ce.outliers_winsorize(df.copy(), "x", 90, 10)
    ins = ce.OPS["outliers_remove"].insight(df, column="x", method="IQR", threshold=1.5); assert ins["Rows affected"].startswith(("1 ", "2 ", "3 ", "4 ", "5 ")) or "(" in ins["Rows affected"]
    const = pd.DataFrame({"x": [3.0] * 10}); assert len(ce.outliers_remove(const.copy(), "x", "IQR", 1.5)) == 10

def test_replace_with_missing_and_air_quality_flow():
    a = fx.make_air_quality(); r = ce.replace_with_missing(a.copy(), ["CO", "NOx"], "A specific value", -200.0)
    assert (r[["CO", "NOx"]] == -200).sum().sum() == 0 and r["CO"].isna().sum() == 50
    assert ce.replace_with_missing(pd.DataFrame({"x": [1, -2, np.inf]}), ["x"], "Negative values")["x"].isna().sum() == 1
    assert ce.replace_with_missing(pd.DataFrame({"x": [1.0, np.inf]}), ["x"], "Infinite values")["x"].isna().sum() == 1
    with pytest.raises(ValueError): ce.replace_with_missing(a.copy(), [], "Negative values")
    d = ce.drop_duplicates(a.copy()); assert len(d) == len(a) - 19                       # blank rows collapse to one
    d2 = ce.drop_duplicates(pd.DataFrame({"k": [1, 1, 2]}), keep="none"); assert d2["k"].tolist() == [2]

def test_insights_never_modify_input_and_report_counts():
    df = pd.DataFrame({"k": [1, 1, 2], "x": [None, 2.0, 3.0]}); before = df.copy()
    assert ce.OPS["drop_duplicates"].insight(df, columns=["k"], keep="first")["Records that will be removed"] == 1
    assert ce.OPS["drop_duplicates"].insight(df, columns=["k"], keep="none")["Records that will be removed"] == 2
    assert ce.OPS["drop_missing"].insight(df, columns=[], how="any")["Rows that will be removed"] == 1
    assert "Skewness" in ce.OPS["impute_mean"].insight(pd.DataFrame({"x": [1.0, 2, 3, None, 100]}), column="x")
    pd.testing.assert_frame_equal(df, before)
    n = te.OPS["delete_columns"].insight(fx.make_students(), columns=["Final Grade"]); assert "note" in n

def test_hints_and_all_ops_have_guidance():
    for k in ("impute_mean", "impute_median", "impute_mode", "drop_duplicates", "outliers_remove"): assert ce.OPS[k].hint
    assert len(ce.OPS) >= 19

def test_compare_frames_extras():
    b = pd.DataFrame({"a": [1, 2, 3]}); a = b.assign(c=[1, 1, 1]); a.loc[0, "a"] = 9
    c = compare_frames(b, a); assert c["added"] == ["c"] and c["cells_changed"] == 1
    assert compare_frames(b, b.head(2))["cells_changed"] is None

def test_edge_datasets_do_not_crash_quality_engine():
    for df in [pd.DataFrame({"a": ["x", "y"]}), pd.DataFrame({"a": [1.0]}), pd.DataFrame({"a": [None, None]}), pd.DataFrame({"a": [1.0] * 5, "b": [2.0] * 5})]:
        q.quality_score(df); q.validation_report(df); q.missing_patterns(df); q.duplicate_groups(df); q.usable_numeric(df); q.row_missing_distribution(df)
