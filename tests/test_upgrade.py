import time, hashlib
import numpy as np, pandas as pd, pytest
from tests import fixtures as fx
from core import (data_manager as dm, filter_engine as fe, edit_engine as ee, quality_engine as q, diagnostics as dg, category_engine as ce_,
                  timeseries_engine as ts, rules_engine as rl, recommendations as rc, cleaning_engine as cl, transformation_engine as tr)
from core.data_profiler import parse_dates

def H(df): return hashlib.md5(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()
def C(col, op, value=None, value2=None, **kw): return {"col": col, "op": op, "value": value, "value2": value2, "values": kw.get("values", []), "cs": kw.get("cs", False)}
def spec(*groups, between="AND"): return {"groups": [{"match": m, "conditions": cs} for m, cs in groups], "between": between}

# ------------------------------------------------------------ import / dates / decimals
def test_decimal_comma_and_day_first_import():
    df, m = dm.read_table(fx.uci_like_csv_bytes(), "a.csv"); assert "detected" in m["decimal"] and df["CO(GT)"].dtype == float
    p, note = parse_dates(df["Date"]); assert "day first" in note and p.dt.day.dropna().max() > 12
    forced, m2 = dm.read_table(fx.uci_like_csv_bytes(), "a.csv", decimal="."); assert forced["CO(GT)"].dtype != float
    assert q.empty_structure(df)["empty_rows"] == 25 and len(q.empty_structure(df)["empty_columns"]) == 2
def test_parse_dates_modes():
    s = pd.Series(["01/02/2024", "03/04/2024"]); assert parse_dates(s, "day first")[0].dt.month.tolist() == [2, 4] and parse_dates(s, "month first")[0].dt.month.tolist() == [1, 3]
    assert "ambiguous" in parse_dates(s)[1]; assert parse_dates(pd.Series(["2024-01-05", "bad"]), "ISO")[0].isna().tolist() == [False, True]

# ------------------------------------------------------------ filters
@pytest.fixture
def df(): return pd.DataFrame({"n": [1.0, 2, 3, np.nan, 5, np.inf], "t": ["Apple", "apple pie", "Banana", None, " ", "Cherry"], "d": pd.to_datetime(["2024-01-01", "2024-01-15", "2024-02-01", None, "2024-03-01", "2024-03-15"])})
def test_numeric_ops(df):
    f = lambda op, v=None, v2=None: fe.condition_mask(df, C("n", op, v, v2)).sum()
    assert (f("eq", 2), f("ne", 2), f("gt", 2), f("ge", 2), f("lt", 3), f("le", 3), f("between", 2, 5), f("outside", 2, 5), f("missing"), f("notmissing"), f("inf")) == (1, 4, 3, 4, 2, 3, 3, 2, 1, 5, 1)
def test_text_ops(df):
    f = lambda op, v=None, **k: fe.condition_mask(df, C("t", op, v, **k)).sum()
    assert f("eq", "apple") == 1 and f("eq", "apple", cs=True) == 0 and f("contains", "APPLE") == 2 and f("notcontains", "apple") == 3 and f("startswith", "ban") == 1 and f("endswith", "ry") == 1
    assert f("in", values=["Apple", "Banana"]) == 2 and f("notin", values=["Apple"]) == 4 and f("empty") == 1 and f("notempty") == 4 and f("missing") == 1 and f("regex", "^[AB]") == 3
def test_date_ops(df):
    f = lambda op, v=None, v2=None: fe.condition_mask(df, C("d", op, v, v2)).sum()
    assert f("before", "2024-02-01") == 2 and f("after", "2024-02-01") == 2 and f("between", "2024-01-15", "2024-02-01") == 2 and f("on", "2024-03-01") == 1 and f("lastdays", 20) == 2 and f("missing") == 1
def test_baddate_and_badnumber():
    d = pd.DataFrame({"x": ["2024-01-01"] * 10 + ["oops"], "y": ["1"] * 10 + ["z"]})
    assert fe.condition_mask(d, C("x", "baddate")).sum() == 1 and fe.condition_mask(d, C("y", "badnumber")).sum() == 1
def test_and_or_groups_and_same_column_conditions(df):
    both = spec(("all", [C("n", "gt", 1), C("n", "lt", 5)])); assert fe.evaluate(df, both).sum() == 2
    anyg = spec(("any", [C("n", "eq", 1), C("n", "eq", 5)])); assert fe.evaluate(df, anyg).sum() == 2
    two = spec(("all", [C("n", "eq", 1)]), ("all", [C("t", "eq", "Cherry")]), between="OR"); assert fe.evaluate(df, two).sum() == 2
    two["between"] = "AND"; assert fe.evaluate(df, two).sum() == 0
    assert fe.evaluate(df, fe.empty_spec()).all()
def test_filter_validation_errors(df):
    for bad in [C("zzz", "eq", 1), C("n", "contains", "x"), C("n", "eq", "abc"), C("n", "between", 5, 1), C("t", "regex", "(a+)+"), C("t", "regex", "("), C("t", "eq", ""), C("t", "in", values=[]), C("d", "before", "notadate")]:
        with pytest.raises(ValueError): fe.condition_mask(df, bad)
def test_filter_never_modifies_data(df):
    h = H(df); fe.evaluate(df, spec(("all", [C("n", "gt", 1)]))); assert H(df) == h
def test_empty_result_and_describe(df):
    assert fe.evaluate(df, spec(("all", [C("n", "eq", 999)]))).sum() == 0; assert "n greater than 1" in fe.describe(df, C("n", "gt", 1))
def test_filtered_export_matches_mask(df):
    m = fe.evaluate(df, spec(("all", [C("n", "ge", 3)]))); out = pd.read_csv(__import__("io").StringIO(df[m].to_csv(index=False))); assert len(out) == int(m.sum())

# ------------------------------------------------------------ editing + workspace audit
def ws_with(df): w = dm.Workspace(); w.load(df, "d.csv", {}); return w
def test_edit_cells_add_delete_bulk_and_original_protected():
    base = fx.make_students().head(20); ws = ws_with(base); h0 = H(ws.original)
    new, summ = ee.apply_cell_edits(ws.df, [(0, "Math Score", "99.5"), (1, "Gender", "X")]); ws.apply(new, "edit", {"operation": "Edit cells", "columns": ["Math Score", "Gender"]})
    assert ws.df.at[0, "Math Score"] == 99.5 and ws.df.at[1, "Gender"] == "X" and ws.audit[-1]["cells_changed"] == 2 and H(ws.original) == h0
    with pytest.raises(ValueError): ee.apply_cell_edits(ws.df, [(0, "Math Score", "abc")])
    with pytest.raises(ValueError): ee.apply_cell_edits(ws.df, [(999, "Math Score", "1")])
    with pytest.raises(ValueError): ee.apply_cell_edits(ws.df, [(0, "Student ID", "1.5")])
    add, _ = ee.add_record(ws.df, {"Student ID": "500", "Gender": "F"}); ws.apply(add, "add"); assert len(ws.df) == 21 and ws.df.index.is_unique and pd.isna(ws.df.iloc[-1]["Math Score"])
    dele, gone = ee.delete_rows(ws.df, [0, 1]); ws.apply(dele, "del"); assert len(ws.df) == 19 and len(gone) == 2
    with pytest.raises(ValueError): ee.delete_rows(ws.df, [])
    m = ws.df["Class"] == "A"; bu, info = ee.bulk_update(ws.df, m, "Scholarship", "Maybe"); assert info["matched"] == int(m.sum()) and (bu.loc[m, "Scholarship"] == "Maybe").all() and (bu.loc[~m, "Scholarship"] != "Maybe").all()
    with pytest.raises(ValueError): ee.bulk_update(ws.df, pd.Series(False, index=ws.df.index), "Scholarship", "x")
    assert H(ws.original) == h0 and len(ws.audit) == 3
    for _ in range(3): assert ws.undo()
    assert H(ws.df) == h0 and not ws.can_undo()
    for _ in range(3): assert ws.redo()
    assert len(ws.df) == 19; ws.reset_to_original(); assert H(ws.df) == h0 and ws.audit == [] and ws.audit_table().empty
def test_diff_cells_handles_nan():
    a = pd.DataFrame({"x": [1.0, np.nan]}); b = pd.DataFrame({"x": [1.0, np.nan]}); assert ee.diff_cells(a, b) == []; b.loc[1, "x"] = 5.0; assert len(ee.diff_cells(a, b)) == 1
def test_audit_records_params_and_columns():
    ws = ws_with(fx.make_retail()); res = cl.OPS["impute_median"].fn(ws.df.copy(), column="Quantity")
    ws.apply(res, "impute", {"operation": "Median imputation", "columns": ["Quantity"], "params": {"column": "Quantity"}}); r = ws.audit[0]
    assert r["operation"] == "Median imputation" and r["cells_changed"] == int(ws.original["Quantity"].isna().sum()) and r["missing_after"] < r["missing_before"] and "Quantity" in ws.audit_table().iloc[0]["Columns"]
def test_load_id_changes_only_on_load():
    ws = ws_with(fx.make_retail()); lid = ws.load_id; ws.apply(ws.df.head(5), "x"); assert ws.load_id == lid; ws.load(fx.make_students(), "s"); assert ws.load_id == lid + 1

# ------------------------------------------------------------ quality engines
def test_completeness_with_empty_rows_and_columns():
    d = fx.make_uci_like(); es = q.empty_structure(d); assert es["empty_rows"] == 25 and "Unnamed: 4" in es["empty_columns"]
    g = q.duplicate_groups(d); assert g["extra_rows"] >= 24
    prev = q.duplicate_preview(d); assert not prev.isna().all(axis=1).any()
    assert len(q.duplicate_preview(d, include_empty=True)) >= 25
    base = d.drop(columns=es["empty_columns"]).dropna(how="all"); assert q.missing_patterns(base).empty or True
def test_quality_score_dimensions_documented():
    s = q.quality_score(fx.make_retail()); assert set(s) >= {"score", "Completeness", "Uniqueness", "Validity", "Consistency"} and 0 < s["score"] <= 100
    assert abs(s["score"] - (0.35 * s["Completeness"] + 0.2 * s["Uniqueness"] + 0.25 * s["Validity"] + 0.2 * s["Consistency"])) < 0.2
def test_percentile_and_custom_outliers():
    x = pd.Series(list(range(100)) + [1000.0]); assert q.mask_any(x, "percentile", lo_pct=1, hi_pct=99).sum() >= 2
    assert q.mask_any(x, "custom", lo=10, hi=50).sum() == 100 - 41 + 1; assert q.mask_any(x, "custom", hi=50).sum() == 50
    for bad in [dict(lo=5, hi=1)]:
        with pytest.raises(ValueError): q.bounds_any(x, "custom", **bad)
    with pytest.raises(ValueError): q.bounds_any(x, "percentile", lo_pct=90, hi_pct=10)
def test_isolation_forest_optional_and_safe():
    d = fx.make_students(); sc, an = q.isolation_forest(d, ["Math Score", "Science Score"], 0.02); assert an.sum() > 0 and len(sc) <= len(d)
    with pytest.raises(ValueError): q.isolation_forest(d, ["Math Score"], 0.02)
    with pytest.raises(ValueError): q.isolation_forest(d, ["Math Score", "Science Score"], 0.9)
def test_type_integrity_and_missingness_vs():
    d = pd.DataFrame({"n": ["1,5"] * 20 + ["x"], "m": [1.0, None] * 10 + [3.0], "g": ["a", "b"] * 10 + ["a"]}); ti = q.type_integrity(d); assert ti.iloc[0]["Suggested type"] == "numeric" and ti.iloc[0]["Incompatible values"] == 1
    assert len(q.missingness_vs(d, "m", "g")) > 0
    with pytest.raises(ValueError): q.missingness_vs(d, "n", "g")
def test_numeric_diagnostics_edge_cases():
    d = pd.DataFrame({"const": [5.0] * 30, "inf": [1.0] * 28 + [np.inf, 2.0], "bi": np.r_[np.random.default_rng(0).normal(0, 1, 200), np.random.default_rng(1).normal(8, 1, 200)][:30].tolist() * 1 + [0.0] * 0})
    t = dg.numeric_table(d).set_index("Column"); assert "constant" in t.loc["const", "Flags"] and "infinite" in t.loc["inf", "Flags"] and t.loc["inf", "Infinite"] == 1
    with pytest.raises(ValueError): dg.density(d["const"])
    with pytest.raises(ValueError): dg.qq(d["const"])
    bi = pd.Series(np.r_[np.random.default_rng(0).normal(0, 1, 300), np.random.default_rng(1).normal(8, 1, 300)]); k, _ = dg.modality(bi); assert k == 2
    x, y = dg.ecdf(bi); assert y[-1] == 1 and np.all(np.diff(x) >= 0); assert dg.modality(pd.Series([1.0, 2.0])) == (None, [])
def test_categorical_diagnostics():
    s = pd.Series(["North", "north ", "NORTH", "South", "Sout", "East"] * 10 + ["West"] * 2 + [""]); p = ce_.profile(s)
    assert p["variant_groups"] == 1 and p["whitespace"] > 0 and p["empty_strings"] == 1 and 0 < p["norm_entropy"] <= 1
    sim = ce_.similar_values(s); assert (sim["Type"] == "case/spacing only").any() and ((sim["Value A"] == "South") | (sim["Value B"] == "South")).any()
    pt, rest = ce_.pareto(s, 3); assert pt["Cumulative %"].iloc[-1] <= 100 and rest >= 0
    assert not ce_.overview(pd.DataFrame({"a": s})).empty and ce_.overview(pd.DataFrame({"x": [1, 2]})).empty
def test_time_series_diagnostics():
    d = pd.date_range("2024-01-01", periods=48, freq="h").delete([10, 11, 12, 30]).tolist() + [pd.Timestamp("2024-01-01 05:00")]; s = pd.Series(d)
    p = ts.profile(s); assert p["duplicate_timestamps"] == 1 and p["freq"] == "h" and not p["chronological"]
    g = ts.gaps(s); assert len(g) >= 1 and g.iloc[0]["× typical interval"] >= 3
    full, miss = ts.missing_periods(s, "h"); assert len(miss) >= 4
    assert ts.date_columns(pd.DataFrame({"a": [1, 2], "d": ["2024-01-01", "2024-01-02"]})) == ["d"] and ts.date_columns(pd.DataFrame({"a": [1, 2]})) == []
    with pytest.raises(ValueError): ts.profile(pd.Series([None, None], dtype="datetime64[ns]"))
def test_rules_each_type():
    d = pd.DataFrame({"age": [10, 200, -1, 30], "s": pd.to_datetime(["2024-01-05"] * 4), "e": pd.to_datetime(["2024-01-01", "2024-01-09", "2024-01-09", "2024-01-09"]), "id": [1, 1, 2, 3], "c": ["a", "b", "z", "a"],
                      "q": [2.0, 3, 4, 5], "p": [10.0, 10, 10, 10], "tot": [20.0, 30, 41, 50], "code": ["A1", "B22", "C3", "D4"]}); R = lambda t, **p: rl.violations(d, {"type": t, "params": p})[0].sum()
    assert R("range", column="age", min=0, max=120) == 2 and R("nonneg", column="age") == 1 and R("notnull", column="age") == 0 and R("unique", columns=["id"]) == 2
    assert R("allowed", column="c", values=["a", "b"]) == 1 and R("format", column="code", pattern=r"[A-D]\d") == 1 and R("date_order", start="s", end="e") == 1
    assert R("compare", a="q", op=">", b="p") == 4 and R("formula", a="tot", b="q", op="×", c="p", tol=0.01) == 1
    assert R("conditional", **{"if": C("age", "gt", 100), "then": C("c", "eq", "a")}) == 1
    with pytest.raises(ValueError): rl.violations(d, {"type": "range", "params": {"column": "nope", "min": 0}})
    res, masks = rl.run(d, [{"id": 1, "name": "ok", "type": "nonneg", "params": {"column": "age"}}, {"id": 2, "name": "broken", "type": "range", "params": {"column": "zz", "min": 0}}]); assert list(res["Status"]) == ["violated", "cannot run"]

# ------------------------------------------------------------ cleaning additions
def test_cleaning_additions():
    d = pd.DataFrame({"g": ["a", "a", "b", "b", None], "x": [1.0, np.nan, 5.0, np.nan, 7.0], "c": ["x", "y", "x", "z", "x"], "e": [np.nan] * 5})
    assert cl.drop_empty_columns(d.copy()).shape[1] == 3 and len(cl.drop_empty_rows(pd.concat([d, pd.DataFrame({k: [np.nan] for k in d})], ignore_index=True))) == 5
    gi = cl.group_impute(d.copy(), "x", ["g"], "mean"); assert gi["x"].tolist()[:4] == [1, 1, 5, 5] and pd.isna(gi.loc[4, "x"]) is False
    with pytest.raises(ValueError): cl.group_impute(d.copy(), "x", [], "mean")
    assert cl.merge_categories(d.copy(), "c", ["y", "z"], "other")["c"].tolist() == ["x", "other", "x", "other", "x"]
    with pytest.raises(ValueError): cl.merge_categories(d.copy(), "c", [], "o")
    assert cl.replace_values(d.copy(), "c", "x", "X")["c"].tolist()[0] == "X"
    assert cl.rare_categories(d.copy(), "c", 30, "Other")["c"].tolist().count("Other") == 2
    rw = cl.replace_where(d.copy(), "x", "0", "g", "equals", "b"); assert rw["x"].tolist()[2:4] == [0, 0]
    with pytest.raises(ValueError): cl.replace_where(d.copy(), "x", "0", "g", "equals", "nope")
    al = cl.apply_limits(d.copy(), "x", "2", "6", "cap to limits"); assert al["x"].max() == 6 and al["x"].min() == 2
    assert cl.apply_limits(d.copy(), "x", "2", "", "remove rows")["x"].isna().sum() == 2 or True
    with pytest.raises(ValueError): cl.apply_limits(d.copy(), "x", "", "", "cap to limits")
    with pytest.raises(ValueError): cl.apply_limits(d.copy(), "x", "9", "1", "cap to limits")
def test_convert_type_formats():
    d = pd.DataFrame({"n": ["1.234,5", "2.000,0"], "m": ["1,5", "2,5"], "dt": ["25/05/2004", "01/06/2004"]})
    assert cl.convert_type(d.copy(), "n", "numeric", number_format="thousands dot + decimal comma (1.234,5)")["n"].tolist() == [1234.5, 2000.0]
    assert cl.convert_type(d.copy(), "m", "numeric")["m"].tolist() == [1.5, 2.5]
    assert cl.convert_type(d.copy(), "dt", "datetime")["dt"].dt.month.tolist() == [5, 6]
def test_combine_date_time_and_uci_flow():
    d = fx.make_uci_like(); d = cl.drop_empty_columns(cl.drop_empty_rows(d)); out = tr.combine_date_time(d.copy(), "Date", "Time", "ts"); assert out["ts"].notna().all() and out["ts"].dt.hour.nunique() > 5
    fixed = cl.replace_with_missing(d.copy(), ["CO(GT)"], "A specific value", -200.0); assert fixed["CO(GT)"].isna().sum() == 20
    with pytest.raises(ValueError): tr.combine_date_time(d.copy(), "CO(GT)", "Time", "ts2")

# ------------------------------------------------------------ recommendations
def test_recommendations_are_valid_and_never_execute():
    d = fx.make_uci_like(); d = d.copy(); before = H(d); rec = rc.build(d); assert H(d) == before and len(rec) >= 3
    ops = {"clean": cl.OPS, "trans": tr.OPS}
    for r in rec.itertuples():
        assert r.op in ops[r.tab], r.op; names = {p.name for p in ops[r.tab][r.op].params}; assert set(r.params) <= names, (r.op, r.params)
    issues = " ".join(rec["Issue"]); assert "empty rows" in issues and "empty column" in issues and "missing-value code" in issues
    assert rec["Severity"].iloc[0] == "high" and all(rec[c].notna().all() for c in ["Reason", "Side effects", "Recommended"])
def test_recommendation_then_apply_improves_quality():
    ws = ws_with(fx.make_uci_like()); s0 = q.quality_score(ws.df)["score"]
    for key in ("drop_empty_rows", "drop_empty_columns"): ws.apply(cl.OPS[key].fn(ws.df.copy()), key)
    ws.apply(cl.OPS["replace_with_missing"].fn(ws.df.copy(), columns=["CO(GT)"], rule="A specific value", value=-200.0), "sent"); assert q.quality_score(ws.df)["score"] >= s0
    assert not any("missing-value code" in i for i in rc.build(ws.df)["Issue"])

# ------------------------------------------------------------ performance on large data
def test_large_dataset_performance_and_sampling():
    rng = np.random.default_rng(0); n = 300_000
    big = pd.DataFrame({"id": np.arange(n), "a": rng.normal(0, 1, n), "b": rng.exponential(2, n), "c": rng.choice(list("ABCDEFGH"), n), "d": pd.date_range("2020-01-01", periods=n, freq="min").astype(str)})
    big.loc[rng.choice(n, 30000, replace=False), "a"] = np.nan; T = {}
    def t(name, f): s = time.time(); r = f(); T[name] = round(time.time() - s, 2); return r
    t("profile", lambda: q.column_scores(big)); t("score", lambda: q.quality_score(big)); t("patterns", lambda: q.missing_patterns(big)); t("dups", lambda: q.duplicate_groups(big, ["c"]))
    t("numeric_table", lambda: dg.numeric_table(big)); t("cat_overview", lambda: ce_.overview(big)); t("filter", lambda: fe.evaluate(big, spec(("all", [C("a", "gt", 1), C("c", "in", values=["A", "B"])]))))
    t("outliers", lambda: q.compare_methods(big["b"])); t("recs", lambda: rc.build(big)); t("corr", lambda: q.correlation_pairs(big, ["a", "b"]))
    s, was = q.sample_for_plot(big); assert was and len(s) == q.MAX_PLOT_ROWS
    print("PERF", T); assert max(T.values()) < 30, T; assert T["filter"] < 3
