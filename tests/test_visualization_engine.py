import pandas as pd
import numpy as np
import pytest

from core import visualization_engine as ve


def test_recommendations_match_available_types():
    df = pd.DataFrame({"when": pd.date_range("2024-01-01", periods=4), "group": ["A", "B", "A", "B"], "value": [1, 3, 2, 4], "other": [2, 4, 3, 5]})
    recs = ve.recommend(df)
    kinds = {r["kind"] for r in recs}
    assert {"histogram", "donut", "line", "scatter"}.issubset(kinds)
    assert all(r["x"] in df.columns for r in recs)


def test_chart_builders_return_real_data_and_validate_inputs():
    df = pd.DataFrame({"category": ["a", "b", "a"], "x": [1, 2, 3], "y": [2, 4, 6], "date": pd.date_range("2024-01-01", periods=3)})
    fig, data, sampled = ve.build_chart(df, {"kind": "bar", "x": "category", "title": "Counts"})
    assert len(fig.data) and data["Count"].sum() == 3 and not sampled
    fig, grouped, _ = ve.build_chart(df, {"kind": "bar", "x": "category", "y": "y", "aggregation": "mean"})
    assert grouped.set_index("category").loc["a", "mean y"] == 4
    fig, line, _ = ve.build_chart(df, {"kind": "line", "x": "date", "y": "y", "aggregation": "mean", "frequency": "D"})
    assert len(line) == 3
    with pytest.raises(ValueError): ve.build_chart(df, {"kind": "scatter", "x": "category", "y": "y"})
    with pytest.raises(ValueError): ve.build_chart(df, {"kind": "histogram", "x": "missing"})


def test_dashboard_filters_do_not_mutate_input():
    df = pd.DataFrame({"value": [1, 2, 3]})
    before = df.copy(deep=True)
    view = ve.apply_filters(df, [{"col": "value", "op": "between", "value": 2, "value2": 3}])
    assert view["value"].tolist() == [2, 3]
    pd.testing.assert_frame_equal(df, before)


def test_additional_distribution_and_categorical_charts():
    df = pd.DataFrame({"group": ["a", "b", "a", "c", "a"], "value": [1., 2., 3., 4., 5.]})
    for kind in ("density", "ecdf", "pareto", "pie", "donut", "treemap"):
        x = "value" if kind in {"density", "ecdf"} else "group"
        fig, data, sampled = ve.build_chart(df, {"kind": kind, "x": x, "title": kind})
        assert fig.data and not sampled and len(data)
    fig, data, _ = ve.build_chart(df, {"kind": "density", "x": "value"})
    assert fig.data[0].type == "scatter"
    with pytest.raises(ValueError, match="12 categories"):
        ve.build_chart(pd.DataFrame({"group": [str(i) for i in range(13)]}), {"kind": "pie", "x": "group"})


def test_bubble_chart_requires_numeric_size():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [2, 4, 6], "size": [3, 4, 5]})
    fig, _, _ = ve.build_chart(df, {"kind": "bubble", "x": "x", "y": "y", "size": "size"})
    assert fig.data
    with pytest.raises(ValueError, match="numeric"):
        ve.build_chart(df.assign(size=["s", "m", "l"]), {"kind": "bubble", "x": "x", "y": "y", "size": "size"})


def test_statistical_diagnostic_and_dense_relationship_charts():
    df=pd.DataFrame({"a":np.arange(40,dtype=float),"b":np.arange(40,dtype=float)**2,"group":["A","B"]*20,"date":pd.date_range("2024-01-01",periods=40)})
    for spec in (
        {"kind":"hexbin","x":"a","y":"b"},
        {"kind":"scatter_matrix","columns":["a","b"]},
        {"kind":"qq","x":"a"},
        {"kind":"lag","x":"a","lag":2},
        {"kind":"autocorrelation","x":"a","max_lag":10},
        {"kind":"waterfall","x":"group","y":"a","aggregation":"sum"},
        {"kind":"missingness"},
        {"kind":"line","x":"date","y":"a","frequency":"D","rolling_window":3},
    ):
        fig,data,_=ve.build_chart(df,spec)
        assert fig.data and len(data)


def test_dashboard_html_export_uses_real_components_and_escapes_text():
    df=pd.DataFrame({"value":[1,2,3],"group":["a","b","a"]})
    html=ve.dashboard_to_html(df,{"name":"<Sales>","layout":2,"components":[{"type":"kpi","column":"value","aggregation":"sum","title":"Total"},{"type":"text","title":"Note","text":"<script>bad</script>"},{"type":"chart","kind":"bar","x":"group","title":"Counts"}]})
    assert "<title>&lt;Sales&gt;</title>" in html and "<script>bad</script>" not in html and "Total" in html and "plotly" in html


def test_hierarchical_time_and_composition_charts():
    dates=pd.date_range("2024-01-01",periods=60,freq="D")
    df=pd.DataFrame({"date":dates,"region":["North","South"]*30,"product":["A","B","C"]*20,"value":np.arange(60,dtype=float)+1,"other":np.arange(60,dtype=float)**2,"group":["X","Y"]*30})
    for spec in (
        {"kind":"sunburst","columns":["region","product"]},
        {"kind":"calendar_heatmap","x":"date"},
        {"kind":"time_box","x":"date","y":"value","frequency":"W"},
        {"kind":"correlation_pairs","columns":["value","other"],"method":"pearson"},
        {"kind":"bar","x":"region","y":"value","color":"group","aggregation":"sum","barmode":"percent"},
    ):
        fig,data,_=ve.build_chart(df,spec)
        assert fig.data and len(data)
    with pytest.raises(ValueError,match="non-negative"):
        ve.build_chart(df.assign(value=-df["value"]),{"kind":"bar","x":"region","y":"value","color":"group","aggregation":"sum","barmode":"percent"})
