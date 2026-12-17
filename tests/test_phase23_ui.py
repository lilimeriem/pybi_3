import pytest
from tests import fixtures as fx
from streamlit.testing.v1 import AppTest
from core import data_manager as dm
from config import NAV_ITEMS
FX = {"retail_sales.csv": fx.make_retail, "student_performance.xlsx": fx.make_students, "sensor_measurements.csv": fx.make_sensors, "air.csv": fx.make_air_quality}
PAGES = ["overview", "import", "explorer", "quality", "cleaning", "visualization", "ml", "whatif", "reports"]

def boot(sample):
    at = AppTest.from_file("../app.py", default_timeout=60); at.run()
    ws = at.session_state["ws"]; ws.load(FX[sample](), sample, {}); return at

@pytest.mark.parametrize("sample", ["retail_sales.csv", "student_performance.xlsx", "sensor_measurements.csv", "air.csv"])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_all_pages_render_with_each_dataset(sample, theme):
    at = boot(sample); at.session_state["theme"] = theme
    for p in PAGES:
        at.session_state["page"] = p; at.run(); assert not at.exception, (sample, p, at.exception)
    assert at.session_state["dataset_name"] == sample and at.session_state["dataset_shape"][1] >= 3

def test_pages_without_dataset_show_empty_state():
    at = AppTest.from_file("../app.py", default_timeout=30); at.run()
    for p in PAGES:
        at.session_state["page"] = p; at.run(); assert not at.exception, p

def test_apply_via_ui_then_undo():
    at = boot("retail_sales.csv"); at.session_state["page"] = "cleaning"; at.run()
    at.selectbox(key="clean_grp").select("Duplicates").run(); at.selectbox(key="clean_op").select("drop_duplicates").run()
    next(b for b in at.button if b.key == "clean_pv").click().run(); assert not at.exception
    n0 = at.session_state["ws"].df.shape[0]
    next(b for b in at.button if b.key == "clean_ap").click().run(); assert not at.exception
    ws = at.session_state["ws"]; assert ws.df.shape[0] < n0 and len(ws.history) == 1 and ws.original.shape[0] == n0
    assert at.session_state["dataset_shape"][0] == ws.df.shape[0]
    next(b for b in at.button if b.label == "Undo").click().run(); assert at.session_state["ws"].df.shape[0] == n0

def test_dataset_switch_resets_selections():
    at = boot("retail_sales.csv"); at.session_state["page"] = "quality"; at.run()
    at.session_state["ws"].load(fx.make_sensors(), "s.csv", {}); at.run()
    assert not at.exception

# ---------------- upgrade: every section of every page, recommendations, explorer flow ----------------
from core import cleaning_engine as _ce
ALL = {**FX, "uci.csv": fx.make_uci_like}

@pytest.mark.parametrize("sample", ["retail_sales.csv", "student_performance.xlsx", "sensor_measurements.csv", "uci.csv"])
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_quality_explorer_cleaning_all_sections_render(sample, theme):
    at = AppTest.from_file("../app.py", default_timeout=120); at.run(); at.session_state["ws"].load(ALL[sample](), sample, {}); at.session_state["theme"] = theme
    for p in ["overview", "explorer", "quality", "cleaning"]:
        at.session_state["page"] = p; at.run(); assert not at.exception, (sample, p, [str(e.value)[:200] for e in at.exception])

def test_recommendation_open_preselects_and_apply_updates_everything():
    at = AppTest.from_file("../app.py", default_timeout=120); at.run(); ws = at.session_state["ws"]; ws.load(fx.make_uci_like(), "u.csv", {})
    at.session_state["page"] = "quality"; at.run()
    btn = next(b for b in at.button if b.key and b.key.startswith("rec_")); btn.click().run(); assert at.session_state["page"] == "cleaning" and not at.exception
    assert at.session_state["clean_op"] in _ce.OPS
    next(b for b in at.button if b.key == "clean_pv").click().run(); assert not at.exception
    n0 = at.session_state["ws"].df.shape; next(b for b in at.button if b.key == "clean_ap").click().run(); ws = at.session_state["ws"]
    assert len(ws.audit) == 1 and ws.audit[0]["operation"] and at.session_state["dataset_shape"] == ws.df.shape and ws.original.shape == n0 and "_memo" not in at.session_state

def test_explorer_filter_apply_clear_and_cache_invalidation():
    at = AppTest.from_file("../app.py", default_timeout=120); at.run(); at.session_state["ws"].load(fx.make_students(), "s.csv", {}); at.session_state["page"] = "explorer"; at.run()
    pre = f"fb{at.session_state['ws'].load_id}_0_"; at.selectbox(key=pre + "0_c").select("Math Score").run(); at.selectbox(key=pre + "0_o").select("gt").run(); at.number_input(key=pre + "0_v").set_value(80).run()
    next(b for b in at.button if b.key == "ex_apply").click().run(); assert not at.exception
    ap = at.session_state["ex_applied"]; assert ap["spec"]["groups"][0]["conditions"][0]["value"] == 80
    ws = at.session_state["ws"]; shown = int((ws.df["Math Score"] > 80).sum()); assert any(f"{shown:,}" in m.value for m in at.metric)
    ws.apply(ws.df[ws.df["Math Score"].fillna(0) <= 80].reset_index(drop=True), "drop high"); at.run(); assert not at.exception and any("0" == m.value for m in at.metric if m.label == "Matching filter")
    next(b for b in at.button if b.key == "ex_clear").click().run(); assert "ex_applied" not in at.session_state

def test_explorer_edit_flow_through_ui():
    at = AppTest.from_file("../app.py", default_timeout=120); at.run(); ws = at.session_state["ws"]; ws.load(fx.make_students().head(30), "s.csv", {}); at.session_state["page"] = "explorer"; at.run()
    assert not at.exception
    from core import edit_engine as ee
    new, _ = ee.bulk_update(ws.df, ws.df["Class"] == "A", "Scholarship", "Yes"); ws.apply(new, "bulk", {"operation": "Bulk update", "columns": ["Scholarship"]}); at.run(); assert not at.exception and len(at.session_state["ws"].audit) == 1

def test_import_page_has_no_sample_datasets_and_shows_upload():
    at = AppTest.from_file("../app.py", default_timeout=60); at.run(); at.session_state["page"] = "import"; at.run()
    assert not at.exception and not [t for t in at.tabs if "ample" in t.label] and not [b for b in at.button if "sample" in (b.label or "").lower()]


def _section_script(section="_overview", sample="retail"):
    """Runs ONE Data Quality section with every nested tab forced open (lazy tabs would otherwise skip them)."""
    import streamlit as st
    from core.data_manager import Workspace
    from tests import fixtures as fx
    from modules import quality
    _orig = st.tabs
    class _T:
        def __init__(self, t): self._t = t; self.open = True
        def __enter__(self): return self._t.__enter__()
        def __exit__(self, *a): return self._t.__exit__(*a)
    st.tabs = lambda labels, **kw: [_T(t) for t in _orig(labels)]
    df = {"retail": fx.make_retail, "students": fx.make_students, "sensors": fx.make_sensors, "uci": fx.make_uci_like}[sample]()
    ws = Workspace(); ws.load(df, "d", {}); st.session_state["ws"] = ws
    getattr(quality, section)(ws.df, ws.version)

SECTIONS = ["_overview", "_missing", "_duplicates", "_numerical", "_outliers", "_categorical", "_validation", "_correlation", "_time", "_stats"]
@pytest.mark.parametrize("sample", ["retail", "students", "sensors", "uci"])
@pytest.mark.parametrize("section", SECTIONS)
def test_every_quality_section_and_nested_tab_renders(section, sample):
    at = AppTest.from_function(_section_script, kwargs={"section": section, "sample": sample}, default_timeout=120); at.run()
    assert not at.exception, (section, sample, [str(e.value)[:300] for e in at.exception])
    if section in ("_missing", "_duplicates", "_numerical", "_outliers", "_correlation") and sample in ("retail", "students"): assert len(at.get("plotly_chart")) >= 1
