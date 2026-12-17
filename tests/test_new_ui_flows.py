from streamlit.testing.v1 import AppTest
import pandas as pd
from tests import fixtures as fx
from components import state
from core import storage

def _page(page, sample="retail"):
    at=AppTest.from_file("../app.py",default_timeout=90); at.run()
    ws=at.session_state["ws"]
    ws.load(fx.make_retail(),"retail.csv",{})
    at.session_state["page"]=page; at.run()
    assert not at.exception
    return at,ws

def _key(ws,feature,name): return f"pybi:{ws.dataset_id}:{feature}:{name}"

def test_visualization_adds_and_saves_a_recommended_dashboard():
    at,ws=_page("visualization")
    key=_key(ws,"viz","rec_0")
    next(b for b in at.button if b.key==key).click().run()
    assert not at.exception and len(at.session_state["_pybi_dataset_state"]["visualization"]["values"]["dashboard"]["components"])==1
    savekey=_key(ws,"viz","save_as_name")
    at.text_input(key=savekey).set_value("UI dashboard").run()
    next(b for b in at.button if b.key==_key(ws,"viz","save_new")).click().run()
    assert storage.get_object("dashboard","UI dashboard") is not None

def test_dashboard_supports_simultaneous_filters_without_changing_workspace():
    at,ws=_page("visualization")
    before=ws.df.copy(deep=True)
    key=_key(ws,"viz","filter_count")
    at.select_slider(key=key).set_value(2).run()
    assert not at.exception
    draft=at.session_state["_pybi_dataset_state"]["visualization"]["values"]["dashboard"]
    assert len(draft["filters"])==2
    pd.testing.assert_frame_equal(ws.df,before)

def test_dashboard_renders_duplicate_charts_with_distinct_streamlit_ids():
    at,ws=_page("visualization")
    dashboard=at.session_state["_pybi_dataset_state"]["visualization"]["values"]["dashboard"]
    spec={"type":"chart","kind":"histogram","x":"Revenue","title":"Repeated chart"}
    dashboard["components"]=[dict(spec),dict(spec)]
    at.run()
    assert not at.exception

def test_report_generation_and_current_state_exports_render():
    at,ws=_page("reports")
    next(b for b in at.button if b.key==_key(ws,"reports","generate")).click().run()
    assert not at.exception
    report=at.session_state["_pybi_dataset_state"]["reports"]["values"]["draft"]
    assert report["fingerprint"]==ws.content_fingerprint
    epoch=at.session_state['_pybi_dataset_state']['reports']['values']['epoch']
    assert any(d.key==_key(ws,"reports",f"{report['report_id']}_pdf_{epoch}") for d in at.download_button)

def test_whatif_and_ml_pages_render_with_real_dataset():
    at,ws=_page("whatif")
    assert not at.exception and any(b.label=="Run scenario" for b in at.button)
    at.session_state["page"]="ml"; at.run()
    assert not at.exception and any(b.label=="Train and evaluate" for b in at.button)
