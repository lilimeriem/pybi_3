from streamlit.testing.v1 import AppTest
from tests import fixtures as fx


def test_dataset_switch_clears_feature_state_but_keeps_session_preferences():
    at = AppTest.from_file("../app.py", default_timeout=60); at.run()
    ws = at.session_state["ws"]
    ws.load(fx.make_retail(), "retail.csv", {})
    at.session_state["page"] = "explorer"
    at.session_state["theme"] = "dark"
    at.session_state["ollama_url"] = "http://localhost:11434"
    at.run()

    at.session_state["fb"] = {"groups": ["old filter"]}
    at.session_state["ex_applied"] = {"spec": "old dataset"}
    at.session_state["clean_prev"] = {"preview": "old dataset"}
    at.session_state["rules"] = {"list": ["old rule"]}
    at.session_state["_memo"] = {(ws.dataset_id, ws.version, "old"): "old result"}
    old_id = ws.dataset_id
    ws.load(fx.make_sensors(), "sensor.csv", {})
    at.run()

    assert not at.exception
    assert ws.dataset_id != old_id
    assert at.session_state["page"] == "explorer"
    assert at.session_state["theme"] == "dark"
    assert at.session_state["ollama_url"] == "http://localhost:11434"
    assert at.session_state["fb"]["groups"] != ["old filter"]
    for key in ("ex_applied", "clean_prev", "rules", "_pybi_dataset_state"):
        assert key not in at.session_state
    assert all(key[:2] == (ws.dataset_id, ws.version) for key in at.session_state.get("_memo", {}))


def test_dataset_scoped_widget_keys_change_on_dataset_and_version():
    at = AppTest.from_file("../app.py", default_timeout=60); at.run()
    ws = at.session_state["ws"]
    ws.load(fx.make_retail(), "retail.csv", {}); at.run()
    first = f"pybi:{ws.dataset_id}:visualization:x:{ws.version}"
    old_id, old_version = ws.dataset_id, ws.version
    ws.apply(ws.df.copy(), "identity operation"); at.run()
    assert ws.version == old_version + 1
    second = f"pybi:{ws.dataset_id}:visualization:x:{ws.version}"
    assert first != second
    ws.load(fx.make_sensors(), "sensor.csv", {}); at.run()
    assert ws.dataset_id != old_id
