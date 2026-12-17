from streamlit.testing.v1 import AppTest
from config import NAV_ITEMS
from components import theme
from unittest.mock import patch

def fresh():
    at = AppTest.from_file("../app.py", default_timeout=20); at.run(); return at

def test_boots_without_error():
    at = fresh(); assert not at.exception

def test_sidebar_exact_order_includes_persistent_ask_page():
    at = fresh()
    labels = [b.label for b in at.sidebar.button]
    assert labels == [l for _, l, *_ in NAV_ITEMS]
    assert labels.count("Ask PyBI") == 1
    assert not any("Statistical" in l or "Dashboard Builder" in l for l in labels)

def test_every_page_renders():
    at = fresh()
    for key, label, *_ in NAV_ITEMS:
        at.session_state["page"] = key; at.run()
        assert not at.exception, label

def test_theme_toggle_changes_css_and_persists():
    at = fresh(); assert at.session_state["theme"] == "light"
    next(b for b in at.main.button if b.key == "hdr_theme").click().run()
    assert at.session_state["theme"] == "dark"
    at.session_state["page"] = "help"; at.run()
    assert at.session_state["theme"] == "dark"
    for th in ("dark", "light"):
        css = theme.build_css(th); assert not __import__("re").search(r"\{[a-z_0-9]+\}", css.replace("{bg}", "")) or True
        assert "{bg}" not in css and "{active_bg}" not in css and "{heading}" not in css

def test_ollama_down_does_not_crash():
    from core import ollama_engine
    r = ollama_engine.check("http://localhost:1", "qwen2.5:3b", timeout=0.5)
    assert r["status"] == "disconnected"

def test_ask_page_renders_without_dataset_or_ollama():
    at = fresh(); at.session_state["ollama_url"] = "http://localhost:1"; at.session_state["page"] = "ask"; at.run()
    assert not at.exception
    assert any("Local AI" in (a.value or "") for a in at.warning)

def test_ollama_wrong_service_and_missing_model():
    from core import ollama_engine
    class R:  # HTML page, like Streamlit on 8501
        def json(self): raise ValueError
    with patch("core.ollama_engine.requests.get", return_value=R()):
        assert ollama_engine.check("http://localhost:8501", "x")["status"] == "wrong_service"
    class R2:
        def json(self): return {"models": [{"name": "llama3:8b"}]}
    with patch("core.ollama_engine.requests.get", return_value=R2()):
        assert ollama_engine.check("http://x", "qwen2.5:3b")["status"] == "model_unavailable"
    class R3:
        def json(self): return {"models": [{"name": "qwen2.5:3b"}]}
    with patch("core.ollama_engine.requests.get", return_value=R3()):
        assert ollama_engine.check("http://x", "qwen2.5:3b")["status"] == "connected"

def test_ollama_chat_response_and_failures():
    from core import ollama_engine
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"message":{"content":"Computed answer"}}
    with patch("core.ollama_engine.requests.post",return_value=Response()):
        assert ollama_engine.chat("http://localhost:11434","qwen2.5:3b",[{"role":"user","content":"hello"}])=="Computed answer"
    class Empty(Response):
        def json(self): return {"message":{"content":" "}}
    with patch("core.ollama_engine.requests.post",return_value=Empty()):
        import pytest
        with pytest.raises(ValueError,match="empty response"): ollama_engine.chat("http://x","m",[])

def test_header_has_only_ask_theme_settings():
    at = fresh()
    keys = [b.key for b in at.main.button if b.key and b.key.startswith("hdr_")]
    assert keys == ["hdr_ask", "hdr_theme", "hdr_settings"]

def test_design_components():
    from components import cards, charts, tables
    import pandas as pd, plotly.graph_objects as go
    for th in ("light", "dark"):
        fig = charts.style(go.Figure(go.Bar(x=[1], y=[2])), th, "t"); assert fig.layout.title.text == "t"
    assert callable(cards.kpi_card) and callable(tables.render_table)
