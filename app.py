import streamlit as st
from config import APP_NAME, DEFAULT_MODEL, DEFAULT_OLLAMA_URL
from components import theme, sidebar, header
from components import state
from core import storage
from modules import settings, help as help_page, placeholder, overview, import_data, explorer, quality, cleaning_transformation, visualization, ml, whatif, reports, ask

st.set_page_config(page_title=APP_NAME, page_icon="📊", layout="wide")

def init_state():
    if not st.session_state.get("_pybi_preferences_loaded"):
        prefs = storage.get_preferences({"theme": "light", "ollama_url": DEFAULT_OLLAMA_URL, "ollama_model": DEFAULT_MODEL, "viz_palette":"PyBI"})
        st.session_state.setdefault("theme", prefs.get("theme", "light"))
        st.session_state.setdefault("ollama_url", prefs.get("ollama_url", DEFAULT_OLLAMA_URL))
        st.session_state.setdefault("ollama_model", prefs.get("ollama_model", DEFAULT_MODEL))
        st.session_state.setdefault("viz_palette",prefs.get("viz_palette","PyBI"))
        st.session_state["_pybi_preferences_loaded"] = True
    st.session_state.setdefault("dataset_name", None)

init_state()
theme.inject()
state.sync()
sidebar.render()
page = sidebar.current_page()
header.render(page)

if page == "settings":
    settings.render()
elif page == "help":
    help_page.render()
else:
    {"overview": overview.render, "import": import_data.render, "explorer": explorer.render, "quality": quality.render,
     "cleaning": cleaning_transformation.render, "visualization": visualization.render, "ml": ml.render,
     "whatif": whatif.render, "ask": ask.render, "reports": reports.render}.get(page, lambda: placeholder.render(page))()
