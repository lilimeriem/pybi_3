"""Theme state + CSS injection. Theme persists in st.session_state for the session."""
from pathlib import Path
import streamlit as st
from config import THEMES
from core import storage

CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"

def get_theme() -> str:
    return st.session_state.setdefault("theme", "light")

def toggle_theme():
    st.session_state["theme"] = "dark" if get_theme() == "light" else "light"
    storage.set_preference("theme", st.session_state["theme"])

def build_css(theme: str) -> str:
    css = CSS_PATH.read_text(encoding="utf-8")
    for key, val in THEMES[theme].items():
        css = css.replace("{" + key + "}", val)
    return css

def inject():
    st.markdown(f"<style>{build_css(get_theme())}</style>", unsafe_allow_html=True)
