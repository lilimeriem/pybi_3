"""Page heading and application-wide quick actions."""
import streamlit as st
from config import NAV_ITEMS, PAGE_DESC, APP_NAME
from components import theme, state


def _label(page: str) -> str:
    return next(label for key, label, *_ in NAV_ITEMS if key == page)


def render(page: str):
    notice = state.take_dataset_change_notice()
    if notice:
        st.toast(notice, icon=":material/swap_horiz:")
    left, right = st.columns([7, 3], vertical_alignment="top")
    with left:
        dataset, shape = st.session_state.get("dataset_name"), st.session_state.get("dataset_shape")
        if dataset:
            badge = f'<span class="pybi-badge">{shape[0]} × {shape[1]}</span>' if shape else ""
            info = f'<span class="pybi-dataset"><span class="dot"></span>{dataset}{badge}</span>'
        else:
            info = '<span class="pybi-dataset"><span class="dot off"></span>No dataset loaded</span>'
        st.markdown(f'<div class="pybi-crumb">{APP_NAME} / {_label(page)}</div>'
                    f'<div class="pybi-title">{_label(page)}</div>'
                    f'<p class="pybi-desc">{PAGE_DESC[page]}</p>{info}', unsafe_allow_html=True)
    with right:
        _, ask_col, theme_col, settings_col = st.columns([2, 1, 1, 1], vertical_alignment="center")
        if ask_col.button("", icon=":material/auto_awesome:", key="hdr_ask", help="Ask PyBI", width="stretch"):
            st.session_state["page"] = "ask"
            st.rerun()
        dark = theme.get_theme() == "dark"
        if theme_col.button("", icon=":material/light_mode:" if dark else ":material/dark_mode:", key="hdr_theme",
                            help="Switch to light mode" if dark else "Switch to dark mode", width="stretch"):
            theme.toggle_theme()
            st.rerun()
        if settings_col.button("", icon=":material/settings:", key="hdr_settings", help="Settings", width="stretch"):
            st.session_state["page"] = "settings"
            st.rerun()
