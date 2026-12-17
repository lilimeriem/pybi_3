import streamlit as st
from config import NAV_ITEMS, NAV_GROUPS

_BY_KEY = {k: (label, icon) for k, label, icon, _ in NAV_ITEMS}

def current_page() -> str:
    return st.session_state.setdefault("page", "overview")

def render():
    with st.sidebar:
        st.markdown('<div class="pybi-logo"><div class="mark">PY</div><div><div class="name">PyBI Studio</div>'
                    '<div class="sub">Analytics Workspace</div></div></div>', unsafe_allow_html=True)
        active = current_page()
        for group, keys in NAV_GROUPS:
            st.markdown(f'<div class="pybi-group">{group}</div>', unsafe_allow_html=True)
            for key in keys:
                label, icon = _BY_KEY[key]
                if st.button(label, key=f"nav_{key}", icon=f":material/{icon}:",
                             type="primary" if key == active else "secondary", width="stretch"):
                    st.session_state["page"] = key
                    st.rerun()
