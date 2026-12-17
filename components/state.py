"""Streamlit glue for the dataset workspace."""
import streamlit as st
from core.data_manager import Workspace
from components import cards, theme, charts

_SESSION_GLOBALS = {
    "ws", "page", "theme", "ollama_url", "ollama_model", "viz_palette", "_pybi_preferences_loaded",
    "dataset_name", "dataset_shape", "_pybi_seen_dataset_id", "_pybi_dataset_change_notice",
}

def get_ws() -> Workspace:
    return st.session_state.setdefault("ws", Workspace())

def sync():
    ws = get_ws()
    seen = st.session_state.get("_pybi_seen_dataset_id")
    if ws.loaded and ws.dataset_id != seen:
        if seen is not None:
            st.session_state["_pybi_dataset_change_notice"] = f"Dataset changed to {ws.name}. Previous dataset-specific selections, previews, and results were cleared."
        # Clear all app/widget state except the workspace and session-wide preferences.
        # This is deliberately deny-by-default so newly added feature state cannot leak
        # across datasets merely because it was omitted from a cleanup list.
        for key in list(st.session_state.keys()):
            if key not in _SESSION_GLOBALS:
                del st.session_state[key]
        st.session_state["_pybi_seen_dataset_id"] = ws.dataset_id
    st.session_state["dataset_name"] = ws.name if ws.loaded else None
    st.session_state["dataset_shape"] = ws.df.shape if ws.loaded else None

def take_dataset_change_notice():
    return st.session_state.pop("_pybi_dataset_change_notice", None)

def dataset_state(feature: str) -> dict:
    """Return a session-only state bucket tied to the active dataset identity."""
    ws = get_ws()
    if not ws.loaded: return {}
    root = st.session_state.setdefault("_pybi_dataset_state", {})
    entry = root.get(feature)
    if not isinstance(entry, dict) or entry.get("dataset_id") != ws.dataset_id:
        entry = {"dataset_id": ws.dataset_id, "version": ws.version, "values": {}}
        root[feature] = entry
    return entry["values"]

def widget_key(feature: str, name: str, *, versioned: bool = False) -> str:
    """Create a collision-free widget key bound to the active dataset (and optionally version)."""
    ws = get_ws()
    if not ws.loaded: return f"pybi:{feature}:{name}:empty"
    suffix = f":{ws.version}" if versioned else ""
    return f"pybi:{ws.dataset_id}:{feature}:{name}{suffix}"

def memo(key, fn):
    """Cache an expensive read-only computation for the current dataset version."""
    ws, c = get_ws(), st.session_state.setdefault("_memo", {})
    context = (ws.dataset_id, ws.version)
    for k in [k for k in c if k[:2] != context]: del c[k]
    k = (*context, key)
    if k not in c: c[k] = fn()
    return c[k]

def go(page):
    st.session_state["page"] = page

def require():
    """Return the workspace, or show an empty state and return None."""
    ws = get_ws()
    if ws.loaded: return ws
    cards.card("No dataset loaded", "Upload your own CSV or Excel file to use this page.")
    st.button("Import dataset", icon=":material/upload_file:", type="primary", on_click=go, args=("import",))
    return None

def plot(fig, title=None, *, key=None):
    kwargs={"key":key} if key else {}
    st.plotly_chart(charts.style(fig, theme.get_theme(), title, st.session_state.get("viz_palette", "PyBI")), width="stretch", theme=None, **kwargs)
