import streamlit as st
from config import DEFAULT_MODEL, DEFAULT_OLLAMA_URL
from components import theme
from core import ollama_engine
from core import storage

def render():
    t_app, t_ai, t_ml, t_viz, t_reports, t_storage = st.tabs(["Appearance", "Ollama", "Machine Learning", "Visualization", "Reports", "Storage"])
    with t_app:
        choice = st.radio("Theme", ["light", "dark"], index=0 if theme.get_theme() == "light" else 1, horizontal=True)
        if choice != theme.get_theme():
            st.session_state["theme"] = choice; storage.set_preference("theme", choice); st.rerun()
    with t_ai:
        url = st.text_input("Ollama base URL", st.session_state["ollama_url"],
            help="Ollama's default is http://localhost:11434. Port 8501 is Streamlit's default, not Ollama's.")
        model = st.text_input("Model", st.session_state["ollama_model"])
        st.session_state["ollama_url"], st.session_state["ollama_model"] = url.strip(), model.strip()
        if url.strip() != storage.get_preferences().get("ollama_url", DEFAULT_OLLAMA_URL): storage.set_preference("ollama_url", url.strip())
        if model.strip() != storage.get_preferences().get("ollama_model", DEFAULT_MODEL): storage.set_preference("ollama_model", model.strip())
        if st.button("Test connection", icon=":material/network_check:"):
            r = ollama_engine.check(st.session_state["ollama_url"], st.session_state["ollama_model"])
            (st.success if r["status"] == "connected" else st.warning)(r["message"])
        if st.button("Check both 11434 and 8501"):
            for url, r in ollama_engine.probe_candidates(st.session_state["ollama_model"]).items():
                st.write(f"`{url}` → **{r['status']}** — {r['message']}")
        if st.button("Reset to defaults"):
            st.session_state["ollama_url"], st.session_state["ollama_model"] = DEFAULT_OLLAMA_URL, DEFAULT_MODEL
            storage.set_preference("ollama_url", DEFAULT_OLLAMA_URL); storage.set_preference("ollama_model", DEFAULT_MODEL)
            st.rerun()
    with t_ml:
        prefs = storage.get_preferences({"ml_test_size": .2, "ml_seed": 42, "ml_cv": 0})
        size = st.slider("Default test share", .1, .5, float(prefs["ml_test_size"]), .05, key="settings_ml_test_size")
        seed = st.number_input("Default random seed", min_value=0, value=int(prefs["ml_seed"]), key="settings_ml_seed")
        folds = st.selectbox("Default cross-validation", [0,3,5], index=[0,3,5].index(int(prefs["ml_cv"])), format_func=lambda v: "Off" if v==0 else f"{v}-fold", key="settings_ml_cv")
        if st.button("Save machine learning defaults", key="save_ml_defaults"):
            for k,v in (("ml_test_size",size),("ml_seed",int(seed)),("ml_cv",folds)): storage.set_preference(k,v)
            st.success("Machine learning defaults saved.")
    with t_viz:
        prefs = storage.get_preferences({"viz_sample_limit":50000,"viz_palette":"PyBI"})
        limit=st.number_input("Maximum chart rendering rows",min_value=1000,max_value=250000,step=1000,value=int(prefs["viz_sample_limit"]),key="settings_viz_sample")
        palette=st.selectbox("Chart palette",["PyBI","Colorblind-safe","Plotly"],index=["PyBI","Colorblind-safe","Plotly"].index(prefs["viz_palette"]),key="settings_viz_palette")
        if st.button("Save visualization defaults",key="save_viz_defaults"):
            storage.set_preference("viz_sample_limit",int(limit)); storage.set_preference("viz_palette",palette); st.session_state["viz_palette"]=palette; st.success("Visualization defaults saved."); st.rerun()
    with t_reports:
        prefs=storage.get_preferences({"report_theme":"light","report_template":"General analysis"})
        rtheme=st.selectbox("Default report theme",["light","dark"],index=["light","dark"].index(prefs["report_theme"]),key="settings_report_theme")
        template=st.selectbox("Default report template",["General analysis","Data quality","Statistical analysis","Machine learning","Business intelligence"],index=["General analysis","Data quality","Statistical analysis","Machine learning","Business intelligence"].index(prefs["report_template"]),key="settings_report_template")
        if st.button("Save report defaults",key="save_report_defaults"):
            storage.set_preference("report_theme",rtheme); storage.set_preference("report_template",template); st.success("Report defaults saved.")
    with t_storage:
        st.caption(f"Local settings and saved projects: {storage.database_path()}")
        st.caption("Uploaded raw datasets are kept in memory and are not written to this storage database.")
        kinds=("dashboard","scenario","conversation","report","model")
        st.write("Saved projects", {kind:len(storage.list_objects(kind)) for kind in kinds})
        st.caption("Operation audit records are stored by dataset fingerprint; raw datasets are not stored or replayed.")
        kind=st.selectbox("Manage saved item",kinds,key="storage_manage_kind")
        items=storage.list_objects(kind); item_name=st.selectbox("Saved item",[o["name"] for o in items],key="storage_manage_item") if items else None
        if item_name:
            new_name=st.text_input("Rename to",item_name,key="storage_rename_value")
            c1,c2=st.columns(2)
            if c1.button("Rename",key="storage_rename",disabled=not new_name.strip() or new_name.strip()==item_name):
                try: storage.rename_object(kind,item_name,new_name); st.success("Saved item renamed."); st.rerun()
                except (KeyError,ValueError) as exc: st.error(str(exc))
            confirm=st.checkbox("I understand this permanently deletes the selected saved item",key="storage_confirm_delete")
            if c2.button("Delete saved item",key="storage_delete",disabled=not confirm):
                obj=storage.get_object(kind,item_name); storage.delete_object(kind,item_name)
                if kind=="model" and obj:
                    artifact=obj["payload"].get("artifact",""); folder=(storage.database_path().parent/"models").resolve(); path=(folder/artifact).resolve()
                    if path.parent==folder and path.is_file(): path.unlink()
                st.success("Saved item deleted."); st.rerun()
        if st.button("Clear this session's calculation cache",key="clear_cache"):
            st.session_state.pop("_memo",None); st.success("Session calculation cache cleared.")
