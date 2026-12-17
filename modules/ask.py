"""Persistent Ask PyBI workspace with deterministic evidence and optional local AI."""
import streamlit as st

from components import state
from core import ask_engine, ollama_engine, storage

SUGGESTIONS = [
    "What are the most important findings in my dataset?",
    "Which columns contain missing values?",
    "What are the strongest correlations?",
    "Explain the distribution of my numerical features.",
    "Identify potential data quality problems.",
    "What cleaning operations do you recommend?",
    "Summarize the dataset.",
    "Which variables could be useful for prediction?",
]


def _answer(ws, bucket, prompt, status):
    bucket.setdefault("messages", []).append({"role": "user", "content": prompt})
    try:
        evidence = ask_engine.analyze(ws.df, prompt) if ws.loaded else {
            "kind": "general", "message": "No active dataset is loaded.", "evidence": {}}
        if status["status"] == "connected":
            system = ("You are Ask PyBI, a local analytics assistant. Use only supplied computed evidence for data claims. "
                      "Do not invent calculations or claim correlation proves causation. Say when evidence is insufficient.")
            context = [] if bucket.get("dataset_warning") else [
                {"role": m["role"], "content": m["content"]} for m in bucket["messages"][-7:-1]]
            messages = [{"role": "system", "content": system}, *context,
                        {"role": "user", "content": f"Question: {prompt}\nComputed evidence: {ask_engine.evidence_json(evidence)}"}]
            answer = ollama_engine.chat(st.session_state.get("ollama_url"),
                                        st.session_state.get("ollama_model"), messages)
        else:
            answer = (f"Local AI is unavailable ({status['status'].replace('_', ' ')}). "
                      f"{status['message']}\n\nComputed result:\n```json\n{ask_engine.evidence_json(evidence)}\n```")
        bucket["messages"].append({"role": "assistant", "content": answer, "evidence": evidence})
    except (ValueError, TypeError, KeyError) as exc:
        bucket["messages"].append({"role": "assistant", "content": f"I couldn't complete that request: {exc}"})


def render():
    ws = state.get_ws()
    bucket = state.dataset_state("ask_pybi") if ws.loaded else st.session_state.setdefault("_ask_general", {})
    bucket.setdefault("messages", [])
    if ws.loaded and bucket.get("workspace_version") != ws.version:
        if bucket["messages"]:
            bucket["version_notice"] = "The working dataset changed. Previous messages stay visible, and are excluded from new AI context."
        bucket["workspace_version"] = ws.version
    st.markdown("Ask questions about your data. Answers use computed evidence; optional explanations run through your configured local Ollama service.")
    if ws.loaded:
        st.markdown(f"**Dataset context:** {ws.name} · {len(ws.df):,} rows × {ws.df.shape[1]} columns")
    else:
        st.info("Upload a dataset to ask dataset-specific questions.")

    status = ollama_engine.check(st.session_state.get("ollama_url"), st.session_state.get("ollama_model"), timeout=1.5)
    if status["status"] == "connected": st.success(status["message"])
    else: st.warning(f"Local AI: {status['message']} Deterministic dataset analysis remains available.")
    if bucket.get("version_notice"): st.caption(bucket.pop("version_notice"))
    if bucket.get("dataset_warning"): st.info(bucket["dataset_warning"])

    with st.expander("Suggested questions", expanded=not bucket["messages"]):
        for start in range(0, len(SUGGESTIONS), 2):
            cols = st.columns(2)
            for col, question in zip(cols, SUGGESTIONS[start:start + 2]):
                if col.button(question, key=state.widget_key("ask", f"suggest_{SUGGESTIONS.index(question)}")):
                    st.session_state["ask_input"] = question
                    st.rerun()

    left, right = st.columns([4, 1])
    if left.button("New conversation", key=state.widget_key("ask", "new")):
        bucket.clear(); bucket["messages"] = []; st.rerun()
    if right.button("Clear history", key=state.widget_key("ask", "clear"), disabled=not bucket["messages"]):
        bucket["messages"] = []; bucket.pop("saved_name", None); st.rerun()

    for message in bucket["messages"]:
        with st.chat_message(message.get("role", "assistant")):
            st.markdown(message.get("content", ""))
            if message.get("evidence"):
                with st.expander("Computed evidence"):
                    st.json(message["evidence"])
    with st.form("ask_message_form", clear_on_submit=True):
        prompt = st.text_area("Your question", key="ask_input", height=90,
                              placeholder="Ask about findings, missing values, correlations, or distributions…")
        send = st.form_submit_button("Send question", type="primary", disabled=not bool(prompt.strip()))
    if send:
        _answer(ws, bucket, prompt.strip(), status)
        st.rerun()

    if bucket["messages"]:
        saved = storage.list_objects("conversation")
        choices = [""] + [item["name"] for item in saved]
        a, b, c = st.columns([2, 2, 1])
        choice = a.selectbox("Saved conversation", choices, key=state.widget_key("ask", "saved_pick"))
        if b.button("Load", key=state.widget_key("ask", "load"), disabled=not choice):
            record = storage.get_object("conversation", choice)
            if record:
                bucket["messages"] = record["payload"].get("messages", [])
                bucket["saved_name"] = choice
                bucket["dataset_warning"] = ("This conversation belongs to another dataset or version; its old context will not be sent to AI."
                    if ws.loaded and (record["fingerprint"] != ws.content_fingerprint or
                                      record["payload"].get("workspace_version") not in (None, ws.version)) else "")
                st.rerun()
        name = c.text_input("Save as", bucket.get("saved_name", ""), key=state.widget_key("ask", "save_name"))
        if c.button("Save", key=state.widget_key("ask", "save"), disabled=not name.strip()):
            try:
                storage.save_object("conversation", name.strip(), {"messages": bucket["messages"],
                    "workspace_version": ws.version if ws.loaded else None}, ws.content_fingerprint if ws.loaded else None)
                bucket["saved_name"] = name.strip(); st.success("Conversation saved.")
            except (ValueError, FileExistsError) as exc: st.error(f"Could not save conversation: {exc}")
