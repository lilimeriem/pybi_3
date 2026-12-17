"""Practical Help Center for PyBI Studio V4."""
import streamlit as st
from modules.help_content import HELP_SECTIONS, QUICK_WORKFLOW


def _open_page(page: str) -> None:
    st.session_state["page"] = page
    st.rerun()


def _matches(item: dict, query: str) -> bool:
    if not query:
        return True
    searchable = " ".join([
        item.get("title", ""), item.get("summary", ""), item.get("when", ""),
        " ".join(item.get("steps", [])), " ".join(item.get("tips", [])),
    ])
    return query in searchable.casefold()


def _render_item(item: dict, expanded: bool = False) -> None:
    with st.expander(item["title"], expanded=expanded):
        st.markdown(item.get("summary", ""))
        if item.get("when"):
            st.caption("When to use this: " + item["when"])
        st.markdown("**Step-by-step**")
        for index, step in enumerate(item.get("steps", []), start=1):
            st.markdown(f"{index}. {step}")
        tips = item.get("tips", [])
        if tips:
            st.markdown("**Good to know**")
            for tip in tips:
                st.markdown(f"- {tip}")
        st.button(
            f"Open {item['page'].replace('_', ' ').title()}",
            key=f"help_open_{item['key']}",
            type="secondary",
            on_click=_open_page,
            args=(item["page"],),
        )


def render():
    st.markdown("## PyBI Studio Help Center")
    st.write(
        "A practical guide to working with your datasets, preparing data, "
        "building analyses, using AI tools and producing reports. Start with "
        "the recommended workflow or search for the task you need."
    )

    st.markdown("### The recommended workflow")
    cols = st.columns(3)
    for i, (number, title, page, description) in enumerate(QUICK_WORKFLOW):
        with cols[i % 3]:
            st.markdown(f"**{number}. {title}**")
            st.caption(description)
            st.button(
                f"Go to {title}", key=f"help_workflow_{page}",
                on_click=_open_page, args=(page,), use_container_width=True,
            )

    st.info(
        "Important: when you load a different dataset, treat it as a new analysis. "
        "Recheck its columns and quality, repeat the required cleaning, and review "
        "charts, model settings, scenarios and reports before reusing saved work.",
        icon=":material/swap_horiz:",
    )

    st.markdown("### Find an answer")
    query = st.text_input(
        "Search the Help Center", key="help_search_v2",
        placeholder="Try: change dataset, missing values, filters, model target, PDF, Ollama...",
    ).strip().casefold()
    categories = ["All topics"] + [section["category"] for section in HELP_SECTIONS]
    selected_category = st.selectbox("Topic", categories, key="help_category_v2")

    visible_count = 0
    for section in HELP_SECTIONS:
        if selected_category != "All topics" and section["category"] != selected_category:
            continue
        entries = [item for item in section["items"] if _matches(item, query)]
        if not entries:
            continue
        visible_count += len(entries)
        st.markdown(f"### {section['title']}")
        for item in entries:
            _render_item(item, expanded=bool(query))

    if visible_count == 0:
        st.warning("No matching guide was found. Try a shorter or different keyword, or choose All topics.")

    st.divider()
    st.markdown("### Before you finish your work")
    st.markdown(
        "- [ ] Confirm that the correct dataset is active.\n"
        "- [ ] Check data quality and verify important cleaning changes.\n"
        "- [ ] Confirm chart filters, labels, units and aggregations.\n"
        "- [ ] Review model metrics and note important limitations.\n"
        "- [ ] Check AI-generated statements against the actual data.\n"
        "- [ ] Review the complete report preview and regenerate exports after your final edits."
    )
