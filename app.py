import time
import streamlit as st

from agents import (
    build_search_agent,
    build_reader_agent,
    writer_chain,
    critic_chain,
)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Multi-Agent Research System",
    page_icon="🔎",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "result" not in st.session_state:
    st.session_state.result = None
if "history" not in st.session_state:
    st.session_state.history = []  # list of {"topic": str, "result": dict}
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""


def set_topic(t: str):
    st.session_state.topic_input = t


# ---------------------------------------------------------------------------
# Pipeline (same logic as pipeline.py, but reports progress to the UI)
# ---------------------------------------------------------------------------
def run_pipeline_with_ui(topic: str) -> dict:
    state = {}
    timings = {}

    with st.status("Running research pipeline...", expanded=True) as status:
        # Step 1 - Search agent
        st.write("🔎 **Step 1** – Search agent is finding information...")
        t0 = time.time()
        search_agent = build_search_agent()
        search_result = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
        })
        state["search_results"] = search_result["messages"][-1].content
        timings["Search"] = time.time() - t0
        st.write(f"✅ Search complete ({timings['Search']:.1f}s)")

        # Step 2 - Reader agent
        st.write("📄 **Step 2** – Reader agent is scraping the top resource...")
        t0 = time.time()
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke({
            "messages": [("user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{state['search_results'][:800]}"
            )]
        })
        state["scraped_content"] = reader_result["messages"][-1].content
        timings["Reader"] = time.time() - t0
        st.write(f"✅ Scraping complete ({timings['Reader']:.1f}s)")

        # Step 3 - Writer chain
        st.write("✍️ **Step 3** – Writer is drafting the report...")
        t0 = time.time()
        research_combined = (
            f"SEARCH RESULTS : \n {state['search_results']} \n\n"
            f"DETAILED SCRAPED CONTENT : \n {state['scraped_content']}"
        )
        state["report"] = writer_chain.invoke({
            "topic": topic,
            "research": research_combined,
        })
        timings["Writer"] = time.time() - t0
        st.write(f"✅ Report drafted ({timings['Writer']:.1f}s)")

        # Step 4 - Critic chain
        st.write("🧐 **Step 4** – Critic is reviewing the report...")
        t0 = time.time()
        state["feedback"] = critic_chain.invoke({"report": state["report"]})
        timings["Critic"] = time.time() - t0
        st.write(f"✅ Review complete ({timings['Critic']:.1f}s)")

        status.update(
            label=f"Pipeline complete in {sum(timings.values()):.1f}s",
            state="complete",
            expanded=False,
        )

    state["timings"] = timings
    return state


def as_text(value) -> str:
    """Chain outputs can be str or a message object; normalise to text."""
    return value if isinstance(value, str) else getattr(value, "content", str(value))


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔎 Research System")
    st.caption("A multi-agent pipeline built with LangChain")

    st.markdown("### How it works")
    st.markdown(
        "1. **Search agent** finds recent sources\n"
        "2. **Reader agent** scrapes the best one\n"
        "3. **Writer** drafts a report\n"
        "4. **Critic** reviews the report"
    )

    st.markdown("### Try an example")
    for ex in [
        "Latest advances in quantum computing",
        "Impact of AI on healthcare",
        "Future of renewable energy in India",
    ]:
        st.button(ex, on_click=set_topic, args=(ex,), use_container_width=True)

    if st.session_state.history:
        st.markdown("### History")
        for i, item in enumerate(reversed(st.session_state.history)):
            if st.button(f"📝 {item['topic'][:40]}", key=f"hist_{i}", use_container_width=True):
                st.session_state.result = item
                st.rerun()

# ---------------------------------------------------------------------------
# Main area
# ---------------------------------------------------------------------------
st.title("Multi-Agent Research System")
st.write("Enter a topic and let the agents search, read, write and critique a research report for you.")

col_input, col_btn = st.columns([5, 1], vertical_alignment="bottom")
with col_input:
    topic = st.text_input(
        "Research topic",
        key="topic_input",
        placeholder="e.g. Impact of AI on healthcare",
    )
with col_btn:
    run_clicked = st.button("Run", type="primary", use_container_width=True)

if run_clicked:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        try:
            result = run_pipeline_with_ui(topic.strip())
            entry = {"topic": topic.strip(), "result": result}
            st.session_state.result = entry
            st.session_state.history.append(entry)
        except Exception as e:
            st.error(f"Something went wrong while running the pipeline: {e}")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
entry = st.session_state.result
if entry:
    res = entry["result"]
    st.divider()
    st.subheader(f"Results: {entry['topic']}")

    tab_report, tab_feedback, tab_search, tab_scraped = st.tabs(
        ["📘 Final Report", "🧐 Critic Feedback", "🔎 Search Results", "📄 Scraped Content"]
    )

    report_text = as_text(res["report"])
    feedback_text = as_text(res["feedback"])

    with tab_report:
        st.markdown(report_text)

    with tab_feedback:
        st.markdown(feedback_text)

    with tab_search:
        st.markdown(as_text(res["search_results"]))

    with tab_scraped:
        st.markdown(as_text(res["scraped_content"]))

    # Download
    full_doc = (
        f"# Research Report: {entry['topic']}\n\n{report_text}\n\n"
        f"---\n\n## Critic Feedback\n\n{feedback_text}\n"
    )
    st.download_button(
        "⬇️ Download report (.md)",
        data=full_doc,
        file_name="research_report.md",
        mime="text/markdown",
    )

    if res.get("timings"):
        with st.expander("Timing"):
            cols = st.columns(len(res["timings"]))
            for c, (name, secs) in zip(cols, res["timings"].items()):
                c.metric(name, f"{secs:.1f}s")
