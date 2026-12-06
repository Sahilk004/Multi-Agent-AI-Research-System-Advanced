import os
from pathlib import Path

from langchain_core.callbacks import get_usage_metadata_callback
import streamlit as st

from config import MAX_QUERY_CHARS
from document_research import render_document_research, workspace_worker
from evaluation.metrics import load_pricing, usage_metrics
from evaluation_dashboard import render_evaluation_dashboard
from pipeline import run_research_pipeline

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
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🔎 Research System")
    view = st.segmented_control("View", ["Research", "Evaluation"], default="Research", required=True)

if view == "Evaluation":
    render_evaluation_dashboard()
    st.stop()

with st.sidebar:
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
mode = st.radio("Research mode", ["Auto", "Web", "Academic", "Documents", "Hybrid"], horizontal=True)
if mode == "Documents":
    render_document_research()
    st.divider()
if mode in {"Auto", "Web", "Academic", "Hybrid"}:
    st.caption("Public research can send your question or subqueries to Tavily and OpenAlex.")
elif mode == "Documents":
    st.caption("Reports in Documents mode use only your indexed files. OpenAI processes excerpts for coverage, drafting, and fact verification.")

col_input, col_btn = st.columns([5, 1], vertical_alignment="bottom")
with col_input:
    topic = st.text_input(
        "Research topic",
        key="topic_input",
        placeholder="e.g. Impact of AI on healthcare",
        max_chars=MAX_QUERY_CHARS,
    )
with col_btn:
    run_clicked = st.button("Run", type="primary", use_container_width=True)

if run_clicked:
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        try:
            documents = st.session_state.get("rag_documents", {})
            worker = workspace_worker() if documents and mode in {"Auto", "Documents", "Hybrid"} else None
            with st.status("Running research", expanded=True) as status:
                try:
                    with get_usage_metadata_callback() as usage:
                        result = run_research_pipeline(topic, mode=mode, document_worker=worker, progress=st.text)
                except Exception:
                    status.update(label="Research could not complete", state="error")
                    raise
                status.update(label=f"Research finished after {result['research_round']} rounds", state="complete", expanded=False)
            pricing_path = os.getenv("RESEARCH_PRICING_FILE")
            try:
                pricing = load_pricing(Path(pricing_path) if pricing_path else None)
            except (OSError, AttributeError, KeyError, TypeError, ValueError):
                pricing = {}
                st.warning("The configured pricing file could not be read. Cost is unavailable.")
            entry = {
                "topic": topic.strip(), "result": result,
                "usage": usage_metrics(dict(usage.usage_metadata), pricing),
            }
            st.session_state.result = entry
            st.session_state.history.append(entry)
        except ValueError as error:
            st.error(str(error))
        except Exception:
            st.error("Something went wrong while running the pipeline. Check the configured API access and try again.")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
entry = st.session_state.result
if entry:
    res = entry["result"]
    st.divider()
    st.subheader(entry["topic"])
    if "usage" in entry:
        usage = entry["usage"]
        tokens, cost = usage["chat_tokens"], usage["estimated_chat_cost_usd"]
        token_column, cost_column = st.columns(2)
        token_column.metric("Reported chat tokens", "Unavailable" if tokens is None else f"{tokens:,}")
        cost_column.metric("Estimated chat cost", "Unavailable" if cost is None else f"${cost:.6f}")
        st.caption("Usage and cost cover reported research chat calls. Search and embedding charges are excluded.")

    tab_report, tab_feedback, tab_evidence, tab_verify = st.tabs(
        ["Final Report", "Critic Feedback", "Collected Evidence", "Fact Verification"]
    )

    report_text = res["report"]
    feedback_text = res["feedback"]

    with tab_report:
        st.markdown(report_text)

    with tab_feedback:
        if res.get("quality_warning"):
            st.warning(res["quality_warning"])
        if "revision_count" in res:
            score = res.get("quality_score")
            score_label = f" · Critic score {score:g}/10" if score is not None else ""
            st.caption(f"{res['revision_count']} revision attempts{score_label}")
        st.markdown(feedback_text)

    with tab_evidence:
        evidence = res.get("evidence")
        if evidence is None:
            # Accept entries created before the supervisor was added.
            st.text(res.get("search_results", ""))
            st.text(res.get("scraped_content", ""))
        else:
            st.caption(f"{len(evidence.citations)} sources · {res['research_round']} research rounds")
            for decision in res["decisions"]:
                st.text(decision)
            if res.get("task_timings"):
                st.dataframe(res["task_timings"], hide_index=True, column_config={
                    "seconds": st.column_config.NumberColumn("Seconds", format="%.2f"),
                })
            else:
                for task in res["attempted"]:
                    st.text(f"{task.worker} · {task.query}")
            for note in evidence.notes:
                st.info(note)
            source_labels = {
                "page excerpt": "Web", "search snippet": "Web",
                "abstract": "Academic", "metadata": "Academic", "document excerpt": "Documents",
            }
            sources = {
                source_labels[finding.kind]
                for citation in evidence.citations for finding in citation.findings
            }
            source = "All sources"
            if len(sources) > 1:
                source = st.selectbox("Evidence source", ["All sources", *sorted(sources)])
            for citation in evidence.citations:
                for finding in citation.findings:
                    if source != "All sources" and source_labels[finding.kind] != source:
                        continue
                    page = f", page {finding.page}" if finding.page else ""
                    st.text(f"[{citation.id}] {finding.title}{page} · {finding.kind}")
                    if finding.url:
                        st.text(finding.url)
                    if finding.excerpt:
                        st.text(finding.excerpt)

    with tab_verify:
        verification = res.get("verification")
        if verification is None:
            st.info("This report has no verification results.")
        else:
            columns = st.columns(4)
            for column, (status, count) in zip(columns, verification.counts().items(), strict=True):
                column.metric(status, count)
            if verification.note:
                st.info(verification.note)
            for claim in verification.claims:
                with st.expander(f"{claim.status} · {claim.claim}"):
                    citations = " ".join(f"[{citation_id}]" for citation_id in claim.citation_ids)
                    st.text(f"Citations: {citations}" if citations else "No inline citation")
                    st.text(claim.explanation)
                    for quote in claim.supporting_evidence:
                        page = f", page {quote.page}" if quote.page is not None else ""
                        st.text(f"[{quote.citation_id}] {quote.title}{page}")
                        st.text(quote.quote)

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
