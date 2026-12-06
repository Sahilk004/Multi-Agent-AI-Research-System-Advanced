"""Render benchmark comparisons from saved result files."""

import json
import math
from pathlib import Path

import streamlit as st

from evaluation.benchmark import FIELDS, aggregate_metrics, comparable_metrics

RESULTS_DIR = Path(__file__).resolve().parent / "evaluation" / "results"
SYSTEM_LABELS = {"baseline": "Original", "supervised": "Supervised"}
METRICS = [
    ("faithfulness", "Faithfulness", ".3f"),
    ("answer_relevancy", "Answer relevancy", ".3f"),
    ("context_precision", "Context precision", ".3f"),
    ("context_recall", "Context recall", ".3f"),
    ("citation_accuracy", "Citation accuracy", ".1%"),
    ("citation_coverage", "Citation coverage", ".1%"),
    ("task_success", "Task success", ".1%"),
    ("latency_seconds", "Latency (s)", ".2f"),
    ("chat_tokens", "Reported chat tokens", ",.0f"),
    ("estimated_chat_cost_usd", "Estimated chat cost (USD)", ".6f"),
]


def load_result(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("rows"), list):
        raise ValueError("Benchmark data must contain result rows.")
    seen = set()
    for row in data["rows"]:
        if not isinstance(row, dict) or not isinstance(row.get("case_id"), str):
            raise ValueError("Invalid benchmark row.")
        if (
            row.get("system") not in SYSTEM_LABELS
            or row.get("scope") not in {"web", "documents"}
            or row.get("status") not in {"ok", "error", "unsupported"}
        ):
            raise ValueError("Invalid system, scope, or status.")
        key = (row["scope"], row["case_id"], row["system"])
        if key in seen:
            raise ValueError("Duplicate case and system.")
        seen.add(key)
        if row.get("notes") is not None and not isinstance(row["notes"], list):
            raise ValueError("Invalid result notes.")
        for field in FIELDS:
            value = row.get(field)
            if value is not None and (not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError("Invalid metric value.")
    return data, raw


def display_value(value: float | None, style: str) -> str:
    return "Unavailable" if value is None else format(value, style)


def render_web_comparison(rows: list[dict]) -> None:
    st.subheader("Paired web questions")
    metrics = comparable_metrics(rows)
    paired_cases = {row["case_id"] for row in rows if row["system"] == "baseline"} & {
        row["case_id"] for row in rows if row["system"] == "supervised"
    }
    count = len(paired_cases)
    st.caption(f"{count} matched web {'question' if count == 1 else 'questions'}. "
               "Each metric uses the pairs with values for both systems.")
    if not count:
        st.info("No paired web results are available in this run.")
        return

    chart_data = [
        {"Metric": title, "System": label, "Score": metrics[key][system]}
        for key, title, _ in METRICS[:4] if metrics[key]["count"]
        for system, label in SYSTEM_LABELS.items()
    ]
    if chart_data:
        st.bar_chart(
            chart_data, x="Metric", y="Score", color="System", stack=False, height=250,
            alt="RAGAS scores for the same web questions across the two systems.",
        )
    st.dataframe([
        {
            "Metric": title,
            "Original": display_value(metrics[key]["baseline"], style),
            "Supervised": display_value(metrics[key]["supervised"], style),
            "Pairs": metrics[key]["count"],
        }
        for key, title, style in METRICS
    ], hide_index=True)


def render_document_results(rows: list[dict]) -> None:
    st.subheader("Document questions")
    st.caption("The original pipeline has no document retrieval.")
    summary = aggregate_metrics(rows)["supervised"]
    if not summary["ok"]:
        st.info("No successful document runs are available.")
    st.dataframe([
        {"Metric": title, "Supervised": display_value(summary["metrics"][key]["mean"], style),
         "Runs": summary["metrics"][key]["count"]}
        for key, title, style in METRICS
    ], hide_index=True)


def render_evaluation_dashboard() -> None:
    st.title("Research evaluation")
    try:
        paths = sorted(
            RESULTS_DIR.glob("*.json"), key=lambda path: (path.stat().st_mtime, path.name), reverse=True,
        )
    except OSError:
        st.error("Could not read the benchmark results directory.")
        return
    if not paths:
        st.info("No benchmark results found. Run the benchmark and save its JSON in evaluation/results.")
        return

    selected = st.selectbox("Benchmark run", paths, format_func=lambda path: path.stem)
    try:
        data, raw = load_result(selected)
    except (OSError, ValueError, TypeError, OverflowError):
        st.error("This file could not be read as a benchmark result.")
        return
    rows = data["rows"]
    if not rows:
        st.info("This benchmark contains no evaluation runs.")
        return

    settings = data.get("settings")
    if isinstance(settings, dict):
        judge = settings.get("judge_model")
        if isinstance(judge, str):
            st.caption(f"RAGAS judge · {judge}")
        elif judge is None:
            st.caption("RAGAS metrics were disabled for this run.")
        budget = []
        for field, label in (("max_rounds", "research rounds"), ("max_revisions", "revisions")):
            if isinstance(settings.get(field), int):
                budget.append(f"{settings[field]} {label}")
        if budget:
            st.caption("Supervised run limits · " + " · ".join(budget))

    scopes = {"web": "Paired web", "documents": "Documents"}
    scope = st.segmented_control(
        "Evaluation scope", list(dict.fromkeys(row["scope"] for row in rows)),
        default=rows[0]["scope"], format_func=scopes.__getitem__, required=True,
    )
    selected_rows = [row for row in rows if row["scope"] == scope]
    if scope == "web":
        render_web_comparison(selected_rows)
    else:
        render_document_results(selected_rows)

    with st.expander("Case results"):
        st.dataframe([
            {
                "Case": row["case_id"], "System": SYSTEM_LABELS[row["system"]], "Status": row["status"],
                "Task success": display_value(row.get("task_success"), ".0%"),
                "Quality gate": display_value(row.get("pipeline_quality_passed"), ".0%"),
                "Latency (s)": display_value(row.get("latency_seconds"), ".2f"),
                "Chat tokens": display_value(row.get("chat_tokens"), ",.0f"),
                "Notes": "; ".join(note for note in (row.get("notes") or []) if isinstance(note, str)),
            }
            for row in selected_rows
        ], hide_index=True)
    st.download_button("Download benchmark JSON", raw, file_name=selected.name, mime="application/json")
