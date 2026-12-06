"""LangGraph workflow shared by the command line and Streamlit."""

import argparse
from collections.abc import Callable
import os
from time import perf_counter

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from config import (
    MAX_QUERY_CHARS, MAX_TASKS_PER_ROUND, report_quality_threshold, research_round_limit, revision_limit, research_concurrency,
)
from evidence import EvidenceCollection, ResearchResult, Worker, aggregate_evidence
from research_execution import WorkerFunction, run_tasks
from research_workers import academic_research, web_research
from report_quality import check_citations, draft_rank, feedback_text, strip_draft_references
from state import Coverage, CriticFeedback, ResearchMode, ResearchPlan, ResearchState, ResearchTask, ReviewedDraft
from supervisor import critique_report, draft_report, evaluate_coverage, plan_research
from verification import VerificationReport, verification_summary, verify_report


def task_key(task: ResearchTask) -> tuple[str, str]:
    return task.worker, " ".join(task.query.casefold().split())


def bounded_context(evidence: EvidenceCollection) -> list[dict]:
    """Keep model input bounded and give distinct sources a chance to be represented."""
    groups = [
        (citation.id, [finding for finding in citation.findings if finding.excerpt.strip()])
        for citation in evidence.citations
    ]
    context = []
    for depth in range(max((len(findings) for _, findings in groups), default=0)):
        for citation_id, findings in groups:
            if depth < len(findings):
                finding = findings[depth]
                context.append({
                    "citation": citation_id,
                    "title": finding.title[:180],
                    "kind": finding.kind,
                    "page": finding.page,
                    "excerpt": finding.excerpt[:750],
                })
                if len(context) == 24:
                    return context
    return context


def build_research_graph(
    workers: dict[Worker, WorkerFunction],
    plan: Callable[[str, list[str], list[dict], int], ResearchPlan],
    assess: Callable[[str, list[dict]], Coverage],
    write: Callable[[str, list[dict], Coverage, ReviewedDraft | None], str],
    critique: Callable[[str, str, list[dict], VerificationReport], CriticFeedback],
    *,
    verify: Callable[[str, list[dict]], VerificationReport],
    max_rounds: int,
    max_revisions: int = 3,
    max_concurrency: int = 3,
    quality_threshold: float = 8,
    progress: Callable[[str], None] | None = None,
):
    emit = progress or (lambda message: None)

    def supervise(state: ResearchState) -> ResearchState:
        started = perf_counter()
        query = state["query"]
        history = [
            {"worker": task.worker, "query": task.query, "excerpts": sum(bool(item.excerpt.strip()) for item in result.findings)}
            for task, result in zip(state["attempted"], state["results"], strict=True)
        ]
        if state.get("next_step") == "supervisor":
            # Models that see document excerpts never supply public search text.
            history.append({"follow_up_requested_by_critic": True})
        seen = {task_key(task) for task in state["attempted"]}
        stop_reason = ""
        tasks = []
        try:
            decision = plan(query, list(workers), history, max_rounds - state["research_round"])
            summary = decision.summary
            if decision.action == "search":
                for task in decision.tasks[:MAX_TASKS_PER_ROUND]:
                    key = task_key(task)
                    if task.worker in workers and key[1] and key not in seen:
                        seen.add(key)
                        tasks.append(task)
        except Exception:
            summary = "The supervisor could not return a plan. Trying available sources for the original question."
            tasks = [
                ResearchTask(worker=worker, query=query) for worker in workers
                if (worker, " ".join(query.casefold().split())) not in seen
            ]

        if not tasks:
            stop_reason = "The supervisor had no new eligible tasks."
        emit(summary)
        return {
            "tasks": tasks, "decisions": [*state["decisions"], summary], "stop_reason": stop_reason,
            "next_step": "draft",
            "timings": {**state["timings"], "Planning": state["timings"].get("Planning", 0) + perf_counter() - started},
        }

    def research(state: ResearchState) -> ResearchState:
        started = perf_counter()
        round_number = state["research_round"] + 1
        tasks = state["tasks"]
        for task in tasks:
            emit(f"Round {round_number} · scheduled {task.worker} · {task.query}")
        runs = run_tasks(tasks, workers, max_concurrency=max_concurrency)
        task_timings = [
            {"worker": task.worker, "query": task.query, "seconds": run.seconds}
            for task, run in zip(tasks, runs, strict=True)
        ]
        for run in runs:
            result = run.result
            emit(f"{result.worker} returned {len(result.findings)} findings in {run.seconds:.2f}s.")
        return {
            "results": [*state["results"], *(run.result for run in runs)],
            "task_timings": [*state.get("task_timings", []), *task_timings],
            "attempted": [*state["attempted"], *state["tasks"]],
            "research_round": round_number,
            "timings": {**state["timings"], "Research": state["timings"].get("Research", 0) + perf_counter() - started},
        }

    def evaluate(state: ResearchState) -> ResearchState:
        started = perf_counter()
        evidence = aggregate_evidence(state["results"])
        context = bounded_context(evidence)
        coverage = Coverage(sufficient=False, missing_information=["No supporting excerpts were collected."])
        if context:
            try:
                coverage = assess(state["query"], context)
            except Exception:
                coverage = Coverage(sufficient=False, missing_information=["Evidence coverage could not be assessed."])
        stop_reason = ""
        if coverage.sufficient:
            stop_reason = "The coverage check found enough evidence to draft."
        elif state["research_round"] >= max_rounds:
            stop_reason = "The research-round limit was reached."
        emit(f"Collected {len(evidence.citations)} sources. {stop_reason or 'Checking for follow-up tasks.'}")
        return {
            "evidence": evidence, "context": context, "coverage": coverage, "stop_reason": stop_reason,
            "timings": {**state["timings"], "Coverage": state["timings"].get("Coverage", 0) + perf_counter() - started},
        }

    def draft(state: ResearchState) -> ResearchState:
        if not state["context"]:
            return {"draft": "", "draft_error": "No supporting excerpts were available to write a research report."}
        started = perf_counter()
        attempts = state.get("draft_attempts", 0) + 1
        revisions = attempts - 1
        emit(f"Revising the report ({revisions}/{max_revisions})." if revisions else "Drafting the report.")
        text = ""
        error = ""
        try:
            text = write(state["query"], state["context"], state["coverage"], state.get("latest_review")).strip()
            if not text:
                raise ValueError("Empty draft")
        except Exception:
            error = "Report generation failed. The collected evidence is available separately."
        return {
            "draft": text, "draft_error": error, "draft_attempts": attempts, "revision_count": revisions,
            "timings": {**state["timings"], "Drafting": state["timings"].get("Drafting", 0) + perf_counter() - started},
        }

    def verify_draft(state: ResearchState) -> ResearchState:
        started = perf_counter()
        if not state["draft"]:
            return {"draft_verification": VerificationReport(incomplete=True, note="No draft to verify.")}
        emit("Checking claims against their cited evidence.")
        try:
            verification = verify(strip_draft_references(state["draft"]), state["context"])
        except Exception:
            verification = VerificationReport(incomplete=True, note="Claim verification was unavailable.")
        return {
            "draft_verification": verification,
            "timings": {**state["timings"], "Verification": state["timings"].get("Verification", 0) + perf_counter() - started},
        }

    def review(state: ResearchState) -> ResearchState:
        started = perf_counter()
        if not state["draft"]:
            return {"next_step": "report", "quality_stop": state["draft_error"]}

        context = state["context"]
        citation_ids, citation_issues = check_citations(state["draft"], context)
        verification = state["draft_verification"]
        critic = None
        try:
            critic = critique(state["query"], state["draft"], context, verification)
        except Exception:
            pass
        passed = (
            critic is not None
            and critic.score >= quality_threshold
            and critic.recommends_acceptance
            and not critic.missing_information
            and not critic.unsupported_claims
            and verification.passed
            and state["coverage"].sufficient
            and not citation_issues
        )
        reviewed = ReviewedDraft(
            state["draft"], context, state["coverage"], citation_ids, citation_issues, verification, critic, passed,
        )
        best = state.get("best_draft")
        if best is None or draft_rank(reviewed) >= draft_rank(best):
            best = reviewed

        next_step = "draft"
        stop = ""
        research_at = state.get("last_research_for_review", -1)
        if passed:
            next_step = "report"
        elif state["revision_count"] >= max_revisions:
            next_step, stop = "report", "The revision limit was reached."
        elif critic is None:
            next_step, stop = "report", "The structured critic review was unavailable."
        elif (critic.missing_information and state["research_round"] < max_rounds
              and state["research_round"] != research_at):
            next_step = "supervisor"
            research_at = state["research_round"]
            emit("The critic found evidence gaps. Looking for additional sources within the research limit.")
        emit("Draft passed the quality checks." if passed else "Draft did not meet all quality checks.")
        return {
            "latest_review": reviewed, "best_draft": best, "next_step": next_step, "quality_stop": stop,
            "last_research_for_review": research_at,
            "timings": {**state["timings"], "Review": state["timings"].get("Review", 0) + perf_counter() - started},
        }

    def write_report(state: ResearchState) -> ResearchState:
        best = state.get("best_draft")
        context = best.context if best else []
        coverage = best.coverage if best else state["coverage"]
        report = strip_draft_references(best.text) if best else state["draft_error"]
        feedback = feedback_text(best) if best else "Review unavailable because a report could not be drafted."
        warning = ""
        if not best or not best.passed:
            warning = "Report quality checks did not pass."
            if state.get("quality_stop"):
                warning += f" {state['quality_stop']}"
            report = f"> **Quality warning.** {warning}\n\n{report}"
        if not coverage.sufficient:
            gaps = coverage.missing_information or ["The available excerpts do not cover the full question."]
            report += "\n\n## Evidence limitations\n" + "\n".join(f"- {gap}" for gap in gaps)
            if state["stop_reason"]:
                report += f"\n\n{state['stop_reason']}"
        if context:
            context_ids = best.citation_ids
            pages_by_id: dict[int, set[int]] = {}
            for item in context:
                if item["page"] is not None:
                    pages_by_id.setdefault(item["citation"], set()).add(item["page"])
            lines = []
            for citation in state["evidence"].citations:
                if citation.id in context_ids:
                    source = next(finding for finding in citation.findings if finding.excerpt.strip())
                    entry = f"- [{citation.id}] {source.title}"
                    if source.url:
                        entry += f" — {source.url}"
                    if citation.id in pages_by_id:
                        pages = ", ".join(map(str, sorted(pages_by_id[citation.id])))
                        entry += f" (PDF pages {pages})"
                    lines.append(entry)
            if lines:
                report += "\n\n## References\n" + "\n".join(lines)

        findings = [finding for citation in state["evidence"].citations for finding in citation.findings]
        return {
            "report": report, "feedback": feedback,
            "search_results": "\n\n".join(f"{item.title}\n{item.url}" for item in findings if item.url),
            "scraped_content": "\n\n".join(item.excerpt for item in findings if item.kind == "page excerpt"),
            "verification": best.verification if best else state["draft_verification"],
            "quality_passed": bool(best and best.passed),
            "quality_score": best.critic.score if best and best.critic else None,
            "quality_warning": warning,
            "revision_count": state.get("revision_count", 0),
        }

    graph = StateGraph(ResearchState)
    graph.add_node("supervisor", supervise)
    graph.add_node("research", research)
    graph.add_node("coverage", evaluate)
    graph.add_node("draft", draft)
    graph.add_node("verification", verify_draft)
    graph.add_node("review", review)
    graph.add_node("report", write_report)
    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges("supervisor", lambda state: "research" if state["tasks"] else "draft",
                                {"research": "research", "draft": "draft"})
    graph.add_edge("research", "coverage")
    graph.add_conditional_edges("coverage", lambda state: "draft" if state["stop_reason"] else "supervisor",
                                {"draft": "draft", "supervisor": "supervisor"})
    graph.add_edge("draft", "verification")
    graph.add_edge("verification", "review")
    graph.add_conditional_edges("review", lambda state: state["next_step"],
                                {"draft": "draft", "supervisor": "supervisor", "report": "report"})
    graph.add_edge("report", END)
    return graph.compile()


def run_research_pipeline(
    topic: str,
    *,
    mode: ResearchMode = "Auto",
    document_worker: WorkerFunction | None = None,
    max_rounds: int | None = None,
    max_revisions: int | None = None,
    max_concurrency: int | None = None,
    quality_threshold: float | None = None,
    progress: Callable[[str], None] | None = None,
) -> ResearchState:
    load_dotenv()
    topic = topic.strip()
    if not 1 <= len(topic) <= MAX_QUERY_CHARS:
        raise ValueError(f"Enter a question of 1 to {MAX_QUERY_CHARS} characters.")
    limit = research_round_limit(max_rounds)
    revisions = revision_limit(max_revisions)
    concurrency = research_concurrency(max_concurrency)
    threshold = report_quality_threshold(quality_threshold)

    workers: dict[Worker, WorkerFunction] = {}
    missing_keys = []
    if mode in {"Auto", "Web", "Hybrid"}:
        if os.getenv("TAVILY_API_KEY"):
            workers["web"] = web_research
        else:
            missing_keys.append("TAVILY_API_KEY")
    if mode in {"Auto", "Academic", "Hybrid"}:
        if os.getenv("OPENALEX_API_KEY"):
            workers["academic"] = academic_research
        else:
            missing_keys.append("OPENALEX_API_KEY")
    if document_worker and mode in {"Auto", "Documents", "Hybrid"}:
        workers["documents"] = document_worker
    if not workers:
        if missing_keys:
            raise ValueError(f"Configure a research provider for {mode} mode: {', '.join(missing_keys)}.")
        raise ValueError("Index a document before starting document research.")
    if progress and missing_keys:
        progress(f"Skipped public providers with missing credentials: {', '.join(missing_keys)}.")
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY before running the research supervisor.")
    model = ChatOpenAI(
        model=os.getenv("RESEARCH_MODEL", "gpt-4o-mini"), timeout=30, max_retries=1, max_tokens=2200,
    )
    graph = build_research_graph(
        workers,
        lambda query, allowed, history, remaining: plan_research(model, query, allowed, history, remaining),
        lambda query, context: evaluate_coverage(model, query, context),
        lambda query, context, coverage, previous: draft_report(model, query, context, coverage, previous),
        lambda query, report, context, verification: critique_report(model, query, report, context, verification),
        verify=lambda report, context: verify_report(model, report, context),
        max_rounds=limit,
        max_revisions=revisions,
        max_concurrency=concurrency,
        quality_threshold=threshold,
        progress=progress,
    )
    return graph.invoke({
        "query": topic, "research_round": 0, "results": [], "attempted": [], "decisions": [], "timings": {},
        "evidence": EvidenceCollection(), "context": [],
        "coverage": Coverage(sufficient=False, missing_information=["No supporting excerpts were collected."]),
    }, config={"recursion_limit": 3 * limit + 3 * (revisions + 1) + 6})


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a supervised research report.")
    parser.add_argument("topic", nargs="?")
    parser.add_argument("--mode", choices=["auto", "web", "academic", "hybrid"], default="auto")
    parser.add_argument("--max-rounds", type=int)
    parser.add_argument("--max-revisions", type=int)
    parser.add_argument("--max-concurrency", type=int, help="Maximum concurrent research tasks (1–4)")
    parser.add_argument("--quality-threshold", type=float)
    args = parser.parse_args()
    topic = args.topic if args.topic is not None else input("Enter a research topic: ")
    try:
        result = run_research_pipeline(
            topic, mode=args.mode.capitalize(), max_rounds=args.max_rounds, max_revisions=args.max_revisions,
            max_concurrency=args.max_concurrency, quality_threshold=args.quality_threshold, progress=print,
        )
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    print(result["report"])
    print(f"\nVerification: {verification_summary(result['verification'])}")
    print(f"\nRevision attempts: {result['revision_count']}")
    print("\n## Critic feedback\n" + result["feedback"])
    for note in result["evidence"].notes:
        print(f"- {note}")


if __name__ == "__main__":
    main()
