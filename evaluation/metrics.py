"""Deterministic measurements shared by the evaluation runners."""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from report_quality import strip_draft_references
from verification import CITATION, SENTENCE_BOUNDARY

URL = re.compile(r"https?://[^\s<>\])\"']+")
NUMBERED_REFERENCE = re.compile(r"(?m)^\s*(?:[-*]\s+)?(?:\[(\d+)\]|(\d+)\.)[^\n]*?(https?://[^\s<>\])\"']+)")


def source_key(source: str) -> str:
    try:
        parsed = urlsplit(source.rstrip(".,;"))
    except ValueError:
        return source.casefold()
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        host = parsed.netloc.casefold()
        path = parsed.path.rstrip("/") or "/"
        return host + path + (f"?{parsed.query}" if parsed.query else "")
    return source.casefold()


def urls_in(text: str) -> set[str]:
    return {source_key(url) for url in URL.findall(text)}


@dataclass
class Answer:
    report: str
    contexts: list[str]
    known_sources: set[str]
    cited_ids: set[str] = field(default_factory=set)
    retrieved_sources: set[str] = field(default_factory=set)
    workers: set[str] = field(default_factory=set)
    quality_passed: bool | None = None


def baseline_answer(state: dict) -> Answer:
    contexts = [text for key in ("search_results", "scraped_content") if (text := str(state.get(key) or "").strip())]
    known = urls_in("\n".join(contexts))
    report = state["report"]
    numbered = {
        first or second for first, second, url in NUMBERED_REFERENCE.findall(report) if source_key(url) in known
    }
    return Answer(report, contexts, known, numbered, known, {"web"})


def supervised_answer(state: dict) -> Answer:
    best = state.get("best_draft")
    context = best.context if best else state["context"]
    context_ids = {item["citation"] for item in context}
    sources = {
        source_key(finding.url or finding.title)
        for citation in state["evidence"].citations if citation.id in context_ids
        for finding in citation.findings if finding.excerpt.strip()
    }
    return Answer(
        state["report"], [item["excerpt"] for item in context], sources,
        {str(citation) for citation in context_ids}, sources,
        {task.worker for task in state["attempted"]}, state["quality_passed"],
    )


def has_answer_terms(report: str, groups: list[list[str]]) -> bool:
    return all(
        any(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", report, re.IGNORECASE) for term in alternatives)
        for alternatives in groups
    )


def deterministic_metrics(case: dict, answer: Answer) -> dict:
    body = strip_draft_references(answer.report)
    ids = set(CITATION.findall(body))
    links = urls_in(answer.report)
    valid_references = len(ids & answer.cited_ids) + len(links & answer.known_sources)
    references = len(ids) + len(links)

    sentences = [
        sentence for line in body.splitlines()
        if not line.lstrip().startswith(("#", ">", "---"))
        for sentence in SENTENCE_BOUNDARY.split(line)
        if len(re.findall(r"\w+", sentence)) >= 4
    ]
    covered = sum(
        bool(set(CITATION.findall(sentence)) & answer.cited_ids or urls_in(sentence) & answer.known_sources)
        for sentence in sentences
    )
    expected_sources = {source_key(source) for source in case["expected_sources"]}
    expected_workers = set(case["expected_workers"])
    return {
        "task_success": has_answer_terms(body, case["answer_terms"]),
        "citation_accuracy": valid_references / references if references else None,
        "citation_coverage": covered / len(sentences) if sentences else None,
        "expected_source_hit": bool(answer.retrieved_sources & expected_sources) if expected_sources else None,
        "expected_workers_used": expected_workers <= answer.workers if expected_workers else None,
        "pipeline_quality_passed": answer.quality_passed,
    }


def usage_metrics(usage: dict, pricing: dict) -> dict:
    result = {"usage_by_model": usage or None, "chat_tokens": None, "estimated_chat_cost_usd": None}
    if not usage:
        return result
    result["chat_tokens"] = sum(item["total_tokens"] for item in usage.values())
    prices = {model: pricing.get(model) for model in usage}
    if all(prices.values()):
        result["estimated_chat_cost_usd"] = sum(
            (usage[model]["input_tokens"] * prices[model]["input_per_million"]
             + usage[model]["output_tokens"] * prices[model]["output_per_million"]) / 1_000_000
            for model in usage
        )
    return result


def load_pricing(path: Path | None) -> dict:
    if path is None:
        return {}
    prices = json.loads(path.read_text())
    for model, rates in prices.items():
        for name in ("input_per_million", "output_per_million"):
            rate = rates[name]
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or rate < 0 or not math.isfinite(rate):
                raise ValueError(f"Invalid price for {model}: {name}")
    return prices
