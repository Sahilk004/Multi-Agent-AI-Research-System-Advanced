"""Shared research findings and deterministic citation grouping."""

from dataclasses import dataclass, field
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

Worker = Literal["web", "academic", "documents"]
Kind = Literal["page excerpt", "search snippet", "abstract", "metadata", "document excerpt"]


@dataclass(frozen=True)
class Evidence:
    title: str
    excerpt: str
    kind: Kind
    url: str | None = None
    published: str | None = None
    authors: tuple[str, ...] = ()
    doi: str | None = None
    openalex_id: str | None = None
    document_id: str | None = None
    page: int | None = None
    chunk_id: str | None = None
    score: float | None = None


@dataclass
class ResearchResult:
    worker: Worker
    task: str
    findings: list[Evidence] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class Citation:
    id: int
    findings: list[Evidence] = field(default_factory=list)


@dataclass
class EvidenceCollection:
    citations: list[Citation] = field(default_factory=list)
    by_task: dict[str, list[int]] = field(default_factory=dict)
    missing_tasks: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def source_key(finding: Evidence) -> tuple[str, str]:
    if finding.document_id:
        return "document", finding.document_id
    parts = urlsplit(finding.url or "")
    doi = finding.doi
    if not doi and parts.hostname in {"doi.org", "dx.doi.org"}:
        doi = parts.path.lstrip("/")
    if doi:
        return "doi", doi.lower().removeprefix("https://doi.org/").removeprefix("http://doi.org/")
    if finding.url:
        query = [
            (key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not key.lower().startswith("utm_") and key.lower() not in {"fbclid", "gclid"}
        ]
        return "url", urlunsplit((
            parts.scheme.lower(), parts.netloc.lower(), parts.path or "/", urlencode(query), "",
        ))
    if finding.openalex_id:
        return "openalex", finding.openalex_id
    return "title", finding.title.casefold()


def aggregate_evidence(results: list[ResearchResult]) -> EvidenceCollection:
    collection = EvidenceCollection()
    sources: dict[tuple[str, str], Citation] = {}
    tasks_with_excerpts = set()
    seen_findings: set[tuple] = set()
    for result in results:
        task_citations = collection.by_task.setdefault(result.task, [])
        collection.notes.extend(f"{result.worker} ({result.task}): {note}" for note in result.notes)
        for finding in result.findings:
            key = source_key(finding)
            if key not in sources:
                citation = Citation(len(sources) + 1)
                sources[key] = citation
                collection.citations.append(citation)
            citation = sources[key]
            if citation.id not in task_citations:
                task_citations.append(citation.id)
            if finding.excerpt.strip():
                tasks_with_excerpts.add(result.task)

            # Keep different source metadata and page locations, even if text matches.
            identity = (key, finding.kind, finding.page, finding.published, finding.authors,
                        finding.doi, finding.openalex_id, " ".join(finding.excerpt.split()))
            if identity not in seen_findings:
                citation.findings.append(finding)
                seen_findings.add(identity)
    collection.missing_tasks = [task for task in collection.by_task if task not in tasks_with_excerpts]
    return collection
