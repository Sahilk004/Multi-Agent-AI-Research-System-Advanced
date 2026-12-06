from contextlib import closing
from unittest.mock import Mock

import requests
from qdrant_client import QdrantClient

import research_workers
import tools
from evidence import Evidence, ResearchResult, aggregate_evidence
from rag import index_document


def test_tavily_reads_multiple_results_in_one_request(monkeypatch):
    client = Mock()
    client.search.return_value = {"results": [
        {"title": "First", "url": "https://example.org/a", "raw_content": "Page text", "score": 0.9},
        {"title": "Second", "url": "https://example.net/b", "content": "Snippet", "published_date": "2025-01-01"},
        {"title": "Private", "url": "http://127.0.0.1/", "content": "Exclude this link"},
    ]}
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr(tools, "TavilyClient", lambda api_key: client)

    result = research_workers.web_research("solar", preferred_domains=("example.org",))

    client.search.assert_called_once_with(
        query="solar", max_results=5, include_raw_content="text",
        timeout=20, fetch_timeout=8, include_domains=["example.org"], include_domains_mode="prefer",
    )
    assert [item.kind for item in result.findings] == ["page excerpt", "search snippet"]
    assert result.findings[1].published == "2025-01-01"


def test_openalex_reconstructs_abstract_and_labels_metadata(monkeypatch):
    response = Mock(status_code=200)
    response.json.return_value = {"results": [
        {
            "id": "https://openalex.org/W1",
            "doi": "https://doi.org/10.1000/xyz",
            "title": "Solar study",
            "publication_date": "2024-07-10",
            "authorships": [{"author": {"display_name": "A. Researcher"}}],
            "abstract_inverted_index": {"increase": [2], "Solar": [0], "cells": [1], "output.": [3]},
        },
        {"id": "https://openalex.org/W2", "title": "Paper without an abstract"},
    ]}
    get = Mock(return_value=response)
    monkeypatch.setenv("OPENALEX_API_KEY", "test")
    monkeypatch.setattr(research_workers.requests, "get", get)

    result = research_workers.academic_research("solar", limit=100)

    assert get.call_args.args[0] == "https://api.openalex.org/works"
    assert get.call_args.kwargs["params"]["per-page"] == 10
    assert get.call_args.kwargs["allow_redirects"] is False
    first, second = result.findings
    assert first.excerpt == "Solar cells increase output."
    assert first.kind == "abstract"
    assert first.authors == ("A. Researcher",)
    assert first.url == "https://doi.org/10.1000/xyz"
    assert first.openalex_id == "https://openalex.org/W1"
    assert second.kind == "metadata" and second.excerpt == ""


def test_provider_failure_preserves_other_workers_and_redacts_keys(monkeypatch):
    get = Mock(side_effect=requests.Timeout("https://api.openalex.org/works?api_key=secret"))
    monkeypatch.setenv("OPENALEX_API_KEY", "secret")
    monkeypatch.setattr(research_workers.requests, "get", get)
    failed = research_workers.academic_research("papers")
    fallback = ResearchResult("web", "solar", [Evidence("Page", "Evidence", "page excerpt", url="https://example.org/")])
    collection = aggregate_evidence([failed, fallback])

    assert collection.missing_tasks == ["papers"]
    assert collection.by_task == {"papers": [], "solar": [1]}
    assert "secret" not in str(collection.notes)


def test_citations_deduplicate_urls_and_group_dois_and_document_pages():
    page = Evidence("Title", "Matched text", "page excerpt", url="https://example.org/?utm_source=t#intro")
    duplicate = Evidence("Title", "Matched  text", "page excerpt", url="https://example.org/")
    doi_url = Evidence("Paper", "Public snippet", "search snippet", url="https://doi.org/10.1000/XYZ")
    abstract = Evidence("Paper", "An abstract", "abstract", url="https://openalex.org/W1", doi="https://doi.org/10.1000/xyz")
    meta = Evidence("Metadata only", "", "metadata", url="https://openalex.org/W2")
    doc_page_one = Evidence("Upload", "Repeated text", "document excerpt", document_id="doc", page=1)
    doc_page_two = Evidence("Upload", "Repeated text", "document excerpt", document_id="doc", page=2)

    collection = aggregate_evidence([
        ResearchResult("web", "overview", [page, doi_url]),
        ResearchResult("web", "details", [duplicate]),
        ResearchResult("academic", "details", [abstract]),
        ResearchResult("academic", "unknown", [meta]),
        ResearchResult("documents", "details", [doc_page_one, doc_page_two]),
    ])

    assert collection.by_task == {"overview": [1, 2], "details": [1, 2, 4], "unknown": [3]}
    assert collection.missing_tasks == ["unknown"]
    assert [len(citation.findings) for citation in collection.citations] == [1, 2, 1, 2]
    assert [finding.page for finding in collection.citations[3].findings] == [1, 2]


def test_document_worker_uses_only_selected_workspace(monkeypatch, tmp_path):
    tavily = Mock()
    openalex = Mock()
    monkeypatch.setattr(research_workers, "tavily_results", tavily)
    monkeypatch.setattr(research_workers.requests, "get", openalex)
    embeddings = Mock()
    embeddings.embed_documents.return_value = [[1.0, 0.0]]
    with (
        closing(QdrantClient(path=str(tmp_path / "one"))) as store,
        closing(QdrantClient(path=str(tmp_path / "two"))) as other,
    ):
        doc_id, _ = index_document(store, embeddings, "private.txt", b"Solar manuscript")
        result, label = research_workers.document_research(store, None, "solar", mode="Keyword", document_id=doc_id)
        empty, _ = research_workers.document_research(other, None, "solar", mode="Keyword")

    assert label == "BM25+"
    assert result.findings[0].document_id == doc_id
    assert result.findings[0].chunk_id
    assert result.findings[0].excerpt == "Solar manuscript"
    assert empty.findings == []
    tavily.assert_not_called()
    openalex.assert_not_called()


def test_public_timeout_retries_once_and_recovers(monkeypatch):
    from tavily.errors import TimeoutError as TavilyTimeout

    request = Mock(side_effect=[TavilyTimeout(20), [
        {"url": "https://example.org/recovered", "content": "Recovered evidence"},
    ]])
    pause = Mock()
    monkeypatch.setattr(research_workers, "tavily_results", request)
    monkeypatch.setattr(research_workers, "sleep", pause)

    found = research_workers.web_research("solar")

    assert request.call_count == 2
    pause.assert_called_once_with(0.25)
    assert len(found.findings) == 1


def test_public_rate_limit_respects_retry_after_or_stops(monkeypatch):
    from requests import Response

    pause = Mock()
    monkeypatch.setattr(research_workers, "sleep", pause)

    response = Response()
    response.status_code = 429
    response.headers["Retry-After"] = "1"
    rate_limit = requests.HTTPError(response=response)
    retry = Mock(side_effect=[rate_limit, "ok"])
    assert research_workers.retry_public_request(retry) == "ok"
    assert retry.call_count == 2
    pause.assert_called_once_with(1)

    monkeypatch.setenv("OPENALEX_API_KEY", "sample")
    response.headers["Retry-After"] = "60"
    response.url = "https://api.openalex.org/works"
    get = Mock(return_value=response)
    monkeypatch.setattr(research_workers.requests, "get", get)
    result = research_workers.academic_research("query")
    get.assert_called_once()
    assert result.notes == ["OpenAlex reported a rate limit."]
    pause.assert_called_once()


def test_authentication_error_is_not_retried(monkeypatch):
    from tavily.errors import InvalidAPIKeyError

    request = Mock(side_effect=InvalidAPIKeyError("private details"))
    monkeypatch.setattr(research_workers, "tavily_results", request)
    result = research_workers.web_research("solar")

    request.assert_called_once()
    assert not result.findings
    assert "private details" not in str(result.notes)


def test_website_extraction_contacts_only_tavily_and_does_not_follow_redirects(monkeypatch):
    response = Mock(status_code=200)
    response.json.return_value = {"results": [
        {"url": "https://other.example.org/", "raw_content": "Reject another domain"},
        {"url": "https://example.org/page", "raw_content": "Use the requested domain"},
    ]}
    post = Mock(return_value=response)
    monkeypatch.setenv("TAVILY_API_KEY", "test")
    monkeypatch.setattr(research_workers.requests, "post", post)

    result = research_workers.extract_website("https://example.org/page#fragment")

    assert result == ("https://example.org/page", "Use the requested domain")
    post.assert_called_once()
    assert post.call_args.args[0] == "https://api.tavily.com/extract"
    assert post.call_args.kwargs["allow_redirects"] is False
    assert post.call_args.kwargs["json"]["urls"] == ["https://example.org/page"]


def test_website_rejects_unsafe_input_before_provider_call(monkeypatch):
    import pytest

    post = Mock()
    monkeypatch.setattr(research_workers.requests, "post", post)
    for address in (
        "file:///etc/passwd", "https://127.0.0.1/", "https://[::1]/", "https://metadata.google.internal/",
        "https://example.org:9000/", "https://user:password@example.org/", "https://foo.local/",
    ):
        with pytest.raises(ValueError, match="public HTTP"):
            research_workers.extract_website(address)
    post.assert_not_called()
