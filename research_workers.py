"""Specialized evidence workers. Each runs one explicit research task."""

import argparse
from collections.abc import Callable
from dataclasses import asdict
from ipaddress import ip_address
import json
import os
import re
from time import sleep
from urllib.parse import urlsplit

from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient
import requests
from tavily.errors import TimeoutError as TavilyTimeout, UsageLimitExceededError

from evidence import Evidence, ResearchResult, aggregate_evidence
from retrieval import Hit, Mode, search_documents
from tools import tavily_results

TAVILY_EXTRACT = "https://api.tavily.com/extract"
WEBSITE_LIMIT = 50_000
DNS_NAME = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{1,62}", re.I)
OPENALEX_WORKS = "https://api.openalex.org/works"
MAX_RESULTS = 10
MAX_EXCERPT = 3000


def retry_public_request(call: Callable):
    """Retry a transient public search error once within a short backoff budget."""
    try:
        return call()
    except (requests.Timeout, TavilyTimeout):
        delay = 0.25
    except requests.ConnectionError as error:
        if isinstance(error, (requests.exceptions.SSLError, requests.exceptions.ProxyError)):
            raise
        delay = 0.25
    except requests.HTTPError as error:
        response = error.response
        if response is None or response.status_code not in {429, 500, 502, 503, 504}:
            raise
        retry_after = response.headers.get("Retry-After")
        if retry_after is not None and (not retry_after.isascii() or not retry_after.isdecimal() or len(retry_after) > 3):
            raise
        delay = max(0.25, int(retry_after or "0"))
        if delay > 2:
            raise
    sleep(delay)
    return call()


def public_url(value: str | None) -> str | None:
    """Accept public-facing links for evidence; workers never fetch these URLs."""
    try:
        parts = urlsplit(value or "")
        host = (parts.hostname or "").lower().rstrip(".")
        if parts.scheme not in {"http", "https"} or parts.username is not None or not host:
            return None
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".test", ".home.arpa")):
            return None
        try:
            if not ip_address(host).is_global:
                return None
        except ValueError:
            if "." not in host:
                return None
    except ValueError:
        return None
    return value


def website_address(value: str) -> str:
    """Accept public DNS URLs for the external extraction service."""
    url = value.strip()
    if not url or any(character.isspace() or ord(character) < 32 or character == "\\" for character in url):
        raise ValueError("Enter a public HTTP or HTTPS website URL.")
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".")
        port = parts.port
    except ValueError:
        raise ValueError("Enter a public HTTP or HTTPS website URL.") from None
    if (
        not public_url(url) or not DNS_NAME.fullmatch(host)
        or host.endswith((".invalid", ".example", ".onion", ".lan", ".localdomain"))
        or port not in {None, 443 if parts.scheme == "https" else 80}
    ):
        raise ValueError("Enter a public HTTP or HTTPS URL with a domain name and standard port.")
    return parts._replace(fragment="").geturl()


def extract_website(url: str) -> tuple[str, str]:
    """Submit the URL to Tavily. The application never opens the target URL."""
    url = website_address(url)
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("Set TAVILY_API_KEY before importing a website.")

    def request_extract():
        response = requests.post(
            TAVILY_EXTRACT,
            headers={"Authorization": f"Bearer {api_key}"},
            json={"urls": [url], "format": "text", "extract_depth": "basic", "timeout": 15},
            timeout=(5, 20), allow_redirects=False,
        )
        response.raise_for_status()
        return response

    try:
        response = retry_public_request(request_extract)
        if response.status_code != 200:
            raise ValueError("Tavily did not return an extracted page.")
        rows = response.json().get("results", [])
    except (requests.RequestException, AttributeError, ValueError):
        raise ValueError("Could not extract the website. Check Tavily access and try again.") from None
    for row in rows:
        try:
            source = website_address(row.get("url", ""))
        except ValueError:
            continue
        if urlsplit(source).hostname != urlsplit(url).hostname:
            continue
        text = (row.get("raw_content") or "").strip()
        if text:
            return source, text[:WEBSITE_LIMIT]
    raise ValueError("Tavily returned no readable text for the requested domain.")


def web_research(
    query: str, *, limit: int = 5, preferred_domains: tuple[str, ...] = ()
) -> ResearchResult:
    result = ResearchResult("web", query)
    if not query.strip():
        result.notes.append("Enter a search query.")
        return result
    try:
        rows = retry_public_request(lambda: tavily_results(
            query, limit=max(1, min(limit, MAX_RESULTS)), read_pages=True, preferred_domains=preferred_domains,
        ))
    except (TavilyTimeout, requests.Timeout):
        result.notes.append("Tavily timed out after retrying.")
        return result
    except UsageLimitExceededError:
        result.notes.append("Tavily reported a rate or usage limit.")
        return result
    except Exception:
        result.notes.append("Tavily search failed. Check TAVILY_API_KEY and access to api.tavily.com.")
        return result
    for row in rows[:max(1, min(limit, MAX_RESULTS))]:
        url = public_url(row.get("url"))
        raw = (row.get("raw_content") or "").strip()
        snippet = (row.get("content") or "").strip()
        if url and (raw or snippet):
            result.findings.append(Evidence(
                title=row.get("title") or url,
                excerpt=(raw or snippet)[:MAX_EXCERPT],
                kind="page excerpt" if raw else "search snippet",
                url=url,
                published=row.get("published_date"),
                score=row.get("score"),
            ))
    if not result.findings:
        result.notes.append("No usable web evidence returned.")
    return result


def restore_abstract(index: dict[str, list[int]] | None) -> str:
    """OpenAlex supplies words with positions in place of a plaintext abstract."""
    terms = sorted((position, word) for word, positions in (index or {}).items() for position in positions)
    return " ".join(word for _, word in terms)


def academic_research(query: str, *, limit: int = 5) -> ResearchResult:
    result = ResearchResult("academic", query)
    if not query.strip():
        result.notes.append("Enter an academic search query.")
        return result

    api_key = os.getenv("OPENALEX_API_KEY")
    if not api_key:
        result.notes.append("Set OPENALEX_API_KEY to search OpenAlex.")
        return result
    params = {
        "search": query,
        "per-page": max(1, min(limit, MAX_RESULTS)),
        "api_key": api_key,
        "select": "id,doi,title,publication_date,authorships,abstract_inverted_index,primary_location",
    }
    def request_works():
        response = requests.get(OPENALEX_WORKS, params=params, timeout=(5, 15), allow_redirects=False)
        response.raise_for_status()
        return response

    try:
        response = retry_public_request(request_works)
        if response.status_code != 200:
            result.notes.append("OpenAlex returned an unexpected response.")
            return result
        rows = response.json()["results"]
    except requests.Timeout:
        result.notes.append("OpenAlex timed out after retrying.")
        return result
    except (requests.RequestException, KeyError, ValueError) as error:
        # Request exceptions can include the URL and its API key parameter.
        if isinstance(error, requests.HTTPError) and error.response is not None and error.response.status_code == 429:
            result.notes.append("OpenAlex reported a rate limit.")
            return result
        result.notes.append("OpenAlex search failed. Check OPENALEX_API_KEY and access to api.openalex.org.")
        return result

    for row in rows[:max(1, min(limit, MAX_RESULTS))]:
        openalex_id = public_url(row.get("id"))
        location = row.get("primary_location") or {}
        doi = row.get("doi")
        url = public_url(doi) or public_url(location.get("landing_page_url")) or openalex_id
        if not row.get("title") or not url:
            continue
        abstract = restore_abstract(row.get("abstract_inverted_index"))
        authors = [(entry.get("author") or {}).get("display_name") for entry in row.get("authorships") or []]
        result.findings.append(Evidence(
            title=row["title"],
            excerpt=abstract[:MAX_EXCERPT],
            kind="abstract" if abstract else "metadata",
            url=url,
            published=row.get("publication_date"),
            authors=tuple(author for author in authors if author),
            doi=doi,
            openalex_id=openalex_id,
        ))
    if not any(finding.excerpt for finding in result.findings):
        result.notes.append("OpenAlex returned no usable abstracts for this query.")
    return result


def document_research(
    store: QdrantClient,
    embeddings: Embeddings | None,
    query: str,
    *,
    mode: Mode = "Vector",
    document_id: str | None = None,
    page: int | None = None,
    adaptive: bool = False,
    rewrite: Callable[[str], str] | None = None,
    rerank: Callable[[str, list[Hit]], list[Hit]] | None = None,
) -> tuple[ResearchResult, str]:
    """Retrieve evidence only from the supplied private workspace."""
    hits, label, notes = search_documents(
        store, embeddings, query, mode=mode, document_id=document_id, page=page,
        adaptive=adaptive, rewrite=rewrite, rerank=rerank,
    )
    return ResearchResult(
        "documents", query,
        findings=[
            Evidence(
                title=passage["filename"], excerpt=passage["text"], kind="document excerpt",
                document_id=passage["document_id"], page=passage["page"], chunk_id=passage["chunk_id"], score=score,
                url=passage.get("source_url"),
            )
            for passage, score in hits
        ],
        notes=notes or ([] if hits else ["No passages found in the selected documents."]),
    ), label


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect public evidence and print citation groups as JSON.")
    parser.add_argument("query")
    parser.add_argument("--source", choices=["web", "academic", "both"], default="both")
    parser.add_argument("--prefer-domain", action="append", default=[], help="Prefer a Tavily domain. Repeat as needed.")
    args = parser.parse_args()
    load_dotenv()
    results = []
    if args.source in {"web", "both"}:
        results.append(web_research(args.query, preferred_domains=tuple(args.prefer_domain)))
    if args.source in {"academic", "both"}:
        results.append(academic_research(args.query))
    print(json.dumps(asdict(aggregate_evidence(results)), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
