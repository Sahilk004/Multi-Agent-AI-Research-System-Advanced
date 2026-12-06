"""Optional retrieval methods for the local document index."""

import os
import re
from collections.abc import Callable
from functools import lru_cache
from typing import Literal

from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from qdrant_client import QdrantClient
from rank_bm25 import BM25Plus

from rag import COLLECTION, Passage, document_filter, retrieve

Hit = tuple[Passage, float]
Mode = Literal["Vector", "Keyword", "Hybrid"]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def keyword_search(passages: list[Passage], query: str, limit: int) -> list[Hit]:
    terms = tokenize(query)
    if not terms:
        return []
    unique_terms = set(terms)
    tokens = [(passage, tokenize(passage["text"])) for passage in passages]
    tokens = [(passage, words) for passage, words in tokens if words]
    if not tokens:
        return []
    scores = BM25Plus([words for _, words in tokens]).get_scores(terms)
    results = [
        (passage, float(score))
        for (passage, words), score in zip(tokens, scores, strict=True)
        if not unique_terms.isdisjoint(words)
    ]
    return sorted(results, key=lambda hit: hit[1], reverse=True)[:limit]


def fuse_rankings(*rankings: list[Hit]) -> list[Hit]:
    """Reciprocal rank fusion combines rank positions on a common scale."""
    scores: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, (passage, _) in enumerate(ranking, 1):
            chunk_id = passage["chunk_id"]
            total = scores[chunk_id][1] if chunk_id in scores else 0.0
            scores[chunk_id] = (passage, total + 1 / (60 + rank))
    return sorted(scores.values(), key=lambda hit: hit[1], reverse=True)


@lru_cache(maxsize=1)
def cross_encoder():
    from sentence_transformers import CrossEncoder

    model = os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")
    return CrossEncoder(model, max_length=512, device="cpu")


def rerank_hits(query: str, hits: list[Hit]) -> list[Hit]:
    scores = cross_encoder().predict([(query, passage["text"]) for passage, _ in hits])
    ranked = [(passage, float(score)) for (passage, _), score in zip(hits, scores, strict=True)]
    return sorted(ranked, key=lambda hit: hit[1], reverse=True)


def rewrite_query(query: str) -> str:
    # Send only the user's question, without passages or document metadata.
    model = ChatOpenAI(model="gpt-4o-mini", timeout=20, max_retries=1, max_tokens=120)
    result = model.invoke([
        ("system", "Rewrite the user's question as one concise search query. Preserve names and intent. Return only the query."),
        ("human", query),
    ])
    return result.content.strip()[:2000] if isinstance(result.content, str) else ""


def search_documents(
    store: QdrantClient,
    embeddings: Embeddings | None,
    query: str,
    *,
    mode: Mode = "Vector",
    document_id: str | None = None,
    page: int | None = None,
    limit: int = 5,
    adaptive: bool = False,
    rewrite: Callable[[str], str] | None = None,
    rerank: Callable[[str, list[Hit]], list[Hit]] | None = None,
) -> tuple[list[Hit], str, list[str]]:
    """Rank results and optionally retry a weak search once."""
    query = query.strip()
    labels = {"Vector": "similarity", "Keyword": "BM25+", "Hybrid": "fusion score"}
    if not query or not store.collection_exists(COLLECTION):
        return [], labels[mode], []

    passages: list[Passage] | None = None
    candidate_limit = max(limit, 20) if rerank or adaptive or mode == "Hybrid" else limit
    notes = []
    vector_results: dict[str, list[Hit]] = {}

    def rank(text: str, method: Mode) -> tuple[list[Hit], bool]:
        nonlocal passages
        vectors = []
        keywords = []
        if method != "Keyword":
            if embeddings is None:
                raise ValueError("Vector search requires embeddings.")
            if text not in vector_results:
                vector_results[text] = retrieve(
                    store, embeddings, text, document_id=document_id, page=page, limit=candidate_limit
                )
            vectors = vector_results[text]
        if method != "Vector":
            if passages is None:
                passages = []
                offset = None
                while True:
                    records, offset = store.scroll(
                        COLLECTION, scroll_filter=document_filter(document_id, page),
                        limit=256, offset=offset, with_payload=True, with_vectors=False,
                    )
                    passages.extend(Passage(**record.payload) for record in records if record.payload)
                    if offset is None:
                        break
            keywords = keyword_search(passages, text, candidate_limit)
        if method == "Keyword":
            return keywords, bool(keywords)
        if method == "Vector":
            return vectors, bool(vectors and vectors[0][1] >= 0.35)
        return fuse_rankings(vectors, keywords), bool(keywords or (vectors and vectors[0][1] >= 0.35))

    hits, strong_match = rank(query, mode)
    if adaptive and not strong_match:
        revised = ""
        if rewrite:
            try:
                revised = rewrite(query).strip()
            except Exception:
                notes.append("Query rewrite failed.")
        use_rewrite = bool(revised and revised.casefold() != query.casefold())
        retry_mode = "Hybrid" if mode == "Vector" else mode
        if use_rewrite or retry_mode != mode:
            try:
                retry_hits, retry_match = rank(revised if use_rewrite else query, retry_mode)
            except Exception:
                notes.append("Adaptive retry failed. Showing the initial results.")
            else:
                if retry_match:
                    hits = retry_hits
                    mode = retry_mode
                    strong_match = True
                    notes.append("Retried with a revised query." if use_rewrite else "Retried using hybrid search.")
        if not strong_match:
            notes.append("No strong match was found. Treat the results as possible leads.")

    label = labels[mode]
    if rerank and hits:
        try:
            hits = rerank(query, hits[:candidate_limit])
        except Exception:
            notes.append("Reranking unavailable. Check the optional model setup. Showing the retrieval ranking.")
        else:
            label = "reranker score"
    return hits[:limit], label, notes
