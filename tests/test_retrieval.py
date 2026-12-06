from contextlib import closing
from unittest.mock import Mock

import pytest
from langchain_core.embeddings import Embeddings
from qdrant_client import QdrantClient, models

import retrieval
from rag import COLLECTION, Passage, index_document, semantic_sections
from retrieval import fuse_rankings, keyword_search, rerank_hits, search_documents


class TopicVectors(Embeddings):
    def embed_query(self, text):
        return [1.0, 0.0] if "solar" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def passage(chunk_id, text, *, page=None):
    return Passage(chunk_id=chunk_id, document_id="one", filename="notes.txt", page=page, text=text)


@pytest.fixture
def workspace(tmp_path):
    with closing(QdrantClient(path=str(tmp_path))) as store:
        index_document(store, TopicVectors(), "solar.txt", b"Solar panels generate electricity.")
        index_document(store, TopicVectors(), "wind.txt", b"Wind turbines generate electricity.")
        yield store


def test_semantic_boundaries_and_pages():
    assert semantic_sections([(2, "Solar cells. Solar panels. Wind turbines."), (3, "Wind farms.")], TopicVectors()) == [
        (2, "Solar cells. Solar panels."), (2, "Wind turbines."), (3, "Wind farms."),
    ]


def test_keyword_search_matches_terms_case_insensitively():
    solar = passage("solar", "Solar cells make electricity.")
    wind = passage("wind", "Wind turbines.")
    assert [result[0] for result in keyword_search([wind, solar], "SOLAR cells?", 5)] == [solar]
    assert keyword_search([wind, solar], "ocean", 5) == []


def test_rank_fusion_promotes_shared_passage_and_deduplicates():
    a = passage("a", "A")
    b = passage("b", "B")
    c = passage("c", "C")
    results = fuse_rankings([(a, 1.0), (b, 0.3)], [(c, 50.0), (b, 20.0)])
    assert [item[0] for item in results] == [b, a, c]
    assert results[0][1] == pytest.approx(2 / 62)


def test_keyword_and_hybrid_work_on_existing_index(workspace):
    keyword, label, _ = search_documents(workspace, None, "solar", mode="Keyword")
    assert label == "BM25+"
    assert [hit["filename"] for hit, _ in keyword] == ["solar.txt"]

    hybrid, label, _ = search_documents(workspace, TopicVectors(), "solar", mode="Hybrid")
    assert label == "fusion score"
    assert [hit["filename"] for hit, _ in hybrid] == ["solar.txt", "wind.txt"]


@pytest.mark.parametrize("mode", ["Vector", "Keyword", "Hybrid"])
def test_filters_apply_to_every_ranker(workspace, mode):
    page_one = passage("page-1", "Solar panels.", page=1)
    page_two = passage("page-2", "Solar cells.", page=2)
    workspace.upsert(COLLECTION, [
        models.PointStruct(id=1, vector=[1.0, 0.0], payload=dict(page_one)),
        models.PointStruct(id=2, vector=[1.0, 0.0], payload=dict(page_two)),
    ])
    hits, _, _ = search_documents(workspace, TopicVectors(), "solar", mode=mode, document_id="one", page=2)
    assert [result[0] for result in hits] == [page_two]
    hits, _, _ = search_documents(workspace, TopicVectors(), "solar", mode=mode, document_id="unknown", page=2)
    assert hits == []


def test_adaptive_rewrite_once_then_retry(workspace):
    rewriter = Mock(return_value="solar")
    hits, label, notes = search_documents(
        workspace, None, "photovoltaics", mode="Keyword", adaptive=True, rewrite=rewriter
    )
    assert [hit["filename"] for hit, _ in hits] == ["solar.txt"]
    assert label == "BM25+"
    assert any("revised query" in note for note in notes)
    rewriter.assert_called_once_with("photovoltaics")


def test_adaptive_skips_rewrite_for_matching_query(workspace):
    rewriter = Mock()
    search_documents(workspace, None, "solar", mode="Keyword", adaptive=True, rewrite=rewriter)
    rewriter.assert_not_called()


def test_adaptive_vector_fallback_reuses_embedding(workspace):
    embeddings = Mock(wraps=TopicVectors())
    solar_hits, _, _ = search_documents(workspace, None, "solar", mode="Keyword")
    hits, label, notes = search_documents(
        workspace, embeddings, "panels", document_id=solar_hits[0][0]["document_id"], adaptive=True
    )
    assert hits[0][0]["filename"] == "solar.txt"
    assert label == "fusion score"
    assert any("hybrid search" in note for note in notes)
    embeddings.embed_query.assert_called_once_with("panels")


def test_reranker_uses_original_query_and_passages(monkeypatch):
    encoder = Mock()
    encoder.predict.return_value = [0.2, 0.8]
    monkeypatch.setattr(retrieval, "cross_encoder", lambda: encoder)
    a = passage("one", "First")
    b = passage("two", "Second")
    assert rerank_hits("question", [(a, 1.0), (b, 0.5)]) == [(b, 0.8), (a, 0.2)]
    encoder.predict.assert_called_once_with([("question", "First"), ("question", "Second")])


def test_failed_reranker_preserves_keyword_results(workspace):
    hits, label, notes = search_documents(
        workspace, None, "solar", mode="Keyword", rerank=Mock(side_effect=OSError)
    )
    assert len(hits) == 1
    assert label == "BM25+"
    assert any("unavailable" in note for note in notes)
