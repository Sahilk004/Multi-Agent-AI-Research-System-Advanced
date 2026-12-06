"""Streamlit controls for the current session's private document index."""

from contextlib import closing
import logging
import os
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from qdrant_client import QdrantClient

from rag import delete_document, index_document
from evidence import aggregate_evidence
from research_workers import document_research, extract_website
from retrieval import rerank_hits, rewrite_query
from research_execution import WorkerFunction

STORE_ROOT = Path(__file__).resolve().parent / ".rag-store"
LOGGER = logging.getLogger(__name__)


def open_workspace(path: Path | None = None) -> QdrantClient:
    if path is None:
        path = STORE_ROOT / st.session_state.rag_workspace_id
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    return QdrantClient(path=str(path))


def create_embeddings() -> OpenAIEmbeddings:
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise ValueError("Set OPENAI_API_KEY before indexing or searching documents.")
    return OpenAIEmbeddings(
        model=st.session_state.rag_embedding_model, timeout=30, max_retries=2, check_embedding_ctx_length=False,
    )


def workspace_worker() -> WorkerFunction:
    # Capture session data on the Streamlit thread before scheduling tasks.
    path = STORE_ROOT / st.session_state.rag_workspace_id
    embeddings = create_embeddings()

    def search(query: str):
        with closing(open_workspace(path)) as store:
            result, _ = document_research(store, embeddings, query, mode="Hybrid", adaptive=True)
        return result

    return search


def render_document_research() -> None:
    load_dotenv()
    if "rag_workspace_id" not in st.session_state:
        st.session_state.rag_workspace_id = uuid4().hex
        st.session_state.rag_embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
        st.session_state.rag_documents = {}
        st.session_state.rag_citations = []

    if "rag_citations" not in st.session_state:
        st.session_state.rag_citations = []

    documents = st.session_state.rag_documents
    st.subheader("Document research")
    st.caption("Extracted text and search questions are sent to OpenAI for embeddings. Passages are stored in this session’s local index.")
    uploads = st.file_uploader(
        "Upload documents", type=["pdf", "docx", "txt"], accept_multiple_files=True, max_upload_size=10
    )
    semantic = st.checkbox("Use semantic chunking for new uploads")
    if st.button("Index documents", disabled=not uploads):
        try:
            embeddings = create_embeddings()
            with st.spinner("Indexing documents"), closing(open_workspace()) as store:
                for upload in uploads:
                    try:
                        document_id, created = index_document(
                            store, embeddings, upload.name, upload.getvalue(), semantic=semantic
                        )
                        if created:
                            documents[document_id] = upload.name
                            st.session_state.rag_citations = []
                            st.success(f"Indexed {upload.name}.")
                        else:
                            st.info(f"{upload.name} matches a document already indexed.")
                    except ValueError as error:
                        st.error(str(error))
                    except Exception as error:
                        LOGGER.warning("Document indexing failed (%s)", type(error).__name__)
                        st.error("Could not index a document. Check OpenAI access and try again.")
        except ValueError as error:
            st.error(str(error))
        except Exception as error:
            LOGGER.warning("Could not open document index (%s)", type(error).__name__)
            st.error("Could not open the local document index. Try again.")

    with st.expander("Import a website"):
        st.caption("Tavily extracts text from the public URL. OpenAI embeds the extracted text.")
        url = st.text_input("Website URL", max_chars=2000)
        if st.button("Index website", disabled=not url.strip()):
            try:
                embeddings = create_embeddings()
                source_url, content = extract_website(url)
                title = urlsplit(source_url).hostname
                with st.spinner("Indexing website"), closing(open_workspace()) as store:
                    document_id, created = index_document(
                        store, embeddings, f"{title}.txt", content.encode("utf-8"),
                        semantic=semantic, source_url=source_url,
                    )
                if created:
                    documents[document_id] = source_url
                    st.session_state.rag_citations = []
                    st.success("Indexed the website.")
                else:
                    st.info("This website and text are already indexed.")
            except ValueError as error:
                st.error(str(error))
            except Exception as error:
                LOGGER.warning("Website indexing failed (%s)", type(error).__name__)
                st.error("Could not index the website. Check OpenAI and Tavily access and try again.")

    selected = st.selectbox(
        "Search scope",
        [None, *documents],
        format_func=lambda value: f"{documents[value]} ({value[:8]})" if value else "All indexed documents",
    )
    if st.button("Delete selected document", disabled=selected is None):
        try:
            with closing(open_workspace()) as store:
                delete_document(store, selected)
            del documents[selected]
            st.session_state.rag_citations = []
            st.rerun()
        except Exception as error:
            LOGGER.warning("Document deletion failed (%s)", type(error).__name__)
            st.error("Could not delete the document. Try again.")

    query = st.text_input("Search your documents", max_chars=2000)
    with st.expander("Retrieval settings"):
        mode = st.selectbox("Ranking method", ["Vector", "Keyword", "Hybrid"])
        page_filter = st.number_input("PDF page number", min_value=1, value=None, step=1)
        adaptive = st.checkbox("Retry weak matches")
        rewrite = st.checkbox("Allow OpenAI to rewrite the question", disabled=not adaptive)
        rerank = st.checkbox("Rerank passages with the local cross-encoder")


    search_settings = (query, selected, mode, page_filter, adaptive, adaptive and rewrite, rerank)
    if st.button("Find passages", disabled=not documents or not query.strip()):
        st.session_state.rag_citations = []
        st.session_state.rag_search_notes = []
        try:
            with st.spinner("Searching documents"), closing(open_workspace()) as store:
                result, score_label = document_research(
                    store,
                    create_embeddings() if mode != "Keyword" else None,
                    query,
                    mode=mode,
                    document_id=selected,
                    page=page_filter,
                    adaptive=adaptive,
                    rewrite=rewrite_query if adaptive and rewrite else None,
                    rerank=rerank_hits if rerank else None,
                )
            st.session_state.rag_citations = aggregate_evidence([result]).citations
            st.session_state.rag_last_search = search_settings
            st.session_state.rag_score_label = score_label
            st.session_state.rag_search_notes = result.notes
        except ValueError as error:
            st.error(str(error))
        except Exception as error:
            LOGGER.warning("Document retrieval failed (%s)", type(error).__name__)
            st.error("Could not search the index. Check OpenAI access and try again.")

    if st.session_state.get("rag_last_search") != search_settings:
        return
    for note in st.session_state.get("rag_search_notes", []):
        st.info(note)
    for citation in st.session_state.rag_citations:
        for finding in citation.findings:
            page = f", page {finding.page}" if finding.page is not None else ""
            label = st.session_state.rag_score_label
            formatted_score = f"{finding.score:.2f}" if label == "similarity" else f"{finding.score:.4f}"
            st.text(f"[{citation.id}] {finding.title}{page} · {label} {formatted_score}")
            if finding.url:
                st.text(finding.url)
            st.text(finding.excerpt)
