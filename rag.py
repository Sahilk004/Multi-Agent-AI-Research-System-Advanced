"""Load uploaded files and retrieve relevant passages from a local Qdrant index."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from typing import TypedDict
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZipFile

from docx import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from numpy import dot
from numpy.linalg import norm
from pypdf import PdfReader
from qdrant_client import QdrantClient, models
from typing_extensions import NotRequired

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_CHUNKS = 250
COLLECTION = "document_chunks"


class Passage(TypedDict):
    chunk_id: str
    document_id: str
    filename: str
    page: int | None
    text: str
    source_url: NotRequired[str]


def load_document(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Extract text with one-based PDF page numbers."""
    extension = Path(filename).suffix.lower()
    if extension not in {".pdf", ".docx", ".txt"}:
        raise ValueError("Upload a PDF, DOCX, or UTF-8 TXT file.")
    if not data:
        raise ValueError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise ValueError("The upload limit is 10 MB per file.")

    try:
        if extension == ".txt":
            sections = [(None, data.decode("utf-8-sig"))]
        elif extension == ".docx":
            with ZipFile(BytesIO(data)) as archive:
                if sum(item.file_size for item in archive.infolist()) > 30 * 1024 * 1024:
                    raise ValueError("The expanded DOCX exceeds 30 MB.")
            document = Document(BytesIO(data))
            paragraphs = [paragraph.text for paragraph in document.paragraphs]
            for table in document.tables:
                paragraphs.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
            sections = [(None, "\n\n".join(paragraphs))]
        else:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise ValueError("Remove the PDF password before uploading.")
            if len(reader.pages) > 200:
                raise ValueError("The PDF limit is 200 pages.")
            sections = [(number, page.extract_text() or "") for number, page in enumerate(reader.pages, 1)]
    except UnicodeDecodeError:
        raise ValueError("Save the TXT file as UTF-8 and try again.") from None
    except ValueError:
        raise
    except Exception:
        raise ValueError("The document could not be read. Check that it opens and matches its extension.") from None

    sections = [(page, text.strip()) for page, text in sections if text.strip()]
    if not sections:
        if extension == ".pdf":
            raise ValueError("This PDF has no extractable text. Apply OCR before uploading a scanned PDF.")
        raise ValueError("The file has no readable text.")
    return sections


def semantic_sections(
    sections: list[tuple[int | None, str]], embeddings: Embeddings
) -> list[tuple[int | None, str]]:
    """Split at topic changes between adjacent sentences within each page."""
    pages = [(page, re.split(r"(?<=[.!?])\s+", text)) for page, text in sections]
    sentences = [sentence for _, parts in pages for sentence in parts]
    if len(sentences) > 2000:
        raise ValueError("Semantic chunking supports up to 2,000 sentences per document.")
    # Cap each comparison sample. The full text is kept for the final chunks.
    vectors = iter(embeddings.embed_documents([sentence[:1000] for sentence in sentences]))
    groups = []
    for page, parts in pages:
        group = parts[0]
        previous = next(vectors)
        for sentence in parts[1:]:
            current = next(vectors)
            magnitude = norm(previous) * norm(current)
            similarity = dot(previous, current) / magnitude if magnitude else 0
            if similarity < 0.55:
                groups.append((page, group))
                group = sentence
            else:
                group += " " + sentence
            previous = current
        groups.append((page, group))
    return groups


def chunk_document(
    filename: str,
    document_id: str,
    sections: list[tuple[int | None, str]],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Passage]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks: list[Passage] = []
    for page, text in sections:
        for chunk in splitter.split_text(text):
            if len(chunks) == MAX_CHUNKS:
                raise ValueError("This document exceeds 250 chunks. Split it into smaller files.")
            chunks.append({
                "chunk_id": str(uuid5(NAMESPACE_URL, f"{document_id}:{len(chunks)}")),
                "document_id": document_id,
                "filename": filename,
                "page": page,
                "text": chunk,
            })
    return chunks


def document_filter(document_id: str | None = None, page: int | None = None) -> models.Filter | None:
    conditions = []
    if document_id is not None:
        conditions.append(models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)))
    if page is not None:
        conditions.append(models.FieldCondition(key="page", match=models.MatchValue(value=page)))
    return models.Filter(must=conditions) if conditions else None


def index_document(
    store: QdrantClient, embeddings: Embeddings, filename: str, data: bytes, *,
    semantic: bool = False, source_url: str | None = None,
) -> tuple[str, bool]:
    """Return the content hash and whether a new document was indexed."""
    filename = Path(filename).name
    identity = source_url.encode("utf-8") + b"\0" + data if source_url else data
    document_id = sha256(identity).hexdigest()
    exists = store.collection_exists(COLLECTION)
    if exists and store.count(COLLECTION, count_filter=document_filter(document_id)).count:
        return document_id, False

    sections = load_document(filename, data)
    if semantic:
        sections = semantic_sections(sections, embeddings)
    chunks = chunk_document(filename, document_id, sections)
    if source_url:
        for chunk in chunks:
            chunk["source_url"] = source_url
    vectors = embeddings.embed_documents([chunk["text"] for chunk in chunks])
    if len(vectors) != len(chunks) or not vectors or not vectors[0]:
        raise RuntimeError("The embedding provider returned incomplete results.")
    if not exists:
        store.create_collection(
            COLLECTION,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
    points = [
        models.PointStruct(id=chunk["chunk_id"], vector=vector, payload=dict(chunk))
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]
    try:
        store.upsert(COLLECTION, points=points, wait=True)
    except Exception:
        # Local Qdrant may write a batch partially before reporting an error.
        delete_document(store, document_id)
        raise
    return document_id, True


def delete_document(store: QdrantClient, document_id: str) -> None:
    if store.collection_exists(COLLECTION):
        store.delete(COLLECTION, points_selector=models.FilterSelector(filter=document_filter(document_id)), wait=True)


def retrieve(
    store: QdrantClient,
    embeddings: Embeddings,
    query: str,
    *,
    document_id: str | None = None,
    page: int | None = None,
    limit: int = 5,
) -> list[tuple[Passage, float]]:
    if not query.strip() or not store.collection_exists(COLLECTION):
        return []
    results = store.query_points(
        COLLECTION,
        query=embeddings.embed_query(query.strip()),
        query_filter=document_filter(document_id, page),
        limit=limit,
        with_payload=True,
    )
    return [(Passage(**hit.payload), hit.score) for hit in results.points if hit.payload]
