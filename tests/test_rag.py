from contextlib import closing
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from docx import Document
from langchain_core.embeddings import Embeddings
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from qdrant_client import QdrantClient
from streamlit.testing.v1 import AppTest

from rag import chunk_document, delete_document, index_document, load_document, retrieve

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


class TopicEmbeddings(Embeddings):
    def embed_query(self, text):
        return [1.0, 0.0] if "solar" in text.lower() else [0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


def test_docx_and_text_loading():
    document = Document()
    document.add_paragraph("Wind generation")
    buffer = BytesIO()
    document.save(buffer)
    assert load_document("wind.docx", buffer.getvalue()) == [(None, "Wind generation")]
    assert load_document("solar.TXT", "Solar energy".encode("utf-8-sig")) == [(None, "Solar energy")]


def test_pdf_page_number_and_no_text():
    writer = PdfWriter()
    writer.add_blank_page(200, 200)
    buffer = BytesIO()
    writer.write(buffer)
    with pytest.raises(ValueError, match="OCR"):
        load_document("scan.pdf", buffer.getvalue())

    page = writer.add_blank_page(200, 200)
    page[NameObject("/Resources")] = DictionaryObject({
        NameObject("/Font"): DictionaryObject({
            NameObject("/F1"): DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }),
        }),
    })
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 10 100 Td (Solar energy) Tj ET")
    page[NameObject("/Contents")] = stream
    buffer = BytesIO()
    writer.write(buffer)
    assert load_document("solar.pdf", buffer.getvalue()) == [(2, "Solar energy")]


@pytest.mark.parametrize(("name", "data"), [
    ("a.exe", b"solar"), ("a.txt", b""), ("a.txt", b"   "),
    ("a.txt", b"\xff"), ("a.pdf", b"broken"), ("a.txt", b"a" * (10 * 1024 * 1024 + 1)),
])
def test_invalid_uploads(name, data):
    with pytest.raises(ValueError):
        load_document(name, data)


def test_chunking_keeps_page_and_unique_ids():
    chunks = chunk_document("notes.pdf", "document", [(3, "x" * 1100), (4, "Second page")])
    assert [chunk["page"] for chunk in chunks] == [3, 3, 4]
    assert len({chunk["chunk_id"] for chunk in chunks}) == 3
    assert len(chunks[0]["text"]) == 1000
    assert len(chunks[1]["text"]) == 300


def test_persistent_search_filter_duplicate_delete_and_isolation(tmp_path):
    embeddings = TopicEmbeddings()
    path = str(tmp_path / "workspace")
    with closing(QdrantClient(path=path)) as store:
        solar, created = index_document(store, embeddings, "solar.txt", b"Solar power")
        assert created
        assert index_document(store, embeddings, "renamed.txt", b"Solar power") == (solar, False)
        wind, created = index_document(store, embeddings, "wind.txt", b"Wind power")
        assert created

    with closing(QdrantClient(path=path)) as store:
        results = retrieve(store, embeddings, "solar")
        assert [hit["filename"] for hit, _ in results] == ["solar.txt", "wind.txt"]
        assert results[0][0]["text"] == "Solar power"
        assert [hit["document_id"] for hit, _ in retrieve(store, embeddings, "solar", document_id=wind)] == [wind]
        with closing(QdrantClient(path=str(tmp_path / "other"))) as other:
            assert retrieve(other, embeddings, "solar", document_id=solar) == []
        delete_document(store, solar)
        assert retrieve(store, embeddings, "solar", document_id=solar) == []


def test_streamlit_document_mode_opens_without_api_keys(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    app = AppTest.from_file(APP_PATH).run()
    assert not app.exception
    app.radio[0].set_value("Documents").run()
    assert not app.exception
    assert app.get("file_uploader")[0].label == "Upload documents"
    other = AppTest.from_file(APP_PATH).run()
    other.radio[0].set_value("Documents").run()
    assert other.session_state["rag_workspace_id"] != app.session_state["rag_workspace_id"]


def test_streamlit_indexes_searches_and_deletes_a_document(monkeypatch, tmp_path):
    import document_research

    upload = SimpleNamespace(name="solar.txt", getvalue=lambda: b"Solar panels generate electricity.")
    monkeypatch.setattr(document_research, "STORE_ROOT", tmp_path)
    monkeypatch.setattr(document_research.st, "file_uploader", lambda *args, **kwargs: [upload])
    monkeypatch.setattr(document_research, "create_embeddings", TopicEmbeddings)

    app = AppTest.from_file(APP_PATH).run()
    app.radio[0].set_value("Documents").run()
    next(button for button in app.button if button.label == "Index documents").click().run()
    assert not app.exception and not app.error
    assert app.success[0].value == "Indexed solar.txt."

    next(item for item in app.text_input if item.label == "Search your documents").set_value("How do solar panels work?").run()
    next(button for button in app.button if button.label == "Find passages").click().run()
    assert not app.exception and not app.error
    assert [element.value for element in app.text] == [
        "[1] solar.txt · similarity 1.00", "Solar panels generate electricity.",
    ]

    next(control for control in app.selectbox if control.label == "Ranking method").set_value("Hybrid").run()
    assert not app.text
    next(button for button in app.button if button.label == "Find passages").click().run()
    assert not app.exception and not app.error
    assert "fusion score" in app.text[0].value
    assert app.text[1].value == "Solar panels generate electricity."

    document_id = next(iter(app.session_state["rag_documents"]))
    app.selectbox[0].set_value(document_id).run()
    next(button for button in app.button if button.label == "Delete selected document").click().run()
    assert not app.exception and not app.error
    assert not app.session_state["rag_documents"]
    assert not app.text


def test_streamlit_workspace_worker_runs_without_thread_local_session_state(monkeypatch, tmp_path):
    import document_research
    import pipeline
    from evidence import ResearchResult, aggregate_evidence
    from research_execution import run_tasks
    from state import ResearchTask

    upload = SimpleNamespace(name="solar.txt", getvalue=lambda: b"Solar panels generate electricity.")
    monkeypatch.setattr(document_research, "STORE_ROOT", tmp_path)
    monkeypatch.setattr(document_research.st, "file_uploader", lambda *args, **kwargs: [upload])
    monkeypatch.setattr(document_research, "create_embeddings", TopicEmbeddings)

    def supervised_report(topic, *, mode, document_worker, progress):
        tasks = [
            ResearchTask(worker="documents", query=topic),
            ResearchTask(worker="web", query="parallel test placeholder"),
        ]
        runs = run_tasks(
            tasks,
            {"documents": document_worker, "web": lambda query: ResearchResult("web", query)},
            max_concurrency=2,
        )
        assert runs[0].result.findings[0].excerpt == "Solar panels generate electricity."
        return {
            "report": "Report from captured workspace",
            "feedback": "Offline review",
            "research_round": 1,
            "evidence": aggregate_evidence([run.result for run in runs]),
            "decisions": [],
            "attempted": tasks,
        }

    monkeypatch.setattr(pipeline, "run_research_pipeline", supervised_report)
    app = AppTest.from_file(APP_PATH).run()
    app.radio[0].set_value("Documents").run()
    next(button for button in app.button if button.label == "Index documents").click().run()
    next(element for element in app.text_input if element.label == "Research topic").set_value("Solar panels").run()
    next(button for button in app.button if button.label == "Run").click().run()

    assert not app.exception and not app.error
    assert any(element.value == "Report from captured workspace" for element in app.markdown)


def test_streamlit_indexes_website_and_displays_source_url(monkeypatch, tmp_path):
    import document_research

    website = "https://example.org/solar"
    monkeypatch.setattr(document_research, "STORE_ROOT", tmp_path)
    monkeypatch.setattr(document_research, "create_embeddings", TopicEmbeddings)
    monkeypatch.setattr(document_research, "extract_website", lambda url: (website, "Solar panels generate electricity."))
    app = AppTest.from_file(APP_PATH).run()
    app.radio[0].set_value("Documents").run()
    next(item for item in app.text_input if item.label == "Website URL").set_value(website).run()
    next(button for button in app.button if button.label == "Index website").click().run()

    assert not app.exception and not app.error
    assert "Indexed the website" in app.success[0].value
    next(item for item in app.text_input if item.label == "Search your documents").set_value("Solar").run()
    next(button for button in app.button if button.label == "Find passages").click().run()
    assert not app.exception and not app.error
    assert website in [item.value for item in app.text]
