"""Automated Phase 4 verification suite (RAG, Embeddings, ChromaDB, and Phase 1-3 regressions)."""

from io import BytesIO
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from google.genai import errors as genai_errors
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from src.config import MAX_GEMINI_SOURCE_CHARS, MAX_PDF_SIZE_MB
from src.services.document_processor import (
    PDFProcessingError,
    compute_document_hash,
    process_uploaded_pdf,
)
from src.services.embedding_service import (
    EmbeddingAPIError,
    EmbeddingAuthError,
    EmbeddingConfigError,
    EmbeddingEmptyResponseError,
    EmbeddingModelError,
    EmbeddingRateLimitError,
    embed_document_chunks,
    embed_query,
)
from src.services.gemini_service import (
    DefinitionItem,
    MCQItem,
    StudyNotesPayload,
)
from src.services.rag_service import index_document, retrieve_relevant_chunks
from src.services.text_chunker import chunk_document_pages
from src.services.vector_store import ChromaVectorStore


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def make_text_pdf(pages_text: list[str], encrypt_pwd: str | None = None) -> bytes:
    """Build a valid in-memory PDF for deterministic testing."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            font_ref = writer._add_object(font_dict)
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
            )
            safe = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if encrypt_pwd is not None:
        writer.encrypt(encrypt_pwd)
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _topic_vector(text: str) -> list[float]:
    """Deterministic unit-like semantic vector for mocking embeddings by domain topic."""
    lower = text.lower()
    if any(k in lower for k in ("cpu", "scheduling", "round robin", "operating system", "deadlock", "process")):
        return [0.95, 0.05, 0.0, 0.0]
    if any(k in lower for k in ("neural", "backpropagation", "gradient", "deep learning")):
        return [0.05, 0.95, 0.0, 0.0]
    if any(k in lower for k in ("photosynthesis", "chlorophyll", "plant", "botany")):
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 0.0, 0.0, 1.0]


def _mock_embed_content(*, model, contents, config=None):
    items = contents if isinstance(contents, list) else [contents]
    return SimpleNamespace(
        embeddings=[SimpleNamespace(values=_topic_vector(str(item))) for item in items]
    )


def _sample_gemini_payload(summary_text: str = "Grounded summary.") -> StudyNotesPayload:
    return StudyNotesPayload(
        summary=summary_text,
        key_concepts=["**Core Idea:** Derived directly from retrieved chunks."],
        definitions=[DefinitionItem(term="Scheduling", definition="Allocating CPU time to ready processes.")],
        examples=["Round Robin assigns a fixed time quantum per process."],
        revision_questions=["Explain how Round Robin avoids starvation."],
        mcqs=[
            MCQItem(
                question="What does Round Robin scheduling use?",
                options=["A) Fixed time quantum", "B) Random priority", "C) No queue", "D) Disk paging"],
                answer="A",
                explanation="Round Robin rotates ready processes using a fixed time quantum.",
            )
        ],
    )


def run_all_tests() -> None:
    os.environ["GEMINI_API_KEY"] = ""

    # TEST 1, 2, 3: Chunking, overlap, and page/source metadata
    long_p1 = " ".join(
        [f"Paragraph one sentence {i} explains CPU scheduling queues and turnaround time." for i in range(18)]
    )
    long_p2 = " ".join(
        [f"Paragraph two sentence {i} covers Round Robin time quantum and context switching." for i in range(18)]
    )
    chunks = chunk_document_pages(
        page_texts=[long_p1, long_p2],
        source_filename="os_notes.pdf",
        document_hash="hash_os_001",
        chunk_size=350,
        chunk_overlap=80,
    )
    assert len(chunks) >= 4, "TEST 1 failed: expected multiple chunks"
    assert chunks[0].source_filename == "os_notes.pdf"
    assert chunks[0].page_number == 1
    assert any(c.page_number == 2 or "2" in c.page_range for c in chunks)
    # Overlap check: trailing tokens of chunk 0 appear at start of chunk 1
    last_words = chunks[0].text.split()[-4:]
    assert any(w in chunks[1].text for w in last_words), "TEST 2 failed: expected overlap"
    assert all(c.chunk_id == f"hash_os_001_{c.chunk_index}" for c in chunks)
    print("PASS TEST 1, 2, 3: Chunking, overlap, and page/source metadata")

    # TEST 4: Document hash is deterministic
    pdf_a_bytes = make_text_pdf(
        [
            "CPU Scheduling allocates processor time to processes in the ready queue.",
            "Round Robin scheduling uses a fixed time quantum to ensure fairness.",
        ]
    )
    pdf_b_bytes = make_text_pdf(
        [
            "Neural networks consist of interconnected layers with ReLU activations.",
            "Backpropagation applies the chain rule to update network weights.",
        ]
    )
    h1 = compute_document_hash(pdf_a_bytes)
    h2 = compute_document_hash(pdf_a_bytes)
    h3 = compute_document_hash(pdf_b_bytes)
    assert h1 == h2 and h1 != h3
    print("PASS TEST 4: Deterministic document hash")

    # TEST 6 & 7: Embedding service success & error handling
    with patch("src.services.embedding_service.genai.Client") as mock_client:
        mock_client.return_value.models.embed_content.side_effect = _mock_embed_content
        doc_vecs = embed_document_chunks(
            ["CPU scheduling ready queue", "Backpropagation gradient descent"],
            title="notes.pdf",
            api_key="dummy-key",
        )
        q_vec = embed_query("CPU scheduling", api_key="dummy-key")
        assert len(doc_vecs) == 2 and len(q_vec) == 4
        # Verify task types were passed
        calls = mock_client.return_value.models.embed_content.call_args_list
        assert calls[0].kwargs["config"].task_type == "RETRIEVAL_DOCUMENT"
        assert calls[1].kwargs["config"].task_type == "RETRIEVAL_QUERY"

    try:
        embed_query("CPU scheduling", api_key="")
        raise AssertionError("Expected EmbeddingConfigError")
    except EmbeddingConfigError:
        pass

    def make_api_err(code: int, msg: str) -> genai_errors.APIError:
        return genai_errors.APIError(code, {"error": {"message": msg, "status": "ERR"}})

    for err, expected in [
        (make_api_err(401, "API_KEY_INVALID"), EmbeddingAuthError),
        (make_api_err(404, "model not found"), EmbeddingModelError),
        (make_api_err(429, "RESOURCE_EXHAUSTED quota"), EmbeddingRateLimitError),
        (ConnectionError("offline"), EmbeddingAPIError),
    ]:
        with patch("src.services.embedding_service.genai.Client") as mock_client:
            mock_client.return_value.models.embed_content.side_effect = err
            try:
                embed_query("CPU scheduling", api_key="dummy-secret-xyz")
                raise AssertionError(f"Expected {expected}")
            except expected as caught:
                assert "dummy-secret-xyz" not in str(caught)

    with patch("src.services.embedding_service.genai.Client") as mock_client:
        mock_client.return_value.models.embed_content.return_value = SimpleNamespace(embeddings=[])
        try:
            embed_query("CPU scheduling", api_key="dummy-key")
            raise AssertionError("Expected EmbeddingEmptyResponseError")
        except EmbeddingEmptyResponseError:
            pass
    print("PASS TEST 6 & 7: Embedding service success and error handling")

    # TEST 5, 8, 9, 10, 15, 16: ChromaDB indexing, deduplication, semantic retrieval, isolation, unrelated topic
    store = ChromaVectorStore(collection_name="test_phase4_rag", in_memory=True)
    doc_a = process_uploaded_pdf("OS_Notes.pdf", pdf_a_bytes)
    doc_b = process_uploaded_pdf("ML_Notes.pdf", pdf_b_bytes)

    with patch("src.services.embedding_service.genai.Client") as mock_client:
        mock_client.return_value.models.embed_content.side_effect = _mock_embed_content
        idx1 = index_document(doc_a, vector_store=store, api_key="dummy-key")
        assert not idx1.reused_existing and idx1.chunk_count >= 1
        assert store.get_document_chunk_count(doc_a.document_hash) == idx1.chunk_count

        # TEST 5: Same PDF uploaded again is NOT re-indexed
        mock_client.return_value.models.embed_content.reset_mock()
        idx1_repeat = index_document(doc_a, vector_store=store, api_key="dummy-key")
        assert idx1_repeat.reused_existing is True
        assert mock_client.return_value.models.embed_content.call_count == 0

        # Index PDF B in the same collection
        idx_b = index_document(doc_b, vector_store=store, api_key="dummy-key")
        assert not idx_b.reused_existing and idx_b.chunk_count >= 1

        # TEST 9 & 10: Query PDF A returns only PDF A chunks
        ret_a = retrieve_relevant_chunks(
            document_hash=doc_a.document_hash,
            topic="CPU Scheduling",
            note_style="Exam Focused",
            selected_outputs=["Key Concepts", "Definitions"],
            source_filename=doc_a.filename,
            vector_store=store,
            api_key="dummy-key",
        )
        assert ret_a.has_relevant_context and len(ret_a.chunks) >= 1
        assert all(c.document_hash == doc_a.document_hash for c in ret_a.chunks)
        assert "[Source: OS_Notes.pdf" in ret_a.context_text

        # TEST 16: Query PDF B returns only PDF B chunks (no PDF A leakage)
        ret_b = retrieve_relevant_chunks(
            document_hash=doc_b.document_hash,
            topic="Backpropagation",
            note_style="Detailed Notes",
            selected_outputs=["Summary"],
            source_filename=doc_b.filename,
            vector_store=store,
            api_key="dummy-key",
        )
        assert ret_b.has_relevant_context
        assert all(c.document_hash == doc_b.document_hash for c in ret_b.chunks)

        # TEST 15: Unrelated topic ("Photosynthesis") on OS PDF is blocked
        ret_unrelated = retrieve_relevant_chunks(
            document_hash=doc_a.document_hash,
            topic="Photosynthesis",
            note_style="Quick Revision",
            selected_outputs=["Summary"],
            source_filename=doc_a.filename,
            vector_store=store,
            api_key="dummy-key",
        )
        assert ret_unrelated.has_relevant_context is False
        assert ret_unrelated.chunks == []
    print("PASS TEST 5, 8, 9, 10, 15, 16: ChromaDB, deduplication, isolation, unrelated topic")

    # TEST 20: Existing Phase 3 PDF extraction safety tests
    try:
        process_uploaded_pdf("blank.pdf", make_text_pdf([""]))
        raise AssertionError("Expected scanned/no-text PDF error")
    except PDFProcessingError as exc:
        assert "OCR is not implemented" in str(exc)

    try:
        process_uploaded_pdf("bad.pdf", b"%PDF-1.4\ncorrupt")
        raise AssertionError("Expected corrupted PDF error")
    except PDFProcessingError:
        pass

    try:
        oversized = b"%PDF-1.4\n" + b"0" * (MAX_PDF_SIZE_MB * 1024 * 1024 + 512)
        process_uploaded_pdf("oversized.pdf", oversized)
        raise AssertionError("Expected oversized PDF error")
    except PDFProcessingError:
        pass
    print("PASS TEST 20: Phase 3 PDF extraction tests pass")

    # TEST 13, 17, 18, 19: AppTest with missing API key (PDF upload + Demo Mode + Manual + 7 Views)
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    at.button("nav_Upload Material").click().run()
    at.file_uploader("material_library_uploader_0").upload(
        "OS_Notes.pdf", pdf_a_bytes, mime_type="application/pdf"
    ).run()
    assert not at.exception
    at.button("use_pdf_for_notes_btn").click().run()
    assert not at.exception
    assert at.session_state["active_page"] == "Generate Notes"
    assert at.session_state["rag_index_ready"] is False

    at.text_input("studio_topic").input("CPU Scheduling").run()
    at.button("studio_generate_btn").click().run()
    assert not at.exception
    assert at.session_state["latest_generated_note"]["mode_label"] == "Demo Generated Notes"

    at.button("studio_clear_active_pdf").click().run()
    at.text_input("studio_topic").input("Manual Topic").run()
    at.text_area("studio_material").input("Manual study material text.").run()
    at.button("studio_generate_btn").click().run()
    assert not at.exception
    assert at.session_state["latest_generated_note"]["mode_label"] == "Demo Generated Notes"

    for page in [
        "Dashboard",
        "Generate Notes",
        "Upload Material",
        "Revision Mode",
        "Quiz Generator",
        "Note History",
        "About",
    ]:
        at.button(f"nav_{page}").click().run()
        assert not at.exception, f"View failed: {page}"
    print("PASS TEST 13, 17, 18, 19: Missing API key, Manual, Demo Mode, and 7 views")

    # TEST 11, 12, 14, 15, 16 (UI end-to-end): RAG -> Gemini -> Source Context Used, Switch A->B, Fallback
    os.environ["GEMINI_API_KEY"] = "dummy-key-for-ui"
    ui_store = ChromaVectorStore(collection_name="test_phase4_ui", in_memory=True)
    try:
        with (
            patch("src.services.rag_service.get_default_vector_store", return_value=ui_store),
            patch("google.genai.Client") as mock_genai_client,
        ):
            mock_genai_client.return_value.models.embed_content.side_effect = _mock_embed_content
            mock_genai_client.return_value.models.generate_content.return_value = SimpleNamespace(
                parsed=_sample_gemini_payload(), text=""
            )

            at_rag = AppTest.from_file(APP_PATH, default_timeout=20)
            at_rag.run()
            at_rag.button("nav_Upload Material").click().run()
            at_rag.file_uploader("material_library_uploader_0").upload(
                "OS_Notes.pdf", pdf_a_bytes, mime_type="application/pdf"
            ).run()
            at_rag.button("use_pdf_for_notes_btn").click().run()
            assert not at_rag.exception
            assert at_rag.session_state["rag_index_ready"] is True
            assert at_rag.session_state["rag_chunk_count"] >= 1

            # Unrelated topic in UI should block unsupported generation
            at_rag.text_input("studio_topic").input("Photosynthesis").run()
            at_rag.button("studio_generate_btn").click().run()
            assert mock_genai_client.return_value.models.generate_content.call_count == 0
            assert any("not appear to contain enough relevant" in w.value for w in at_rag.warning)

            # Relevant topic -> Gemini receives SOURCE CONTEXT (not full PDF fallback) & Source Context Used renders
            at_rag.text_input("studio_topic").input("CPU Scheduling").run()
            at_rag.button("studio_generate_btn").click().run()
            assert not at_rag.exception
            assert mock_genai_client.return_value.models.generate_content.call_count == 1
            prompt_sent = mock_genai_client.return_value.models.generate_content.call_args.kwargs["contents"]
            assert "SOURCE CONTEXT" in prompt_sent
            assert "[Source: OS_Notes.pdf" in prompt_sent
            assert "Use the SOURCE CONTEXT as the primary factual basis" in prompt_sent
            note_out = at_rag.session_state["latest_generated_note"]
            assert note_out["rag_used"] is True
            assert len(note_out["rag_sources"]) >= 1
            assert any("Source Context Used" in e.label for e in at_rag.expander)

            # Switch PDF A -> PDF B in UI
            at_rag.button("nav_Upload Material").click().run()
            at_rag.button("upload_clear_active_pdf").click().run()
            nonce = at_rag.session_state["pdf_uploader_nonce"]
            at_rag.file_uploader(f"material_library_uploader_{nonce}").upload(
                "ML_Notes.pdf", pdf_b_bytes, mime_type="application/pdf"
            ).run()
            at_rag.button("use_pdf_for_notes_btn").click().run()
            at_rag.text_input("studio_topic").input("Backpropagation").run()
            at_rag.button("studio_generate_btn").click().run()
            assert not at_rag.exception
            note_b = at_rag.session_state["latest_generated_note"]
            assert all(s["source_filename"] == "ML_Notes.pdf" for s in note_b["rag_sources"])

            # TEST 14: RAG failure fallback uses Phase 3 bounded source safely
            mock_genai_client.return_value.models.embed_content.side_effect = ConnectionError("emb down")
            at_rag.text_input("studio_topic").input("Neural Networks").run()
            at_rag.button("studio_generate_btn").click().run()
            assert not at_rag.exception
            assert any("Fallback processing" in w.value for w in at_rag.warning)
            fallback_note = at_rag.session_state["latest_generated_note"]
            assert fallback_note["rag_used"] is False
            assert fallback_note["mode_label"] == "AI Generated Notes"
    finally:
        os.environ["GEMINI_API_KEY"] = ""

    print("PASS TEST 11, 12, 14 (UI): RAG->Gemini, Source Context Used, Switch A->B, Fallback")
    print("ALL_20_PHASE4_TESTS_PASSED")


if __name__ == "__main__":
    run_all_tests()
