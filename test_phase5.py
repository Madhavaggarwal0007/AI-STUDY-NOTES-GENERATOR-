"""Automated Phase 5 verification suite (Study Modes, Flashcards, Revision Mode, RAG & Regressions)."""

from io import BytesIO
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from src.services.document_processor import process_uploaded_pdf
from src.services.gemini_service import (
    DefinitionItem,
    FlashcardItem,
    FlashcardPayload,
    GeminiEmptyResponseError,
    MCQItem,
    StudyNotesPayload,
    _build_study_notes_prompt,
    generate_flashcards_with_gemini,
    generate_study_notes_with_gemini,
)
from src.services.rag_service import index_document, retrieve_relevant_chunks
from src.services.study_mode_service import (
    build_mode_prompt_instructions,
    get_all_study_modes,
    get_study_mode_spec,
)
from src.services.vector_store import ChromaVectorStore


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def make_text_pdf(pages_text: list[str]) -> bytes:
    """Create a valid in-memory PDF for testing."""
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
    buf = BytesIO()
    writer.write(buf)
    return buf.getvalue()


def _topic_vector(text: str) -> list[float]:
    lower = text.lower()
    if any(k in lower for k in ("cpu", "scheduling", "round robin", "operating system", "process")):
        return [0.95, 0.05, 0.0, 0.0]
    if any(k in lower for k in ("binary search tree", "bst", "inorder", "tree")):
        return [0.05, 0.95, 0.0, 0.0]
    if any(k in lower for k in ("photosynthesis", "chlorophyll")):
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 0.0, 0.0, 1.0]


def _make_flashcard_payload(topic: str, count: int) -> FlashcardPayload:
    cards = [
        FlashcardItem(
            question=f"{topic} Concept Question {i}",
            answer=f"Concise answer explaining concept {i} for {topic}.",
            source_page="1",
            source_chunk=0,
        )
        for i in range(1, count + 1)
    ]
    return FlashcardPayload(topic=topic, cards=cards)


def _make_notes_payload(summary: str = "# Quick Summary\nConcise grounded note.") -> StudyNotesPayload:
    return StudyNotesPayload(
        summary=summary,
        key_concepts=["**Key Concept:** Grounded concept."],
        definitions=[DefinitionItem(term="Time Quantum", definition="Fixed CPU slice in Round Robin.")],
        examples=["Worked scheduling queue example."],
        revision_questions=["Explain how Round Robin avoids starvation."],
        mcqs=[
            MCQItem(
                question="Which scheduling algorithm uses a time quantum?",
                options=["A) Round Robin", "B) FCFS", "C) SJF", "D) LIFO"],
                answer="A",
                explanation="Round Robin rotates ready processes every time quantum.",
            )
        ],
    )


def _mock_gemini_client_router(*, requested_flashcard_count: int = 10):
    """Build a mock genai.Client handler supporting both embed_content and generate_content."""
    def _embed(*, model, contents, config=None):
        items = contents if isinstance(contents, list) else [contents]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=_topic_vector(str(item))) for item in items]
        )

    def _generate(*, model, contents, config=None):
        schema = getattr(config, "response_schema", None)
        if schema is FlashcardPayload:
            return SimpleNamespace(
                parsed=_make_flashcard_payload("CPU Scheduling", requested_flashcard_count),
                text="",
            )
        return SimpleNamespace(parsed=_make_notes_payload(), text="")

    return _embed, _generate


def run_all_tests() -> None:
    os.environ["GEMINI_API_KEY"] = ""

    # TEST 1: Study mode definitions load correctly
    modes = get_all_study_modes()
    mode_names = [m.display_name for m in modes]
    assert mode_names == [
        "Quick Revision",
        "Detailed Notes",
        "Exam Focused",
        "Simple Explanation",
        "Flashcards",
    ]
    assert get_study_mode_spec("FLASHCARDS").is_flashcard_mode is True
    print("PASS TEST 1: Study mode definitions load correctly")

    # TEST 2: Quick Revision prompt is correct
    qr_prompt = _build_study_notes_prompt(
        topic="CPU Scheduling",
        study_material="Round Robin uses a fixed time quantum.",
        note_style="Quick Revision",
        selected_outputs=["Summary", "Key Concepts"],
    )
    assert "# Quick Summary" in qr_prompt
    assert "# Must Remember" in qr_prompt
    assert "# 60-Second Recap" in qr_prompt
    print("PASS TEST 2: Quick Revision prompt verified")

    # TEST 3: Detailed Notes prompt is correct
    dn_prompt = _build_study_notes_prompt(
        topic="CPU Scheduling",
        study_material="Round Robin uses a fixed time quantum.",
        note_style="Detailed Notes",
        selected_outputs=["Summary", "Key Concepts"],
    )
    assert "## Overview" in dn_prompt
    assert "## Core Concepts" in dn_prompt
    assert "## Key Takeaways" in dn_prompt
    print("PASS TEST 3: Detailed Notes prompt verified")

    # TEST 4: Exam Focused prompt avoids guaranteed-exam claims
    ef_prompt = _build_study_notes_prompt(
        topic="CPU Scheduling",
        study_material="Round Robin uses a fixed time quantum.",
        note_style="Exam Focused",
        selected_outputs=["Summary", "Revision Questions"],
    )
    assert "# Exam Overview" in ef_prompt
    assert "Potential Revision Questions" in ef_prompt
    assert "Never claim or imply that any generated question is guaranteed" in ef_prompt
    assert "will come in the exam" not in ef_prompt.lower()
    print("PASS TEST 4: Exam Focused prompt avoids guaranteed-exam claims")

    # TEST 5: Simple Explanation prompt uses beginner-friendly instructions
    se_prompt = _build_study_notes_prompt(
        topic="Binary Search Trees",
        study_material="",
        note_style="Simple Explanation",
        selected_outputs=["Summary", "Examples"],
    )
    assert "# Simple Explanation" in se_prompt
    assert "# Real-World Analogy" in se_prompt
    assert "beginner-friendly" in se_prompt.lower()
    assert "Avoid unnecessary jargon" in se_prompt
    print("PASS TEST 5: Simple Explanation prompt verified")

    # TEST 6: Flashcard structured schema validation works
    with patch("google.genai.Client") as mock_client:
        mock_client.return_value.models.generate_content.return_value = SimpleNamespace(
            parsed=None, text="   "
        )
        try:
            generate_flashcards_with_gemini(
                topic="CPU Scheduling",
                study_material="Round Robin",
                card_count=5,
                api_key="dummy-key",
            )
            raise AssertionError("Expected GeminiEmptyResponseError")
        except GeminiEmptyResponseError:
            pass
    print("PASS TEST 6: Flashcard structured schema validation handles empty/malformed output")

    # TEST 7, 8, 9: 5, 10, and 20 flashcards generation
    for count in (5, 10, 20):
        with patch("google.genai.Client") as mock_client:
            mock_client.return_value.models.generate_content.return_value = SimpleNamespace(
                parsed=_make_flashcard_payload("CPU Scheduling", count),
                text="",
            )
            deck = generate_flashcards_with_gemini(
                topic="CPU Scheduling",
                study_material="Round Robin uses time quantum.",
                card_count=count,
                api_key="dummy-key",
            )
            assert deck["card_count"] == count and len(deck["cards"]) == count
    print("PASS TEST 7, 8, 9: 5, 10, and 20 flashcards generation verified")

    # TEST 10, 11, 12, 13, 14, 15: Flashcard UI interactions (Prev/Next, Show Answer, Know, Review Again, Shuffle, Regenerate)
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    assert not at.exception

    at.button("nav_Revision Mode").click().run()
    at.radio("rev_format_choice").set_value("Flashcards").run()
    assert not at.exception
    assert len(at.session_state["flashcards"]) >= 5
    initial_order = [c["id"] for c in at.session_state["flashcards"]]

    # TEST 11: Show Answer
    assert at.session_state["flashcard_show_answer"] is False
    at.button("rev_fc_show_answer_btn").click().run()
    assert at.session_state["flashcard_show_answer"] is True

    # TEST 12: I Know This (also advances to card 2)
    at.button("rev_fc_know_btn").click().run()
    assert len(at.session_state["flashcards_known"]) == 1
    assert at.session_state["flashcard_index"] == 1

    # TEST 13: Show Answer + Review Again
    at.button("rev_fc_show_answer_btn").click().run()
    at.button("rev_fc_review_btn").click().run()
    assert len(at.session_state["flashcards_review"]) == 1
    assert at.session_state["flashcard_index"] == 2

    # TEST 10: Previous / Next navigation
    at.button("rev_fc_prev_btn").click().run()
    assert at.session_state["flashcard_index"] == 1
    at.button("rev_fc_next_btn").click().run()
    assert at.session_state["flashcard_index"] == 2

    # TEST 14: Shuffle works
    at.button("rev_fc_shuffle_btn").click().run()
    shuffled_order = [c["id"] for c in at.session_state["flashcards"]]
    assert shuffled_order != initial_order
    assert at.session_state["flashcard_index"] == 0

    # TEST 15: Regenerate resets progress
    at.button("rev_fc_regen_btn").click().run()
    assert at.session_state["flashcards_known"] == []
    assert at.session_state["flashcards_review"] == []
    assert at.session_state["flashcard_index"] == 0
    assert at.session_state["flashcard_show_answer"] is False
    print("PASS TEST 10–15: Flashcard navigation, Show Answer, Know, Review, Shuffle, Regenerate")

    # TEST 20 & 24: Demo Mode without API key + all 7 navigation views
    at.button("nav_Generate Notes").click().run()
    at.radio("studio_note_style").set_value("Flashcards").run()
    # Verify standard Output Options hidden & Number of Flashcards shown
    assert not any(ms.key == "studio_output_options" for ms in at.multiselect)
    assert any(r.key == "studio_flashcard_count" for r in at.radio)

    at.text_input("studio_topic").input("Deadlocks").run()
    at.button("studio_generate_btn").click().run()
    assert not at.exception
    assert at.session_state["flashcards_source"]["mode_label"] == "Demo Generated Content"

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
    print("PASS TEST 20 & 24: Demo Mode and all 7 navigation views")

    # TEST 16, 17, 18, 19, 21, 22, 23: RAG-grounded Flashcards & Quick Revision, Manual, Topic-only, PDF A/B isolation
    pdf_os = make_text_pdf(
        [
            "CPU Scheduling selects the next ready process for execution.",
            "Round Robin scheduling uses a fixed time quantum.",
        ]
    )
    pdf_bst = make_text_pdf(
        [
            "A Binary Search Tree stores smaller keys on the left subtree.",
            "Inorder traversal of a BST yields sorted keys.",
        ]
    )

    os.environ["GEMINI_API_KEY"] = "dummy-phase5-key"
    ui_store = ChromaVectorStore(collection_name="test_phase5_rag", in_memory=True)
    embed_fn, gen_fn = _mock_gemini_client_router(requested_flashcard_count=10)

    try:
        with (
            patch("src.services.rag_service.get_default_vector_store", return_value=ui_store),
            patch("google.genai.Client") as mock_genai_client,
        ):
            mock_genai_client.return_value.models.embed_content.side_effect = embed_fn
            mock_genai_client.return_value.models.generate_content.side_effect = gen_fn

            at_ai = AppTest.from_file(APP_PATH, default_timeout=20)
            at_ai.run()

            # TEST 19: Topic-only generation (no PDF, no manual text)
            at_ai.button("nav_Generate Notes").click().run()
            at_ai.text_input("studio_topic").input("Binary Search Trees").run()
            at_ai.radio("studio_note_style").set_value("Simple Explanation").run()
            at_ai.button("studio_generate_btn").click().run()
            assert not at_ai.exception
            topic_note = at_ai.session_state["latest_generated_note"]
            assert topic_note["source_type"] == "AI Generated"
            assert topic_note["rag_used"] is False

            # TEST 18: Manual Study Material works
            at_ai.text_area("studio_material").input("Inorder traversal visits left, root, right.").run()
            at_ai.button("studio_generate_btn").click().run()
            assert not at_ai.exception
            manual_note = at_ai.session_state["latest_generated_note"]
            assert manual_note["source_type"] == "From Manual Study Material"

            # Upload PDF A (Operating Systems) -> RAG Index
            at_ai.button("nav_Upload Material").click().run()
            at_ai.file_uploader("material_library_uploader_0").upload(
                "Operating_Systems.pdf", pdf_os, mime_type="application/pdf"
            ).run()
            at_ai.button("use_pdf_for_notes_btn").click().run()
            assert at_ai.session_state["rag_index_ready"] is True

            # TEST 17 & 21: RAG-grounded Quick Revision + Source Context Used
            at_ai.text_input("studio_topic").input("CPU Scheduling").run()
            at_ai.text_area("studio_material").set_value("").run()
            at_ai.radio("studio_note_style").set_value("Quick Revision").run()
            at_ai.button("studio_generate_btn").click().run()
            assert not at_ai.exception
            qr_note = at_ai.session_state["latest_generated_note"]
            assert qr_note["rag_used"] is True
            assert qr_note["source_type"] == "Grounded in Uploaded Material"
            assert any("Source Context Used" in e.label for e in at_ai.expander)

            # TEST 16: RAG-grounded Flashcards (10 cards)
            at_ai.radio("studio_note_style").set_value("Flashcards").run()
            at_ai.radio("studio_flashcard_count").set_value(10).run()
            at_ai.button("studio_generate_btn").click().run()
            assert not at_ai.exception
            assert len(at_ai.session_state["flashcards"]) == 10
            fc_src = at_ai.session_state["flashcards_source"]
            assert fc_src["rag_used"] is True
            assert fc_src["source_type"] == "Grounded in Uploaded Material"
            assert fc_src["source_label"] == "Operating_Systems.pdf"
            fc_prompt = mock_genai_client.return_value.models.generate_content.call_args.kwargs["contents"]
            assert "SOURCE CONTEXT" in fc_prompt
            assert "[Source: Operating_Systems.pdf" in fc_prompt

            # TEST 22 & 23: Switch PDF A -> PDF B and verify isolated RAG retrieval
            doc_os = process_uploaded_pdf("Operating_Systems.pdf", pdf_os)
            doc_bst = process_uploaded_pdf("Data_Structures.pdf", pdf_bst)
            index_document(doc_bst, vector_store=ui_store, api_key="dummy-phase5-key")
            ret_bst = retrieve_relevant_chunks(
                document_hash=doc_bst.document_hash,
                topic="Binary Search Tree",
                note_style="Simple Explanation",
                selected_outputs=["Summary"],
                source_filename=doc_bst.filename,
                vector_store=ui_store,
                api_key="dummy-phase5-key",
            )
            assert ret_bst.has_relevant_context
            assert all(c.document_hash == doc_bst.document_hash for c in ret_bst.chunks)
            assert all(c.document_hash != doc_os.document_hash for c in ret_bst.chunks)
    finally:
        os.environ["GEMINI_API_KEY"] = ""

    print("PASS TEST 16, 17, 18, 19, 21, 22, 23: RAG Flashcards, Quick Revision, Manual, Topic-only, Isolation")
    print("ALL_PHASE5_TESTS_PASSED")


if __name__ == "__main__":
    run_all_tests()
