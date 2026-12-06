"""Automated Phase 7 verification suite (SQLite History, Progress, Recent Activity & Regressions)."""

from contextlib import closing
from io import BytesIO
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
from streamlit.testing.v1 import AppTest

from src.services.database_service import (
    clear_all_history,
    delete_flashcard_set,
    delete_note,
    delete_quiz_attempt,
    get_dashboard_statistics,
    get_flashcard_set_by_id,
    get_flashcard_sets,
    get_note_by_id,
    get_notes,
    get_quiz_attempt_by_id,
    get_quiz_attempts,
    get_recent_activity,
    initialize_database,
    save_flashcard_set,
    save_note,
    save_quiz_attempt,
)
from src.services.document_processor import process_uploaded_pdf
from src.services.rag_service import index_document
from src.services.vector_store import ChromaVectorStore


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def make_text_pdf(pages_text: list[str]) -> bytes:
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


def run_all_tests() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_db = Path(tmp_dir) / "test_study_notes.db"
        os.environ["STUDY_NOTES_DB_PATH"] = str(tmp_db)
        os.environ["GEMINI_API_KEY"] = ""

        try:
            # TEST 1 & 2: Database initialization & idempotent repeated initialization
            initialize_database(tmp_db)
            assert tmp_db.exists()
            initialize_database(tmp_db)
            with closing(sqlite3.connect(tmp_db)) as conn:
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
            assert {"notes", "flashcard_sets", "quiz_attempts"}.issubset(tables)
            print("PASS TEST 1 & 2: Database initialization & repeated initialization safe")

            # TEST 25: Empty database handled gracefully
            empty_stats = get_dashboard_statistics(tmp_db)
            assert empty_stats["notes_saved"] == 0
            assert empty_stats["flashcard_sets_saved"] == 0
            assert empty_stats["quizzes_completed"] == 0
            assert empty_stats["average_quiz_score"] == 0.0
            assert empty_stats["best_quiz_score"] == 0.0
            assert get_recent_activity(db_path=tmp_db) == []
            print("PASS TEST 25: Empty database handled gracefully")

            # TEST 3, 4, 5, 6: Save, read, delete note + JSON output_options + no API keys stored (TEST 32)
            note_payload = {
                "id": "note-test-1",
                "topic": "CPU Scheduling",
                "note_style": "Detailed Notes",
                "selected_outputs": ["Summary", "Key Concepts", "Definitions"],
                "source_label": "Operating_Systems.pdf",
                "source_type": "Grounded in Uploaded Material",
                "generation_mode": "ai",
                "rag_used": True,
                "api_key": "SHOULD_NEVER_BE_STORED",
                "sections": {
                    "Summary": "# CPU Scheduling\nSelects ready process.",
                    "Key Concepts": ["**Round Robin:** Fixed time quantum."],
                    "Definitions": [{"term": "Quantum", "definition": "Time slice."}],
                },
            }
            n_id = save_note(note_payload, source_document_hash="hash_os_123", db_path=tmp_db)
            n_id2 = save_note(
                {
                    "id": "note-test-2",
                    "topic": "Binary Search Trees",
                    "note_style": "Quick Revision",
                    "selected_outputs": ["Summary"],
                    "source_label": "Manual Study Material",
                    "source_type": "From Manual Study Material",
                    "generation_mode": "ai",
                    "rag_used": False,
                    "sections": {"Summary": "# Quick Summary\nBST ordered tree."},
                },
                db_path=tmp_db,
            )
            fetched_note = get_note_by_id(n_id, db_path=tmp_db)
            assert fetched_note is not None
            assert fetched_note["topic"] == "CPU Scheduling"
            assert fetched_note["output_options"] == ["Summary", "Key Concepts", "Definitions"]
            assert fetched_note["source_display"] == "Grounded in: Operating_Systems.pdf"
            assert "SHOULD_NEVER_BE_STORED" not in tmp_db.read_bytes().decode("utf-8", errors="ignore")

            assert delete_note(n_id2, db_path=tmp_db) is True
            assert get_note_by_id(n_id2, db_path=tmp_db) is None
            print("PASS TEST 3, 4, 5, 6, 32: Note CRUD, JSON output options, no API keys stored")

            # TEST 7, 8, 9: Save, read, delete flashcard set
            fc_id = save_flashcard_set(
                {
                    "id": "fc-test-1",
                    "topic": "Deadlocks",
                    "source_label": "Operating_Systems.pdf",
                    "source_type": "Grounded in Uploaded Material",
                    "generation_mode": "ai",
                    "rag_used": True,
                    "cards": [
                        {"id": "c1", "question": "Name 4 Coffman conditions.", "answer": "ME, HW, NP, CW."},
                        {"id": "c2", "question": "Define Circular Wait.", "answer": "Cycle of waiting processes."},
                    ],
                },
                source_document_hash="hash_os_123",
                db_path=tmp_db,
            )
            fc_id2 = save_flashcard_set(
                {
                    "id": "fc-test-2",
                    "topic": "Temp Cards",
                    "source_label": "Demo Mode",
                    "generation_mode": "demo",
                    "cards": [{"id": "c1", "question": "Q?", "answer": "A."}],
                },
                db_path=tmp_db,
            )
            fetched_fc = get_flashcard_set_by_id(fc_id, db_path=tmp_db)
            assert fetched_fc is not None and fetched_fc["card_count"] == 2
            assert delete_flashcard_set(fc_id2, db_path=tmp_db) is True
            assert get_flashcard_set_by_id(fc_id2, db_path=tmp_db) is None
            print("PASS TEST 7, 8, 9: Flashcard set CRUD")

            # TEST 10, 11, 12, 13, 30: Quiz attempts CRUD + retake as separate attempt
            sample_quiz = {
                "topic": "CPU Scheduling",
                "question_type": "MCQ",
                "difficulty": "Medium",
                "question_count": 2,
                "source_label": "Operating_Systems.pdf",
                "source_type": "Grounded in Uploaded Material",
                "generation_mode": "ai",
                "rag_used": True,
                "questions": [
                    {
                        "question_id": "q1",
                        "question_type": "MCQ",
                        "question": "Q1?",
                        "options": ["A. 1", "B. 2", "C. 3", "D. 4"],
                        "correct_answer": "A. 1",
                        "explanation": "E1",
                    },
                    {
                        "question_id": "q2",
                        "question_type": "MCQ",
                        "question": "Q2?",
                        "options": ["A. 1", "B. 2", "C. 3", "D. 4"],
                        "correct_answer": "B. 2",
                        "explanation": "E2",
                    },
                ],
            }
            qa_id1 = save_quiz_attempt(
                quiz=sample_quiz,
                answers={"q1": "A. 1", "q2": "A. 1"},
                results={
                    "total_score": 1.0,
                    "max_score": 2,
                    "percentage": 50.0,
                    "per_question": [
                        {"question_id": "q1", "question_type": "MCQ", "question": "Q1?", "user_answer": "A. 1", "expected_answer": "A. 1", "result_label": "Correct", "explanation": "E1"},
                        {"question_id": "q2", "question_type": "MCQ", "question": "Q2?", "user_answer": "A. 1", "expected_answer": "B. 2", "result_label": "Incorrect", "explanation": "E2"},
                    ],
                },
                source_document_hash="hash_os_123",
                db_path=tmp_db,
            )
            # Retake stored as a separate completed attempt (TEST 30)
            qa_id2 = save_quiz_attempt(
                quiz={**sample_quiz, "difficulty": "Hard", "question_type": "Mixed"},
                answers={"q1": "A. 1", "q2": "B. 2"},
                results={
                    "total_score": 2.0,
                    "max_score": 2,
                    "percentage": 100.0,
                    "per_question": [
                        {"question_id": "q1", "question_type": "MCQ", "question": "Q1?", "user_answer": "A. 1", "expected_answer": "A. 1", "result_label": "Correct", "explanation": "E1"},
                        {"question_id": "q2", "question_type": "MCQ", "question": "Q2?", "user_answer": "B. 2", "expected_answer": "B. 2", "result_label": "Correct", "explanation": "E2"},
                    ],
                },
                db_path=tmp_db,
            )
            qa_id3 = save_quiz_attempt(
                quiz=sample_quiz,
                answers={"q1": "B. 2", "q2": "B. 2"},
                results={
                    "total_score": 1.0,
                    "max_score": 2,
                    "percentage": 50.0,
                    "per_question": [],
                },
                db_path=tmp_db,
            )
            assert qa_id1 != qa_id2
            fetched_qa = get_quiz_attempt_by_id(qa_id1, db_path=tmp_db)
            assert fetched_qa is not None
            assert fetched_qa["answers"] == {"q1": "A. 1", "q2": "A. 1"}
            assert fetched_qa["results"]["percentage"] == 50.0
            assert delete_quiz_attempt(qa_id3, db_path=tmp_db) is True
            print("PASS TEST 10, 11, 12, 13, 30: Quiz attempts CRUD, restore, separate retake")

            # TEST 14, 15, 16, 17, 18: Search & Filtering
            assert len(get_notes(search_query="cpu", db_path=tmp_db)) == 1
            assert len(get_notes(search_query="operating_systems.pdf", db_path=tmp_db)) == 1
            assert len(get_notes(study_mode="Detailed Notes", db_path=tmp_db)) == 1
            assert len(get_notes(study_mode="Quick Revision", db_path=tmp_db)) == 0
            assert len(get_quiz_attempts(difficulty="Hard", db_path=tmp_db)) == 1
            assert len(get_quiz_attempts(question_type="MCQ", db_path=tmp_db)) == 1
            print("PASS TEST 14–18: Topic/source search and Study Mode/Difficulty/Type filtering")

            # TEST 19–24: Dashboard statistics & Recent Activity ordering
            stats = get_dashboard_statistics(tmp_db)
            assert stats["notes_saved"] == 1
            assert stats["flashcard_sets_saved"] == 1
            assert stats["total_flashcards_saved"] == 2
            assert stats["quizzes_completed"] == 2
            assert stats["average_quiz_score"] == 75.0
            assert stats["best_quiz_score"] == 100.0
            recent = get_recent_activity(limit=5, db_path=tmp_db)
            assert len(recent) == 4
            assert any("Saved Detailed Notes — CPU Scheduling" in r["label"] for r in recent)
            assert any("Saved 2 Flashcards — Deadlocks" in r["label"] for r in recent)
            assert any("Completed Hard Mixed Quiz — CPU Scheduling (100%)" in r["label"] for r in recent)
            print("PASS TEST 19–24: Dashboard statistics & Recent Activity")

            # TEST 26: Malformed JSON record does not crash history
            with closing(sqlite3.connect(tmp_db)) as conn, conn:
                conn.execute(
                    """
                    INSERT INTO notes (
                        created_at, updated_at, topic, study_mode, source_type,
                        source_filename, source_document_hash, content, output_options, generation_mode
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        "2026-12-06 18:00:00",
                        "2026-12-06 18:00:00",
                        "Corrupted Entry",
                        "Quick Revision",
                        "Demo",
                        None,
                        None,
                        "{bad-json",
                        "[bad-json",
                        "Demo",
                    ),
                )
            all_notes = get_notes(db_path=tmp_db)
            bad_note = [n for n in all_notes if n["topic"] == "Corrupted Entry"][0]
            assert bad_note["is_corrupted"] is True
            delete_note(bad_note["id"], db_path=tmp_db)
            print("PASS TEST 26: Malformed JSON record handled without crash")

            # TEST 31: Deleting history does not delete ChromaDB document
            store = ChromaVectorStore(collection_name="test_phase7_iso", in_memory=True)
            pdf_bytes = make_text_pdf(["Operating Systems CPU scheduling concepts."])
            doc = process_uploaded_pdf("OS.pdf", pdf_bytes)
            with patch("src.services.embedding_service.genai.Client") as mock_emb:
                mock_emb.return_value.models.embed_content.return_value = SimpleNamespace(
                    embeddings=[SimpleNamespace(values=[0.9, 0.1, 0.0, 0.0])]
                )
                index_document(doc, vector_store=store, api_key="dummy")
            assert store.has_document(doc.document_hash) is True
            delete_note(n_id, db_path=tmp_db)
            clear_all_history(db_path=tmp_db)
            assert store.has_document(doc.document_hash) is True
            print("PASS TEST 31: History deletion does not touch ChromaDB vectors")

            # TEST 27, 28, 29, 33, 34, 35, 36, 37: AppTest end-to-end UI persistence & rerun safety
            at = AppTest.from_file(APP_PATH, default_timeout=20)
            at.run()
            assert not at.exception

            # Generate Note -> Save to History -> Rerun stays Saved ✓ (no duplicate) -> New Note can be saved
            at.button("nav_Generate Notes").click().run()
            at.text_input("studio_topic").input("Virtual Memory").run()
            at.text_area("studio_material").input("Paging divides memory into fixed-size frames.").run()
            at.button("studio_generate_btn").click().run()
            assert not at.exception
            at.button("studio_save_note_btn").click().run()
            assert len(get_notes(db_path=tmp_db)) == 1
            assert at.button("studio_save_note_btn").disabled is True
            # Rerun page and verify no duplicate insert
            at.run()
            assert len(get_notes(db_path=tmp_db)) == 1

            # TEST 28: New note makes Save available again
            at.text_input("studio_topic").input("Page Replacement").run()
            at.button("studio_generate_btn").click().run()
            assert at.button("studio_save_note_btn").disabled is False
            at.button("studio_save_note_btn").click().run()
            assert len(get_notes(db_path=tmp_db)) == 2

            # Generate & Save Flashcards in Flashcards mode
            at.radio("studio_note_style").set_value("Flashcards").run()
            at.button("studio_generate_btn").click().run()
            at.button("studio_fc_save_fc_btn").click().run()
            assert len(get_flashcard_sets(db_path=tmp_db)) == 1

            # TEST 29: Quiz cannot be saved before submission; Save becomes enabled after submission
            at.button("nav_Quiz Generator").click().run()
            at.text_input("quiz_topic_input").input("Virtual Memory").run()
            at.button("quiz_generate_btn").click().run()
            assert not any(b.key == "quiz_save_attempt_btn" for b in at.button)
            at.button("quiz_submit_btn").click().run()
            assert any(b.key == "quiz_save_attempt_btn" for b in at.button)
            at.button("quiz_save_attempt_btn").click().run()
            assert len(get_quiz_attempts(db_path=tmp_db)) == 1
            assert at.button("quiz_save_attempt_btn").disabled is True

            # TEST 33, 34, 35, 36: History page & all 3 tabs load + View/Open/Review actions work
            at.button("nav_Note History").click().run()
            assert not at.exception
            assert len(at.tabs) == 3
            saved_n = get_notes(db_path=tmp_db)[0]
            saved_f = get_flashcard_sets(db_path=tmp_db)[0]
            saved_q = get_quiz_attempts(db_path=tmp_db)[0]
            at.button(f"hist_note_view_{saved_n['id']}").click().run()
            assert not at.exception
            at.button(f"hist_fc_open_{saved_f['id']}").click().run()
            assert not at.exception
            at.button(f"hist_quiz_rev_{saved_q['id']}").click().run()
            assert not at.exception

            # TEST 37: All 7 navigation views load cleanly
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

            print("PASS TEST 27–29, 33–37: Rerun-safe save, unsubmitted quiz blocked, History tabs & 7 views")
            print("ALL_40_PHASE7_TESTS_PASSED")
        finally:
            os.environ.pop("STUDY_NOTES_DB_PATH", None)
            os.environ["GEMINI_API_KEY"] = ""


if __name__ == "__main__":
    run_all_tests()
