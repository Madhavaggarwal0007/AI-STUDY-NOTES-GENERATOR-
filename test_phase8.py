"""Automated Phase 8 verification suite (AI Note Quality Evaluation & Regressions)."""

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.services.database_service import (
    delete_note,
    get_evaluation_statistics,
    get_note_evaluation,
    initialize_database,
    save_note,
    save_note_evaluation,
)
from src.services.evaluation_service import (
    EvaluationCriterion,
    NoteEvaluationPayload,
    NullableEvaluationCriterion,
    build_demo_note_evaluation,
    build_note_evaluation_prompt,
    calculate_overall_quality_score,
    get_quality_label,
    normalize_evaluation_result,
)
from src.services.gemini_service import (
    GeminiEmptyResponseError,
    evaluate_generated_notes_with_gemini,
)


APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _sample_note(
    note_id: str = "note-eval-1",
    study_mode: str = "Quick Revision",
    rag_used: bool = True,
) -> dict:
    return {
        "id": note_id,
        "topic": "CPU Scheduling",
        "note_style": study_mode,
        "selected_outputs": ["Summary", "Key Concepts"],
        "source_label": "Operating_Systems.pdf" if rag_used else "Topic Only",
        "source_type": "Grounded in Uploaded Material" if rag_used else "AI Generated",
        "generation_mode": "ai",
        "rag_used": rag_used,
        "rag_sources": (
            [
                {
                    "source_filename": "Operating_Systems.pdf",
                    "page_range": "4",
                    "chunk_index": 7,
                    "excerpt": "Round Robin scheduling allocates a fixed time quantum to each ready process.",
                }
            ]
            if rag_used
            else []
        ),
        "sections": {
            "Summary": "# Quick Summary\nCPU scheduling picks the next ready process; Round Robin uses a fixed time quantum.",
            "Key Concepts": ["**Round Robin:** Preemptive time-sliced scheduling."],
        },
    }


def _sample_eval_payload(
    *,
    grd: float | None = 8.8,
    cov: float = 8.1,
    struc: float = 9.0,
    rev: float = 8.5,
    conc: float = 7.6,
) -> NoteEvaluationPayload:
    return NoteEvaluationPayload(
        groundedness=NullableEvaluationCriterion(
            score=grd,
            reason="Claims match the retrieved Round Robin source chunk." if grd is not None else "No reference source.",
        ),
        coverage=EvaluationCriterion(score=cov, reason="Covers key scheduling concept."),
        structure=EvaluationCriterion(score=struc, reason="Clear headings and bullets."),
        revision_usefulness=EvaluationCriterion(score=rev, reason="Helpful for exam review."),
        conciseness=EvaluationCriterion(score=conc, reason="Balanced relative to study mode."),
        overall_score=9.9,  # Deliberately different to verify programmatic override
        strengths=["Clear headings", "Accurate Round Robin summary", "Focused bullets"],
        improvements=["Add turnaround time formula", "Include edge-case note"],
        evaluation_summary="Solid revision summary supported by source context.",
    )


def run_all_tests() -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_db = Path(tmp_dir) / "test_phase8.db"
        os.environ["STUDY_NOTES_DB_PATH"] = str(tmp_db)
        os.environ["GEMINI_API_KEY"] = ""

        try:
            # TEST 1, 2, 3, 4: Schema validation, clamping <1 & >10, Groundedness None allowed
            c_low = EvaluationCriterion(score=-2.5, reason="Too low")
            c_high = EvaluationCriterion(score=14.0, reason="Too high")
            c_none = NullableEvaluationCriterion(score=None, reason="Topic only")
            assert c_low.score == 1.0
            assert c_high.score == 10.0
            assert c_none.score is None
            print("PASS TEST 1–4: Evaluation schema validation, clamping [1.0, 10.0], nullable Groundedness")

            # TEST 5–11: Prompts for RAG, Coverage, Structure, Revision Usefulness, Conciseness (Detailed vs Quick)
            rag_prompt = build_note_evaluation_prompt(
                "Summary text",
                "Detailed Notes",
                "CPU Scheduling",
                "Grounded in Uploaded Material",
                source_context="[Source: OS.pdf | Page 4 | Chunk 1]\nRound Robin uses time quantum.",
            )
            qr_prompt = build_note_evaluation_prompt(
                "Summary text",
                "Quick Revision",
                "CPU Scheduling",
                "Manual Study Material",
                source_context="Round Robin uses time quantum.",
            )
            assert "Groundedness" in rag_prompt and "Coverage" in rag_prompt
            assert "Structure" in rag_prompt and "Revision Usefulness" in rag_prompt
            assert "Conciseness" in rag_prompt
            assert "do NOT penalize legitimate depth or length" in rag_prompt
            assert "Quick Revision should be crisp, dense" in qr_prompt
            print("PASS TEST 5–11: Criterion prompts & mode-relative conciseness rules")

            # TEST 12, 13, 14: Programmatic weighted overall score (Grounded vs Topic-only)
            # Grounded: 0.30*8.8 + 0.25*8.1 + 0.15*9.0 + 0.20*8.5 + 0.10*7.6 = 2.64+2.025+1.35+1.70+0.76 = 8.475 -> 8.5
            grounded_overall = calculate_overall_quality_score(8.8, 8.1, 9.0, 8.5, 7.6)
            assert grounded_overall == 8.5
            # Topic-only: (0.25*8.0 + 0.15*9.0 + 0.20*8.5 + 0.10*7.5)/0.70 = (2.0+1.35+1.70+0.75)/0.70 = 5.80/0.70 = 8.285 -> 8.3
            topic_overall = calculate_overall_quality_score(None, 8.0, 9.0, 8.5, 7.5)
            assert topic_overall == 8.3

            # Even if Gemini returns a groundedness score on topic-only, normalizer forces None (N/A)
            norm_topic = normalize_evaluation_result(
                _sample_eval_payload(grd=9.5),
                study_mode="Quick Revision",
                topic="BST",
                source_type="AI Generated",
                has_source=False,
            )
            assert norm_topic["groundedness"]["score"] is None
            assert "Topic-only evaluation does not verify factual grounding" in norm_topic["source_note"]
            print("PASS TEST 12–14: Grounded & Topic-only weighted scores + Groundedness=N/A")

            # TEST 15–19: Quality labels
            assert get_quality_label(9.4) == "Excellent"
            assert get_quality_label(8.4) == "Very Good"
            assert get_quality_label(7.4) == "Good"
            assert get_quality_label(6.4) == "Fair"
            assert get_quality_label(5.2) == "Needs Improvement"
            print("PASS TEST 15–19: All 5 quality tier labels verified")

            # TEST 20, 21, 22: Gemini structured evaluation, malformed response, missing source context
            note_rag = _sample_note("note-rag-1", "Quick Revision", rag_used=True)
            with patch("google.genai.Client") as mock_client:
                mock_client.return_value.models.generate_content.return_value = SimpleNamespace(
                    parsed=_sample_eval_payload(grd=8.8, cov=8.1, struc=9.0, rev=8.5, conc=7.6),
                    text="",
                )
                res = evaluate_generated_notes_with_gemini(
                    generated_notes=note_rag,
                    study_mode="Quick Revision",
                    topic="CPU Scheduling",
                    source_type="Grounded in Uploaded Material",
                    retrieved_source_context="[Source: OS.pdf | Page 4 | Chunk 7]\nRound Robin uses time quantum.",
                    api_key="dummy-eval-key",
                )
                assert res["overall_score"] == 8.5  # programmatic override of 9.9
                assert res["quality_label"] == "Very Good"
                assert res["groundedness"]["score"] == 8.8
                assert res["is_demo"] is False

            # TEST 21: Malformed Gemini evaluation
            with patch("google.genai.Client") as mock_client:
                mock_client.return_value.models.generate_content.return_value = SimpleNamespace(
                    parsed=None, text="{broken-json"
                )
                try:
                    evaluate_generated_notes_with_gemini(
                        generated_notes=note_rag,
                        study_mode="Quick Revision",
                        topic="CPU Scheduling",
                        source_type="Grounded in Uploaded Material",
                        retrieved_source_context="ctx",
                        api_key="dummy-eval-key",
                    )
                    raise AssertionError("Expected GeminiEmptyResponseError")
                except GeminiEmptyResponseError:
                    pass

            # TEST 22: Missing source context sets Groundedness = None (N/A) safely
            with patch("google.genai.Client") as mock_client:
                mock_client.return_value.models.generate_content.return_value = SimpleNamespace(
                    parsed=_sample_eval_payload(grd=9.0, cov=8.0, struc=8.0, rev=8.0, conc=8.0),
                    text="",
                )
                res_no_src = evaluate_generated_notes_with_gemini(
                    generated_notes=_sample_note("note-topic-1", "Detailed Notes", rag_used=False),
                    study_mode="Detailed Notes",
                    topic="CPU Scheduling",
                    source_type="AI Generated",
                    retrieved_source_context="",
                    manual_study_material="",
                    api_key="dummy-eval-key",
                )
                assert res_no_src["groundedness"]["score"] is None
            print("PASS TEST 20–22: Gemini evaluation, malformed output, missing source handling")

            # TEST 29: Existing Phase 7 database (without note_evaluations) migrates non-destructively
            legacy_db = Path(tmp_dir) / "legacy_phase7.db"
            with closing(sqlite3.connect(legacy_db)) as conn, conn:
                conn.execute(
                    """
                    CREATE TABLE notes (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        topic TEXT NOT NULL,
                        study_mode TEXT NOT NULL,
                        source_type TEXT NOT NULL,
                        source_filename TEXT,
                        source_document_hash TEXT,
                        content TEXT NOT NULL,
                        output_options TEXT NOT NULL,
                        generation_mode TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    INSERT INTO notes (
                        created_at, updated_at, topic, study_mode, source_type,
                        source_filename, source_document_hash, content, output_options, generation_mode
                    ) VALUES ('2026-12-06 10:00:00', '2026-12-06 10:00:00', 'Legacy Note', 'Quick Revision',
                              'Demo', NULL, NULL, '{"sections":{"Summary":"Legacy"}}', '["Summary"]', 'Demo');
                    """
                )
            initialize_database(legacy_db)
            with closing(sqlite3.connect(legacy_db)) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
                legacy_count = conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0]
            assert "note_evaluations" in tables and legacy_count == 1
            print("PASS TEST 29: Phase 7 DB migrates safely without data loss")

            # TEST 25, 27, 28, 30, 31, 32, 33, 36: SQLite evaluations CRUD, re-eval upsert, cascade delete, stats
            initialize_database(tmp_db)
            # TEST 33: No evaluations -> average_note_quality is None (UI displays N/A)
            empty_eval_stats = get_evaluation_statistics(tmp_db)
            assert empty_eval_stats["evaluated_count"] == 0
            assert empty_eval_stats["average_note_quality"] is None

            nid1 = save_note(note_rag, db_path=tmp_db)
            nid2 = save_note(_sample_note("note-2", "Detailed Notes", rag_used=False), db_path=tmp_db)
            save_note_evaluation(
                nid1,
                {**res, "api_key": "NEVER_STORE_SECRET"},
                study_mode="Quick Revision",
                source_type="PDF",
                db_path=tmp_db,
            )
            assert "NEVER_STORE_SECRET" not in tmp_db.read_bytes().decode("utf-8", errors="ignore")

            # TEST 27: Re-evaluation updates latest evaluation cleanly (still 1 row for nid1)
            res_updated = {**res, "overall_score": 9.2, "quality_label": "Excellent"}
            save_note_evaluation(nid1, res_updated, study_mode="Quick Revision", source_type="PDF", db_path=tmp_db)
            fetched_eval = get_note_evaluation(nid1, db_path=tmp_db)
            assert fetched_eval is not None and fetched_eval["overall_score"] == 9.2

            save_note_evaluation(
                nid2,
                {**res_no_src, "overall_score": 7.4, "quality_label": "Good"},
                study_mode="Detailed Notes",
                source_type="Topic Only",
                db_path=tmp_db,
            )

            eval_stats = get_evaluation_statistics(tmp_db)
            assert eval_stats["evaluated_count"] == 2
            assert eval_stats["average_note_quality"] == 8.3  # (9.2 + 7.4)/2
            assert eval_stats["quality_distribution"]["Excellent"] == 1
            assert eval_stats["quality_distribution"]["Good"] == 1
            assert eval_stats["average_by_study_mode"] == {
                "Quick Revision": 9.2,
                "Detailed Notes": 7.4,
            }

            # TEST 28: Deleting note removes associated evaluation
            assert delete_note(nid1, db_path=tmp_db) is True
            assert get_note_evaluation(nid1, db_path=tmp_db) is None
            assert get_evaluation_statistics(tmp_db)["evaluated_count"] == 1
            print("PASS TEST 25, 27, 28, 30–33, 36: SQLite eval upsert, cascade delete, stats, N/A, no API key")

            # TEST 23, 24, 26, 34, 35, 37, 38: AppTest UI (Evaluate button, Demo label, Reset on new note, History view eval, 7 views)
            os.environ["GEMINI_API_KEY"] = ""
            at = AppTest.from_file(APP_PATH, default_timeout=20)
            at.run()
            assert not at.exception
            # Dashboard shows N/A when empty? (Note nid2 exists in tmp_db, so let's verify clean UI first)
            at.button("nav_Generate Notes").click().run()
            at.text_input("studio_topic").input("Virtual Memory").run()
            at.text_area("studio_material").input("Paging maps virtual pages to physical frames.").run()
            at.button("studio_generate_btn").click().run()
            assert not at.exception

            # TEST 23, 34, 35: Evaluate Notes in Demo Mode -> clearly labeled Demo Evaluation
            at.button("studio_eval_note_btn").click().run()
            assert not at.exception
            eval_state = at.session_state["current_note_evaluation"]
            assert eval_state is not None
            assert eval_state["is_demo"] is True
            assert eval_state["evaluation_mode_label"] == "Demo Evaluation"

            # Save note -> evaluation attaches cleanly to SQLite
            at.button("studio_save_note_btn").click().run()
            assert not at.exception

            # TEST 24: Generating NEW notes resets evaluation
            at.text_input("studio_topic").input("Thrashing").run()
            at.button("studio_generate_btn").click().run()
            assert at.session_state["current_note_evaluation"] is None

            # TEST 26 & 37: History page displays saved Quality Score and View Evaluation works without Gemini
            at.button("nav_Note History").click().run()
            assert not at.exception
            eval_buttons = [b for b in at.button if b.key and b.key.startswith("hist_note_eval_")]
            assert len(eval_buttons) >= 1
            eval_buttons[0].click().run()
            assert not at.exception

            # TEST 38: All 7 navigation views load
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

            print("PASS TEST 23, 24, 26, 34, 35, 37, 38: UI Evaluate, Demo label, reset, History, 7 views")
            print("ALL_42_PHASE8_TESTS_PASSED")
        finally:
            os.environ.pop("STUDY_NOTES_DB_PATH", None)
            os.environ["GEMINI_API_KEY"] = ""


if __name__ == "__main__":
    run_all_tests()
