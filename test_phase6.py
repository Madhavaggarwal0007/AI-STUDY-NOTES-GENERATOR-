"""Automated Phase 6 verification suite (AI Quiz Generator, Scoring, RAG & Regressions)."""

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
    GeminiEmptyResponseError,
    evaluate_short_answer_with_gemini,
    generate_quiz_with_gemini,
)
from src.services.quiz_service import (
    QUIZ_DIFFICULTIES,
    QUIZ_LENGTHS,
    QUIZ_QUESTION_TYPES,
    QuizPayload,
    QuizQuestion,
    QuizValidationError,
    ShortAnswerEvaluationPayload,
    build_quiz_prompt,
    compute_mixed_distribution,
    evaluate_quiz_submission,
    fallback_short_answer_score,
    score_mcq,
    score_true_false,
    validate_and_normalize_quiz_payload,
)
from src.services.rag_service import index_document, retrieve_relevant_chunks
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


def _make_quiz_payload(
    topic: str,
    q_type: str,
    difficulty: str,
    count: int,
) -> QuizPayload:
    questions: list[QuizQuestion] = []
    if q_type == "Mixed":
        dist = compute_mixed_distribution(count)
        seq = (
            ["MCQ"] * dist["MCQ"]
            + ["True / False"] * dist["True / False"]
            + ["Short Answer"] * dist["Short Answer"]
        )
    else:
        seq = [q_type] * count

    for i, item_type in enumerate(seq, start=1):
        if item_type == "MCQ":
            questions.append(
                QuizQuestion(
                    question_id=f"q{i}",
                    question_type="MCQ",
                    question=f"{topic} MCQ {i}?",
                    options=[
                        "A. Process",
                        "B. Thread",
                        "C. Program",
                        "D. Scheduler",
                    ],
                    correct_answer="A. Process",
                    explanation=f"Process is the executing unit for question {i}.",
                    source_page="1",
                    source_chunk=0,
                )
            )
        elif item_type == "True / False":
            questions.append(
                QuizQuestion(
                    question_id=f"q{i}",
                    question_type="True / False",
                    question=f"{topic} statement {i} is valid in standard systems.",
                    options=["True", "False"],
                    correct_answer="True",
                    explanation=f"Statement {i} accurately reflects the concept.",
                    source_page="1",
                    source_chunk=0,
                )
            )
        else:
            questions.append(
                QuizQuestion(
                    question_id=f"q{i}",
                    question_type="Short Answer",
                    question=f"What is the main purpose of {topic} ({i})?",
                    options=[],
                    correct_answer="To select which ready process receives CPU execution time.",
                    explanation=f"CPU scheduling allocates CPU time efficiently ({i}).",
                    source_page="1",
                    source_chunk=0,
                )
            )
    return QuizPayload(
        topic=topic,
        difficulty=difficulty,
        question_type=q_type,
        questions=questions,
    )


def run_all_tests() -> None:
    os.environ["GEMINI_API_KEY"] = ""

    # TEST 1: Quiz service configurations
    assert QUIZ_QUESTION_TYPES == ["MCQ", "True / False", "Short Answer", "Mixed"]
    assert QUIZ_DIFFICULTIES == ["Easy", "Medium", "Hard"]
    assert QUIZ_LENGTHS == [5, 10, 15, 20]
    assert compute_mixed_distribution(10) == {"MCQ": 4, "True / False": 3, "Short Answer": 3}
    print("PASS TEST 1: Quiz service configurations")

    # TEST 7, 8, 9: Easy, Medium, Hard difficulty prompts
    p_easy = build_quiz_prompt("CPU Scheduling", "", "Easy", "MCQ", 5)
    p_med = build_quiz_prompt("CPU Scheduling", "", "Medium", "MCQ", 5)
    p_hard = build_quiz_prompt("CPU Scheduling", "", "Hard", "MCQ", 5)
    assert "definitions" in p_easy.lower() and "straightforward recall" in p_easy.lower()
    assert "conceptual understanding" in p_med.lower() and "comparison" in p_med.lower()
    assert "deeper reasoning" in p_hard.lower() and "not make questions hard merely" in p_hard.lower()
    print("PASS TEST 7, 8, 9: Easy, Medium, Hard difficulty prompts")

    # TEST 2, 3, 4, 5, 6, 10, 11: Mocked Gemini quiz generation across types & lengths + validation
    for q_type, count in [
        ("MCQ", 5),
        ("MCQ", 10),
        ("True / False", 5),
        ("Short Answer", 5),
        ("Mixed", 10),
    ]:
        with patch("google.genai.Client") as mock_client:
            mock_client.return_value.models.generate_content.return_value = SimpleNamespace(
                parsed=_make_quiz_payload("CPU Scheduling", q_type, "Medium", count),
                text="",
            )
            quiz = generate_quiz_with_gemini(
                topic="CPU Scheduling",
                study_material="CPU scheduling selects the next ready process.",
                difficulty="Medium",
                question_type=q_type,
                question_count=count,
                api_key="dummy-key",
            )
            assert quiz["question_count"] == count
            assert len(quiz["questions"]) == count
            for q in quiz["questions"]:
                if q["question_type"] == "MCQ":
                    assert len(q["options"]) == 4
                    assert q["correct_answer"] in q["options"]
                elif q["question_type"] == "True / False":
                    assert q["options"] == ["True", "False"]
                    assert q["correct_answer"] in ("True", "False")
    print("PASS TEST 2, 3, 4, 5, 6, 10, 11: MCQ (5 & 10), T/F, Short Answer, Mixed, options & answer validation")

    # TEST 29: Malformed quiz output handled safely
    bad_payload = QuizPayload(
        topic="Broken",
        difficulty="Easy",
        question_type="MCQ",
        questions=[
            QuizQuestion(
                question_id="q1",
                question_type="MCQ",
                question="Only two options?",
                options=["A. One", "B. Two"],
                correct_answer="A. One",
                explanation="Invalid option count.",
            ),
            QuizQuestion(
                question_id="q2",
                question_type="MCQ",
                question="Answer not in options?",
                options=["A. One", "B. Two", "C. Three", "D. Four"],
                correct_answer="E. Missing",
                explanation="Missing option.",
            ),
            QuizQuestion(
                question_id="q3",
                question_type="MCQ",
                question="",
                options=["A. One", "B. Two", "C. Three", "D. Four"],
                correct_answer="A. One",
                explanation="",
            ),
        ],
    )
    try:
        validate_and_normalize_quiz_payload(bad_payload, "MCQ", 5, "Easy", "Broken")
        raise AssertionError("Expected QuizValidationError for all-malformed payload")
    except QuizValidationError:
        pass

    with patch("google.genai.Client") as mock_client:
        mock_client.return_value.models.generate_content.return_value = SimpleNamespace(
            parsed=bad_payload, text=""
        )
        try:
            generate_quiz_with_gemini(
                topic="Broken", study_material="Text", question_count=5, api_key="dummy-key"
            )
            raise AssertionError("Expected GeminiEmptyResponseError")
        except GeminiEmptyResponseError:
            pass
    print("PASS TEST 29: Malformed quiz output rejected safely")

    # TEST 14, 15, 16, 17, 18, 19, 20: Scoring (MCQ, T/F, Short Answer Correct/Partial/Incorrect, Fallback)
    assert score_mcq("A. Process", "A. Process") == (1.0, "Correct")
    assert score_mcq("B. Thread", "A. Process") == (0.0, "Incorrect")
    assert score_true_false("True", "True") == (1.0, "Correct")
    assert score_true_false("False", "True") == (0.0, "Incorrect")

    # Fallback heuristic tests
    fb_good = fallback_short_answer_score(
        "To select which ready process gets CPU execution time",
        "To select which ready process receives CPU execution time.",
    )
    assert fb_good.score == 1.0
    fb_partial = fallback_short_answer_score(
        "It selects a process for the CPU",
        "To select which ready process receives CPU execution time based on scheduling policy.",
    )
    assert fb_partial.score in (0.5, 1.0)
    fb_bad = fallback_short_answer_score(
        "Photosynthesis converts sunlight into glucose in plants.",
        "To select which ready process receives CPU execution time.",
    )
    assert fb_bad.score == 0.0

    # Gemini short answer evaluation (Correct=1.0, Partial=0.5, Incorrect=0.0)
    mixed_quiz = _make_quiz_payload("CPU Scheduling", "Mixed", "Medium", 5).model_dump()
    # Mixed(5) -> 2 MCQ (q1, q2), 2 T/F (q3, q4), 1 Short Answer (q5); test 3 short answers explicitly
    sa_quiz = _make_quiz_payload("CPU Scheduling", "Short Answer", "Medium", 3).model_dump()
    eval_returns = [
        ShortAnswerEvaluationPayload(is_correct=True, score=1.0, feedback="Conceptually accurate."),
        ShortAnswerEvaluationPayload(is_correct=False, score=0.5, feedback="Partially correct; mention ready queue."),
        ShortAnswerEvaluationPayload(is_correct=False, score=0.0, feedback="Incorrect concept."),
    ]
    with patch("google.genai.Client") as mock_client:
        mock_client.return_value.models.generate_content.side_effect = [
            SimpleNamespace(parsed=ev, text="") for ev in eval_returns
        ]
        res_sa = evaluate_quiz_submission(
            quiz=sa_quiz,
            answers={
                "q1": "Selects ready process for CPU execution",
                "q2": "Manages CPU",
                "q3": "Stores files on disk",
            },
            short_answer_evaluator=lambda q, exp, stu, ctx: evaluate_short_answer_with_gemini(
                q, exp, stu, ctx, api_key="dummy-key"
            ),
        )
        assert res_sa["total_score"] == 1.5
        assert res_sa["correct_count"] == 1
        assert res_sa["partial_count"] == 1
        assert res_sa["incorrect_count"] == 1
        assert res_sa["per_question"][0]["result_label"] == "Correct"
        assert res_sa["per_question"][1]["result_label"] == "Partially Correct"
        assert res_sa["per_question"][2]["result_label"] == "Incorrect"

    # Mixed scoring with fallback when evaluator raises
    res_fallback = evaluate_quiz_submission(
        quiz=mixed_quiz,
        answers={
            "q1": "A. Process",
            "q2": "B. Thread",
            "q3": "True",
            "q4": "False",
            "q5": "Select ready process for CPU execution time",
        },
        short_answer_evaluator=lambda *_: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    assert res_fallback["used_approximate_short_answer"] is True
    assert res_fallback["total_score"] >= 2.0
    print("PASS TEST 14–20: MCQ, T/F, Short Answer (1.0/0.5/0.0), Fallback, and Review")

    # TEST 28, 30: Demo Mode quiz & all 7 views
    os.environ["GEMINI_API_KEY"] = ""
    at = AppTest.from_file(APP_PATH, default_timeout=20)
    at.run()
    at.button("nav_Quiz Generator").click().run()
    assert not at.exception
    at.text_input("quiz_topic_input").input("Deadlocks").run()
    at.button("quiz_generate_btn").click().run()
    assert not at.exception
    demo_q = at.session_state["quiz_payload"]
    assert demo_q["mode_label"] == "Demo Generated Quiz"
    assert demo_q["question_count"] == 5

    # TEST 12 & 13: Answers hidden before submission & preserved across Next/Previous
    assert at.session_state["quiz_submitted"] is False
    assert not any("Correct / Expected Answer" in m.value for m in at.markdown)
    nonce = at.session_state["quiz_attempt_nonce"]
    at.radio(f"quiz_ans_{nonce}_q1").set_value(demo_q["questions"][0]["options"][0]).run()
    at.button("quiz_next_btn").click().run()
    assert at.session_state["quiz_current_index"] == 1
    at.button("quiz_prev_btn").click().run()
    assert at.session_state["quiz_current_index"] == 0
    assert at.session_state["quiz_answers"]["q1"] == demo_q["questions"][0]["options"][0]

    # Submit & Retake (TEST 21)
    at.button("quiz_submit_btn").click().run()
    assert at.session_state["quiz_submitted"] is True
    assert at.session_state["quiz_results"] is not None
    saved_questions = list(at.session_state["quiz_payload"]["questions"])
    at.button("quiz_retake_btn").click().run()
    assert at.session_state["quiz_submitted"] is False
    assert at.session_state["quiz_answers"] == {}
    assert at.session_state["quiz_current_index"] == 0
    assert at.session_state["quiz_payload"]["questions"] == saved_questions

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
    print("PASS TEST 12, 13, 21, 28, 30: Demo quiz, navigation persistence, hidden answers, retake, 7 views")

    # TEST 22, 23, 24, 25, 26, 27: RAG quiz, unrelated topic blocked, PDF A/B isolation, manual, topic-only, New Quiz
    pdf_os = make_text_pdf(
        [
            "CPU Scheduling selects the next ready process for CPU execution.",
            "Round Robin scheduling allocates a fixed time quantum.",
        ]
    )
    pdf_bst = make_text_pdf(
        [
            "A Binary Search Tree maintains sorted order with left < root < right.",
            "Inorder traversal of a BST outputs keys in ascending order.",
        ]
    )

    os.environ["GEMINI_API_KEY"] = "dummy-phase6-key"
    ui_store = ChromaVectorStore(collection_name="test_phase6_rag", in_memory=True)

    def _embed(*, model, contents, config=None):
        items = contents if isinstance(contents, list) else [contents]
        return SimpleNamespace(
            embeddings=[SimpleNamespace(values=_topic_vector(str(item))) for item in items]
        )

    def _gen(*, model, contents, config=None):
        schema = getattr(config, "response_schema", None)
        if schema is ShortAnswerEvaluationPayload:
            return SimpleNamespace(
                parsed=ShortAnswerEvaluationPayload(
                    is_correct=True, score=1.0, feedback="Conceptually accurate."
                ),
                text="",
            )
        return SimpleNamespace(
            parsed=_make_quiz_payload("CPU Scheduling", "MCQ", "Medium", 5),
            text="",
        )

    try:
        with (
            patch("src.services.rag_service.get_default_vector_store", return_value=ui_store),
            patch("google.genai.Client") as mock_genai,
        ):
            mock_genai.return_value.models.embed_content.side_effect = _embed
            mock_genai.return_value.models.generate_content.side_effect = _gen

            at_ai = AppTest.from_file(APP_PATH, default_timeout=20)
            at_ai.run()

            # TEST 27: Topic-only quiz
            at_ai.button("nav_Quiz Generator").click().run()
            at_ai.text_input("quiz_topic_input").input("Binary Search Trees").run()
            at_ai.selectbox("quiz_length_select").set_value(5).run()
            at_ai.button("quiz_generate_btn").click().run()
            assert not at_ai.exception
            q_topic = at_ai.session_state["quiz_payload"]
            assert q_topic["source_type"] == "AI Generated Quiz"
            assert q_topic["rag_used"] is False

            # TEST 26: Manual Study Material quiz
            at_ai.text_area("quiz_manual_material_input").input(
                "BST inorder traversal visits left, root, right."
            ).run()
            at_ai.button("quiz_generate_btn").click().run()
            assert not at_ai.exception
            assert at_ai.session_state["quiz_payload"]["source_type"] == "From Manual Study Material"

            # Upload PDF A -> RAG Quiz
            at_ai.button("nav_Upload Material").click().run()
            at_ai.file_uploader("material_library_uploader_0").upload(
                "Operating_Systems.pdf", pdf_os, mime_type="application/pdf"
            ).run()
            at_ai.button("use_pdf_for_notes_btn").click().run()

            at_ai.button("nav_Quiz Generator").click().run()
            at_ai.text_area("quiz_manual_material_input").set_value("").run()

            # TEST 24: Unrelated topic blocked
            at_ai.text_input("quiz_topic_input").input("Photosynthesis").run()
            at_ai.button("quiz_generate_btn").click().run()
            assert any("not appear to contain enough relevant" in w.value for w in at_ai.warning)

            # TEST 23: Relevant RAG-grounded quiz
            at_ai.text_input("quiz_topic_input").input("CPU Scheduling").run()
            at_ai.selectbox("quiz_length_select").set_value(5).run()
            at_ai.button("quiz_generate_btn").click().run()
            assert not at_ai.exception
            rag_quiz = at_ai.session_state["quiz_payload"]
            assert rag_quiz["rag_used"] is True
            assert rag_quiz["source_type"] == "Grounded in Uploaded Material"
            assert rag_quiz["source_label"] == "Operating_Systems.pdf"
            # Source Context Used hidden before submission, visible after submission
            assert not any("Source Context Used" in e.label for e in at_ai.expander)
            at_ai.button("quiz_submit_btn").click().run()
            assert any("Source Context Used" in e.label for e in at_ai.expander)

            # TEST 22: Generate New Quiz resets state and reuses existing index (no re-embed of PDF)
            emb_calls_before = mock_genai.return_value.models.embed_content.call_count
            at_ai.button("quiz_new_btn").click().run()
            assert at_ai.session_state["quiz_submitted"] is False
            assert at_ai.session_state["quiz_answers"] == {}
            # Only 1 query embedding call (no document re-embedding)
            assert mock_genai.return_value.models.embed_content.call_count == emb_calls_before + 1

            # TEST 25: PDF A / PDF B isolation
            doc_os = process_uploaded_pdf("Operating_Systems.pdf", pdf_os)
            doc_bst = process_uploaded_pdf("Data_Structures.pdf", pdf_bst)
            index_document(doc_bst, vector_store=ui_store, api_key="dummy-phase6-key")
            ret_bst = retrieve_relevant_chunks(
                document_hash=doc_bst.document_hash,
                topic="Binary Search Tree",
                note_style="Medium quiz",
                selected_outputs=["MCQ"],
                source_filename=doc_bst.filename,
                vector_store=ui_store,
                api_key="dummy-phase6-key",
            )
            assert ret_bst.has_relevant_context
            assert all(c.document_hash == doc_bst.document_hash for c in ret_bst.chunks)
            assert all(c.document_hash != doc_os.document_hash for c in ret_bst.chunks)
    finally:
        os.environ["GEMINI_API_KEY"] = ""

    print("PASS TEST 22–27: RAG quiz, unrelated topic blocked, PDF A/B isolation, manual, topic-only, new quiz")
    print("ALL_32_PHASE6_TESTS_PASSED")


if __name__ == "__main__":
    run_all_tests()
