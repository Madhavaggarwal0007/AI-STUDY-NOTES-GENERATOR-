"""Placeholder and demo content generators for Phase 1.

No live Gemini API or RAG pipeline is invoked here; all generated study notes,
flashcards, and quizzes are realistic structured placeholder outputs designed
to demonstrate the full student learning experience.
"""

from datetime import datetime
from typing import Any
from uuid import uuid4


SAMPLE_TOPICS: dict[str, str] = {
    "Neural Networks & Backpropagation": (
        "Artificial neural networks consist of interconnected layers of nodes "
        "(input, hidden, and output layers). Each connection carries a weight, and "
        "activation functions such as ReLU or Sigmoid introduce non-linearity. "
        "During training, forward propagation computes predictions, a loss function "
        "measures error, and backpropagation applies the chain rule to compute "
        "gradients so gradient descent can update weights iteratively."
    ),
    "DBMS Normalization (1NF to BCNF)": (
        "Database normalization organizes relational tables to reduce redundancy "
        "and prevent insertion, update, and deletion anomalies. First Normal Form "
        "(1NF) enforces atomic attributes. Second Normal Form (2NF) removes partial "
        "dependencies on composite keys. Third Normal Form (3NF) eliminates "
        "transitive dependencies, and BCNF ensures every determinant is a superkey."
    ),
    "Operating Systems: Deadlocks": (
        "A deadlock occurs when a set of processes is permanently blocked because "
        "each process holds a resource and waits for another resource held by a "
        "different process. Four Coffman conditions must hold simultaneously: "
        "Mutual Exclusion, Hold and Wait, No Preemption, and Circular Wait."
    ),
}


def build_demo_notes(
    topic: str,
    study_material: str,
    pdf_name: str | None,
    note_style: str,
    selected_outputs: list[str],
) -> dict[str, Any]:
    """Build structured placeholder study notes matching the user's selections."""
    clean_topic = topic.strip() or "Untitled Study Topic"
    material_excerpt = study_material.strip()
    source_label = pdf_name if pdf_name else (
        "Pasted study material" if material_excerpt else "Topic prompt only"
    )

    style_tone = {
        "Quick Revision": "Ultra-concise bullet points optimized for a 5-minute pre-exam scan.",
        "Detailed Notes": "Comprehensive structured breakdown with clear context and depth.",
        "Exam Focused": "High-yield points, crisp definitions, and likely university exam questions.",
        "Simple Explanation": "Plain-language intuition and everyday analogies for rapid clarity.",
    }.get(note_style, "Structured demo study notes.")

    preview_snippet = (
        material_excerpt[:180].rstrip() + ("..." if len(material_excerpt) > 180 else "")
        if material_excerpt
        else (
            f"Demo context synthesized for '{clean_topic}'. In Phase 2, Google Gemini "
            "and PyPDF will analyze your full notes and uploaded slides directly."
        )
    )

    sections: dict[str, Any] = {}

    if "Summary" in selected_outputs:
        if note_style == "Quick Revision":
            sections["Summary"] = (
                f"# Quick Summary\n"
                f"**{clean_topic}** ({source_label}) — compact last-minute recap.\n\n"
                f"# Must Remember\n"
                f"- Core mechanism and objective of **{clean_topic}**\n"
                f"- Primary rules, prerequisites, and key definitions\n\n"
                f"# Key Terms\n"
                f"- **{clean_topic}**, Core Mechanism, Boundary Conditions\n\n"
                f"# 60-Second Recap\n"
                f"{preview_snippet}"
            )
        elif note_style == "Detailed Notes":
            sections["Summary"] = (
                f"# {clean_topic}\n\n"
                f"## Overview\n{style_tone}\n\n"
                f"## Core Concepts\n"
                f"- Foundational principles derived from **{source_label}**.\n\n"
                f"## Detailed Explanation\n{preview_snippet}\n\n"
                f"## Key Takeaways\n"
                f"- Connect theoretical structure to practical scenarios."
            )
        elif note_style == "Exam Focused":
            sections["Summary"] = (
                f"# Exam Overview\n"
                f"High-priority preparation guide for **{clean_topic}** ({source_label}).\n\n"
                f"# High-Priority Concepts\n"
                f"- Core mechanism, definitions, and edge cases.\n\n"
                f"# Short-Answer Preparation\n"
                f"- State the definition and 2 key properties concisely.\n\n"
                f"# Long-Answer Preparation\n"
                f"- Trace the step-by-step workflow with a worked example.\n\n"
                f"# Potential Revision Questions\n"
                f"- Compare core assumptions and common pitfalls.\n\n"
                f"# Common Mistakes\n"
                f"- Mixing up prerequisites or omitting boundary conditions.\n\n"
                f"# Last-Minute Checklist\n"
                f"- [ ] Definition memorized  [ ] Key steps traced  [ ] Example reviewed"
            )
        elif note_style == "Simple Explanation":
            sections["Summary"] = (
                f"# Simple Explanation\n"
                f"In plain words, **{clean_topic}** is a structured way to organize or solve "
                f"a core problem step-by-step.\n\n"
                f"# Step-by-Step Understanding\n"
                f"1. Identify the starting input.\n"
                f"2. Apply the main rule clearly.\n"
                f"3. Check the final result.\n\n"
                f"# Real-World Analogy\n"
                f"Think of **{clean_topic}** like sorting books on labeled shelves so you can "
                f"always find what you need quickly.\n\n"
                f"# What You Should Remember\n{preview_snippet}"
            )
        else:
            sections["Summary"] = (
                f"**[{note_style} — Demo Generated Content]** {style_tone}\n\n"
                f"**{clean_topic}** ({source_label})\n\n"
                f"> **Source Context Preview:** {preview_snippet}"
            )

    if "Key Concepts" in selected_outputs:
        sections["Key Concepts"] = [
            f"**Core Foundation of {clean_topic}:** Understand the primary objective, input/output flow, and why this topic is used in real systems.",
            f"**Mechanism & Structure ({note_style}):** Break the process into sequential stages so each step can be traced clearly.",
            "**Trade-offs & Edge Cases:** Identify common pitfalls, assumptions, and constraints often tested in assessments.",
            "**Practical Integration:** Connect theoretical rules to real-world engineering or academic case studies.",
        ]

    if "Definitions" in selected_outputs:
        sections["Definitions"] = [
            {
                "term": clean_topic,
                "definition": (
                    f"A foundational concept in this subject area describing how key "
                    f"components interact systematically to achieve predictable outcomes "
                    f"(Phase 1 placeholder definition)."
                ),
            },
            {
                "term": "Primary Mechanism",
                "definition": (
                    "The step-by-step operational rule or transformation governing "
                    f"behavior within {clean_topic}."
                ),
            },
            {
                "term": "Boundary Condition",
                "definition": (
                    "Constraints or prerequisites required for the model, algorithm, "
                    "or theory to remain valid."
                ),
            },
        ]

    if "Examples" in selected_outputs:
        sections["Examples"] = [
            (
                f"**Worked Example 1 (Conceptual Walkthrough):** Suppose a student applies "
                f"**{clean_topic}** to a small baseline scenario. Start by identifying the "
                "known inputs, apply the core rule step-by-step, and verify the resulting output."
            ),
            (
                f"**Worked Example 2 (Real-World Analogy):** Think of **{clean_topic}** like "
                "organizing a library index—structured rules prevent duplication and speed up "
                "retrieval under pressure."
            ),
        ]

    if "Revision Questions" in selected_outputs:
        sections["Revision Questions"] = [
            f"Explain the main purpose of {clean_topic} in 3–4 concise sentences.",
            f"What are the critical conditions or components required for {clean_topic} to work properly?",
            f"Compare a common mistake students make in {clean_topic} versus the correct approach.",
            f"Describe one practical application where {clean_topic} significantly improves efficiency.",
        ]

    if "MCQs" in selected_outputs:
        sections["MCQs"] = [
            {
                "question": f"Which statement best captures the primary goal of {clean_topic}?",
                "options": [
                    "A) To establish a structured, repeatable framework for solving the core problem",
                    "B) To eliminate all computational and conceptual constraints completely",
                    "C) To replace foundational principles with random trial-and-error",
                    "D) To bypass verification and validation steps",
                ],
                "answer": "A",
                "explanation": (
                    f"Demo explanation: {clean_topic} provides a systematic framework "
                    "while respecting domain constraints."
                ),
            },
            {
                "question": f"When reviewing {clean_topic} in '{note_style}' mode, what should you verify first?",
                "options": [
                    "A) Unrelated formatting rules",
                    "B) Core assumptions, prerequisites, and key definitions",
                    "C) Only memorized numbers without context",
                    "D) Ignoring edge cases completely",
                ],
                "answer": "B",
                "explanation": (
                    "Understanding prerequisites and definitions prevents errors on "
                    "conceptual and application questions."
                ),
            },
        ]

    return {
        "id": f"note-{uuid4().hex[:12]}",
        "topic": clean_topic,
        "note_style": note_style,
        "selected_outputs": selected_outputs,
        "source_label": source_label,
        "source_type": "Demo Generated Content",
        "created_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
        "generation_mode": "demo",
        "mode_label": "Demo Generated Notes",
        "sections": sections,
    }


def get_initial_history() -> list[dict[str, Any]]:
    """Return pre-populated sample notes so Note History & Revision Mode feel rich on first launch."""
    return [
        build_demo_notes(
            topic="Neural Networks & Backpropagation",
            study_material=SAMPLE_TOPICS["Neural Networks & Backpropagation"],
            pdf_name=None,
            note_style="Exam Focused",
            selected_outputs=[
                "Summary",
                "Key Concepts",
                "Definitions",
                "Examples",
                "Revision Questions",
                "MCQs",
            ],
        ),
        build_demo_notes(
            topic="DBMS Normalization (1NF to BCNF)",
            study_material=SAMPLE_TOPICS["DBMS Normalization (1NF to BCNF)"],
            pdf_name="DBMS_Unit3_Slides.pdf",
            note_style="Quick Revision",
            selected_outputs=["Summary", "Key Concepts", "Definitions", "MCQs"],
        ),
    ]


def build_demo_flashcards(
    topic: str | None = None,
    study_material: str = "",
    source_label: str | None = None,
    card_count: int = 10,
) -> dict[str, Any]:
    """Build a structured Demo Mode flashcard deck of requested size (5/10/15/20)."""
    focus_topic = (topic or "").strip() or "Study Concepts"
    material = (study_material or "").strip()
    snippet = (
        material[:120].rstrip() + ("..." if len(material) > 120 else "")
        if material
        else f"core principles of {focus_topic}"
    )

    templates = [
        (
            f"What is the primary goal of {focus_topic}?",
            f"{focus_topic} provides a structured framework to solve problems and organize concepts around {snippet}.",
        ),
        (
            f"Name one key prerequisite or assumption in {focus_topic}.",
            f"Clearly defining inputs, constraints, and boundary conditions before applying {focus_topic}.",
        ),
        (
            f"How does {focus_topic} work step-by-step?",
            f"It breaks the problem into sequential stages, evaluates intermediate states, and verifies the final result.",
        ),
        (
            f"What is a common mistake students make when studying {focus_topic}?",
            f"Memorizing definitions without checking edge cases or understanding why each rule applies.",
        ),
        (
            f"Give a quick real-world analogy for {focus_topic}.",
            f"It works like an organized workflow checklist—each step prevents errors and keeps results predictable.",
        ),
        (
            f"Why is {focus_topic} important in practical applications?",
            f"It improves reliability, clarity, and efficiency when scaling systems or solving exam problems.",
        ),
        (
            f"What key term is central to understanding {focus_topic}?",
            f"The core mechanism governing how components within {focus_topic} interact.",
        ),
        (
            f"How can you verify your answer in a {focus_topic} problem?",
            f"Double-check boundary conditions, units/constraints, and trace a small test example.",
        ),
        (
            f"What distinguishes {focus_topic} from an unstructured approach?",
            f"It enforces repeatable rules and clear trade-offs instead of ad-hoc trial and error.",
        ),
        (
            f"Summarize {focus_topic} in one exam-ready sentence.",
            f"{focus_topic} systematically transforms inputs using well-defined rules to achieve consistent outcomes.",
        ),
    ]

    cards: list[dict[str, Any]] = []
    for idx in range(card_count):
        base_q, base_a = templates[idx % len(templates)]
        suffix = f" (Part {idx // len(templates) + 1})" if idx >= len(templates) else ""
        cards.append(
            {
                "id": f"demo-card-{idx + 1}",
                "question": f"{base_q}{suffix}",
                "answer": base_a,
                "source_page": None,
                "source_chunk": None,
            }
        )

    return {
        "id": f"fc-{uuid4().hex[:12]}",
        "topic": focus_topic,
        "card_count": len(cards),
        "cards": cards,
        "source_label": source_label or ("Manual Study Material" if material else "Demo Mode"),
        "source_type": "Demo Generated Content",
        "generation_mode": "demo",
        "mode_label": "Demo Generated Content",
        "rag_used": False,
        "rag_sources": [],
        "created_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }


def get_demo_flashcards(topic: str | None = None) -> list[dict[str, str]]:
    """Return compact active-recall flashcards for legacy callers."""
    deck = build_demo_flashcards(topic=topic, card_count=5)
    return [
        {
            "topic": deck["topic"],
            "front": c["question"],
            "back": c["answer"],
        }
        for c in deck["cards"]
    ]


def build_demo_quiz(
    topic: str | None = None,
    study_material: str = "",
    source_label: str | None = None,
    difficulty: str = "Medium",
    question_type: str = "MCQ",
    question_count: int = 5,
) -> dict[str, Any]:
    """Build a structured Demo Mode quiz supporting MCQ, True/False, Short Answer, and Mixed."""
    from src.services.quiz_service import compute_mixed_distribution, normalize_question_type

    focus_topic = (topic or "").strip() or "Core Study Concepts"
    canonical_type = normalize_question_type(question_type)
    material_hint = (study_material or "").strip()
    snippet = (
        material_hint[:100].rstrip() + ("..." if len(material_hint) > 100 else "")
        if material_hint
        else f"foundational principles of {focus_topic}"
    )

    mcq_bank = [
        (
            f"Which statement best describes the primary purpose of {focus_topic}?",
            [
                f"A. It provides a structured mechanism to organize and evaluate {focus_topic}",
                "B. It removes all system constraints and validation rules",
                "C. It replaces deterministic design with random guessing",
                "D. It prevents all edge cases from ever occurring",
            ],
            f"A. It provides a structured mechanism to organize and evaluate {focus_topic}",
            f"Demo explanation: {focus_topic} focuses on structured analysis grounded in {snippet}.",
        ),
        (
            f"When applying {focus_topic} in practice, what should be verified first?",
            [
                "A. Unrelated styling details",
                "B. Prerequisites, assumptions, and boundary conditions",
                "C. Arbitrary defaults without checking inputs",
                "D. Skipping intermediate verification",
            ],
            "B. Prerequisites, assumptions, and boundary conditions",
            "Checking prerequisites and boundary conditions avoids conceptual errors.",
        ),
        (
            f"What is a common trade-off or challenge associated with {focus_topic}?",
            [
                "A. Balancing efficiency, accuracy, and resource constraints",
                "B. Zero computational cost in every scenario",
                "C. Eliminating the need for problem specification",
                "D. Guaranteeing identical outputs for invalid inputs",
            ],
            "A. Balancing efficiency, accuracy, and resource constraints",
            f"{focus_topic} requires balancing practical constraints against accuracy.",
        ),
        (
            f"Which approach best helps validate results related to {focus_topic}?",
            [
                "A. Ignoring edge cases during testing",
                "B. Relying solely on memorization",
                "C. Tracing a small concrete example step-by-step",
                "D. Removing input constraints",
            ],
            "C. Tracing a small concrete example step-by-step",
            "Step-by-step tracing confirms conceptual correctness and catches mistakes early.",
        ),
        (
            f"In a {difficulty.lower()}-level assessment on {focus_topic}, what distinguishes strong mastery?",
            [
                "A. Understanding how core concepts connect to real scenarios",
                "B. Memorizing isolated terms without context",
                "C. Avoiding comparisons between related methods",
                "D. Guessing based on surface wording",
            ],
            "A. Understanding how core concepts connect to real scenarios",
            "Conceptual connections enable solving both recall and scenario-based questions.",
        ),
    ]

    tf_bank = [
        (
            f"Understanding boundary conditions and prerequisites is essential when applying {focus_topic}.",
            "True",
            f"Boundary conditions determine when rules in {focus_topic} remain valid.",
        ),
        (
            f"{focus_topic} works identically even when core prerequisites are violated.",
            "False",
            f"Violating prerequisites or constraints typically leads to invalid results in {focus_topic}.",
        ),
        (
            f"Tracing a small worked example is an effective way to verify understanding of {focus_topic}.",
            "True",
            "Small concrete examples reveal how each stage behaves.",
        ),
    ]

    sa_bank = [
        (
            f"Briefly explain the core goal of {focus_topic}.",
            f"To organize concepts and apply structured rules within {focus_topic} effectively.",
            f"A strong answer identifies the main objective and mechanism of {focus_topic}.",
        ),
        (
            f"Why should boundary conditions be checked when working with {focus_topic}?",
            "Because prerequisites and constraints ensure the method produces valid outcomes.",
            "Checking boundary conditions prevents applying rules outside their valid domain.",
        ),
    ]

    if canonical_type == "Mixed":
        dist = compute_mixed_distribution(question_count)
        type_sequence = (
            ["MCQ"] * dist["MCQ"]
            + ["True / False"] * dist["True / False"]
            + ["Short Answer"] * dist["Short Answer"]
        )
    else:
        type_sequence = [canonical_type] * question_count

    questions: list[dict[str, Any]] = []
    mcq_idx = tf_idx = sa_idx = 0
    for i, q_type in enumerate(type_sequence, start=1):
        if q_type == "MCQ":
            q_text, opts, ans, exp = mcq_bank[mcq_idx % len(mcq_bank)]
            suffix = f" ({difficulty} #{mcq_idx + 1})" if mcq_idx >= len(mcq_bank) else ""
            questions.append(
                {
                    "question_id": f"q{i}",
                    "question_type": "MCQ",
                    "question": f"{q_text}{suffix}",
                    "options": list(opts),
                    "correct_answer": ans,
                    "explanation": exp,
                    "source_page": None,
                    "source_chunk": None,
                }
            )
            mcq_idx += 1
        elif q_type == "True / False":
            stmt, ans, exp = tf_bank[tf_idx % len(tf_bank)]
            suffix = f" (Item {tf_idx + 1})" if tf_idx >= len(tf_bank) else ""
            questions.append(
                {
                    "question_id": f"q{i}",
                    "question_type": "True / False",
                    "question": f"{stmt}{suffix}",
                    "options": ["True", "False"],
                    "correct_answer": ans,
                    "explanation": exp,
                    "source_page": None,
                    "source_chunk": None,
                }
            )
            tf_idx += 1
        else:
            q_text, ans, exp = sa_bank[sa_idx % len(sa_bank)]
            suffix = f" (Prompt {sa_idx + 1})" if sa_idx >= len(sa_bank) else ""
            questions.append(
                {
                    "question_id": f"q{i}",
                    "question_type": "Short Answer",
                    "question": f"{q_text}{suffix}",
                    "options": [],
                    "correct_answer": ans,
                    "explanation": exp,
                    "source_page": None,
                    "source_chunk": None,
                }
            )
            sa_idx += 1

    return {
        "id": f"quiz-{uuid4().hex[:12]}",
        "topic": focus_topic,
        "difficulty": difficulty,
        "question_type": canonical_type,
        "question_count": len(questions),
        "questions": questions,
        "source_label": source_label or ("Manual Study Material" if material_hint else "Topic Only"),
        "source_type": "Demo Generated Quiz",
        "generation_mode": "demo",
        "mode_label": "Demo Generated Quiz",
        "rag_used": False,
        "rag_sources": [],
        "created_at": datetime.now().strftime("%d %b %Y, %I:%M %p"),
    }
