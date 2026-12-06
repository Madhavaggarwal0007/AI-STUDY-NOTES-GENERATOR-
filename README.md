# AI Study Notes Generator

**Personalized GenAI Learning Assistant** — Transform raw study material and PDFs into structured revision notes, interactive flashcards, scored practice quizzes, and evaluated study resources using Google Gemini and Retrieval-Augmented Generation (RAG).

---

## Overview

**AI Study Notes Generator** is an end-to-end Python and Streamlit application built as a college Generative AI project. It combines **Google Gemini** (`google-genai`), **PyPDF**, **ChromaDB**, and **SQLite** to help students turn dense lecture notes and textbooks into personalized, source-grounded learning materials—and track their study progress over time.

---

## Problem Statement

Students spend substantial time manually reading lengthy lecture PDFs and textbooks to extract key points, build flashcards, and prepare exam practice questions. Generic AI prompts often mix unrelated context, exceed prompt limits on large documents, provide no source citations, and offer no persistent learning tracking or objective note quality feedback.

---

## Features

- **Multi-Source Input:** Enter a Topic / Focus Area, paste Manual Study Material, or upload text-based PDFs (up to `15 MB`).
- **PyPDF Document Processing:** Validates PDFs, extracts cleaned page-level text, reports document statistics (`Pages`, `Words`, `Characters`), and guards against encrypted, corrupted, or scanned/image-only PDFs.
- **RAG Pipeline (Gemini Embeddings + ChromaDB):** Page-aware overlapping text chunking, SHA-256 document deduplication, `gemini-embedding-001` vectors, cosine similarity search, and `Source Context Used` provenance.
- **Five Intelligent Study Modes:**
  - `Quick Revision` — Compact last-minute recap
  - `Detailed Notes` — Comprehensive structured notes
  - `Exam Focused` — High-priority exam preparation & Potential Revision Questions
  - `Simple Explanation` — Beginner-friendly explanations and analogies
  - `Flashcards` — Active-recall cards (`5`, `10`, `15`, or `20`)
- **Interactive Revision Mode:** Single-card flashcard viewer with `Show Answer`, `← Previous` / `Next →`, `Shuffle Cards`, `I Know This` / `Review Again`, session progress tracking, `Save Flashcards`, and Markdown export.
- **AI Quiz Generator & Scoring:** `MCQ`, `True / False`, `Short Answer`, and `Mixed` quizzes across `Easy`, `Medium`, and `Hard` difficulties (`5`, `10`, `15`, `20` questions) with deterministic + conceptual AI short-answer scoring, explanation review, `Retake Quiz`, and `Save Quiz Attempt`.
- **AI Note Quality Evaluation:** Explicitly triggered evaluation across `Groundedness`, `Coverage`, `Structure`, `Revision Usefulness`, and `Conciseness`, with programmatic weighted **Overall Quality Score** and tier labels (`Excellent` through `Needs Improvement`).
- **Persistent SQLite History & Dashboard:** Local SQLite persistence (`data/study_notes.db`) for saved notes, flashcard sets, quiz attempts, and note evaluations, with search/filtering, Dashboard KPIs, Learning Progress, and Recent Activity.
- **Offline Demo Mode:** Safe placeholder workflow when `GEMINI_API_KEY` is not configured.

---

## Architecture

```text
User / Streamlit UI
        ↓
Topic / Manual Material / PDF (PyPDF)
        ↓
Page-Aware Chunking → Gemini Embeddings → ChromaDB (Semantic Retrieval)
        ↓
Retrieved SOURCE CONTEXT + Study Mode / Quiz Instructions
        ↓
Google Gemini (Structured Pydantic Output)
        ↓
Study Notes | Flashcards | Scored Quizzes | Quality Evaluation
        ↓
SQLite (data/study_notes.db) → History + Dashboard Progress
```

For full component diagrams and database comparisons, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Technology Stack

| Layer | Technology | Role |
| :--- | :--- | :--- |
| **Frontend** | Streamlit (`streamlit`) | Interactive 7-page Education/AI UI |
| **Backend** | Python (`python-dotenv`, `pydantic`) | Service orchestration, config, and schema validation |
| **Generative AI** | Google Gemini (`google-genai` / `gemini-2.5-flash`) | Notes, flashcards, quizzes, short-answer grading, and evaluation |
| **Embeddings** | Gemini Embeddings (`gemini-embedding-001`) | `RETRIEVAL_DOCUMENT` & `RETRIEVAL_QUERY` vectors |
| **Vector Database** | ChromaDB (`chromadb`) | Cosine similarity retrieval for uploaded PDFs |
| **PDF Processing** | PyPDF (`pypdf`) | Page-level text extraction and PDF validation |
| **Persistent History** | SQLite (`sqlite3`) | Local storage of notes, flashcards, quiz attempts, and evaluations |

---

## Project Structure

```text
AI-Study-Notes-Generator/
│
├── app.py                              # Main Streamlit entrypoint
├── requirements.txt                    # Minimal runtime dependencies
├── README.md                           # Project documentation
├── .env.example                        # Safe environment variable template
├── .gitignore                          # Excludes .env, .venv, data/chroma, data/study_notes.db
├── .streamlit/
│   └── config.toml                     # Streamlit Education/AI theme configuration
│
├── src/
│   ├── __init__.py
│   ├── config.py                       # App constants, limits, and env accessors
│   ├── mock_data.py                    # Offline Demo Mode content generators
│   ├── styles.py                       # Custom card and layout CSS
│   ├── components/
│   │   ├── __init__.py
│   │   ├── cards.py                    # Hero, metric, note output, and evaluation cards
│   │   ├── flashcards.py               # Interactive flashcard deck and progress controls
│   │   ├── generator.py                # Study input, mode selector, and output workspace
│   │   ├── pdf_helpers.py              # PDF/RAG session-state and preview helpers
│   │   ├── sidebar.py                  # Navigation menu and system status card
│   │   └── study_runner.py             # Shared Demo/RAG/Gemini generation & save runner
│   ├── services/
│   │   ├── __init__.py
│   │   ├── database_service.py         # SQLite schema, CRUD, statistics, evaluations
│   │   ├── document_processor.py       # PyPDF validation, extraction, cleaning, hashing
│   │   ├── embedding_service.py        # google-genai embedding wrapper
│   │   ├── evaluation_service.py       # 5-criterion quality schemas, weights & Demo eval
│   │   ├── gemini_service.py           # Structured Gemini generation & evaluation calls
│   │   ├── quiz_service.py             # Quiz config, validation, and scoring logic
│   │   ├── rag_service.py              # RAG indexing, query building, and retrieval
│   │   ├── study_mode_service.py       # Study mode definitions & prompt instructions
│   │   ├── text_chunker.py             # Page-aware overlapping text chunker
│   │   └── vector_store.py             # ChromaDB cosine similarity collection wrapper
│   └── views/
│       ├── __init__.py
│       ├── about.py                    # Project presentation & limitations page
│       ├── dashboard.py                # Landing page with KPIs, progress & generator
│       ├── generate_notes.py           # Focused Study Studio view
│       ├── note_history.py             # Persistent Notes, Flashcards & Quiz History
│       ├── quiz_generator.py           # Interactive Quiz Generator & scoring review
│       ├── revision_mode.py            # Quick Revision & Flashcards view
│       └── upload_material.py          # PDF upload, stats, preview & RAG indexing
│
├── tests/
│   ├── run_all_tests.py                # Unified cross-platform Phase 4–8 test runner
│   ├── test_phase4.py                  # RAG, embeddings & ChromaDB verification (20 tests)
│   ├── test_phase5.py                  # Study modes & flashcards verification (25 tests)
│   ├── test_phase6.py                  # Quiz generator & scoring verification (32 tests)
│   ├── test_phase7.py                  # SQLite history & progress verification (40 tests)
│   └── test_phase8.py                  # AI quality evaluation verification (42 tests)
│
├── docs/
│   ├── ARCHITECTURE.md                 # System diagram, RAG rationale & DB design
│   ├── DEMO_GUIDE.md                   # 5–7 minute live demonstration script
│   ├── VIVA_GUIDE.md                   # 31 viva questions and concise answers
│   └── PROJECT_SUMMARY.md              # Academic report summary
│
├── demo/
│   ├── sample_operating_system_notes.txt
│   └── sample_operating_system_notes.pdf
│
└── data/                               # Created automatically at runtime (git-ignored)
    ├── chroma/                         # ChromaDB persistent vector store
    └── study_notes.db                  # SQLite learning history database
```

---

## Installation

Run these commands in Windows PowerShell from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

---

## Environment Setup

Create a `.env` file in the project root (copying `.env.example`) and add your Gemini API key:

```env
GEMINI_API_KEY=YOUR_API_KEY
GEMINI_MODEL=gemini-2.5-flash
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

> **Note:** Never commit `.env` or expose real API keys in code, screenshots, or documentation. If `GEMINI_API_KEY` is left empty, the application automatically runs in **Demo Mode**.

---

## Running the Application

```powershell
python -m streamlit run app.py
```

---

## How to Use

1. **Dashboard / Generate Notes:** Enter a Topic, paste Manual Study Material, or upload a PDF; choose a Study Mode and Output Options; click **Generate Notes**.
2. **Upload Material:** Upload a text-based PDF (up to `15 MB`), review page/word/character counts and **Preview Extracted Text**, then click **Use This PDF for Study Notes** to index it into ChromaDB.
3. **Revision Mode:** Switch between condensed **Quick Revision** notes and **Flashcards** (`Show Answer`, `← Previous` / `Next →`, `I Know This`, `Review Again`, `Shuffle Cards`, `Save Flashcards`, and Markdown export).
4. **Quiz Generator:** Configure Topic, Question Type, Difficulty, and Length (`5 / 10 / 15 / 20`), complete the quiz, click **Submit Quiz** for automated scoring and explanations, and optionally **Retake Quiz** or **Save Quiz Attempt**.
5. **Note Quality Evaluation:** On generated notes, click **Evaluate Notes** to view the 5-dimension evaluation and **Overall Quality Score**.
6. **Note History:** Browse, search, filter, view/reopen, export, or delete saved **Notes**, **Flashcards**, and **Quiz Attempts**.

---

## RAG Pipeline

1. **Extract:** `pypdf.PdfReader` extracts cleaned page-level text and calculates a SHA-256 `document_hash` to avoid duplicate indexing.
2. **Chunk:** `chunk_document_pages()` creates `1000`-character chunks with `200`-character word-aligned overlap and page metadata.
3. **Embed & Store:** `gemini-embedding-001` (`RETRIEVAL_DOCUMENT`) vectors are stored in ChromaDB (`data/chroma/`) with deterministic IDs (`<document_hash>_<chunk_index>`).
4. **Retrieve:** Topic queries (`RETRIEVAL_QUERY`) search strictly within the active `document_hash` (`top_k = 5`, `max_cosine_distance = 0.65`). Unrelated topics are blocked from generating unsupported PDF-grounded answers.

---

## Study Modes

- **Quick Revision** — Condensed `# Quick Summary`, `# Must Remember`, `# Key Terms`, `# 60-Second Recap`.
- **Detailed Notes** — Comprehensive structured sections with examples and takeaways.
- **Exam Focused** — High-priority concepts, short/long-answer prep, and **Potential Revision Questions** (never claiming exam guarantees).
- **Simple Explanation** — Beginner-friendly explanations and real-world analogies.
- **Flashcards** — `5 / 10 / 15 / 20` single-concept active-recall cards.

---

## Quiz System

- **Formats:** `MCQ` (4 options `A.`–`D.`), `True / False`, `Short Answer`, and `Mixed`.
- **Difficulties:** `Easy`, `Medium`, `Hard`.
- **Scoring:** Deterministic matching for `MCQ` and `True / False`; conceptual Gemini evaluation (`0.0`, `0.5`, `1.0`) for `Short Answer` with a conservative suffix-normalized keyword-overlap fallback when Gemini is unavailable.

---

## Quality Evaluation

- **Dimensions (`1.0–10.0`):** `Groundedness` (`30%`, `N/A` for Topic Only), `Coverage` (`25%`), `Structure` (`15%`), `Revision Usefulness` (`20%`), and `Conciseness` (`10%`, judged relative to Study Mode).
- **Programmatic Score:** Calculated deterministically in Python (`calculate_overall_quality_score()`) and mapped to `Excellent`, `Very Good`, `Good`, `Fair`, or `Needs Improvement`.
- **Limitation:** Evaluation scores are automated indicators and should not be treated as absolute measures of factual correctness.

---

## Persistent History

- Stored locally in SQLite (`data/study_notes.db`) across `notes`, `flashcard_sets`, `quiz_attempts`, and `note_evaluations`.
- Deleting a history record in SQLite does not delete PDF embeddings stored in ChromaDB.

---

## Testing

Compile-check and run the complete Phase 4–8 automated verification suite:

```powershell
python -m compileall -q app.py src tests
python tests\run_all_tests.py
```

---

## Limitations

- Only **text-based PDFs** are supported; scanned/image-only PDFs require OCR (not implemented).
- Designed as a **single-user local application** without authentication or cloud database sync.
- AI-generated notes, quiz answers, and evaluation scores are assistive study indicators and should always be reviewed by the student.
- Topic-only outputs are not grounded against an uploaded reference document.

---

## Future Improvements

- OCR support for scanned textbooks and handwritten notes.
- User accounts, authentication, and cloud deployment with PostgreSQL + managed vector storage.
- Spaced-repetition flashcard scheduling and multi-document synthesis.

---

## Academic Disclaimer

This application was developed as an educational Generative AI project. AI-generated study notes, practice quizzes, approximate short-answer grades, and automated note quality evaluations are intended solely for learning support and self-assessment—not as formal academic grading or guaranteed exam content.
