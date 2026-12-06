"""Application configuration, constants, and environment loading."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

# Load environment variables from .env if present (ready for Phase 2 Gemini API)
load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    """Centralized configuration constants for the application."""

    app_name: str = "AI Study Notes Generator"
    app_tagline: str = "Personalized GenAI Learning Assistant"
    hero_subtitle: str = (
        "Transform study material into structured notes, revision tools, "
        "flashcards and intelligent quizzes using Generative AI."
    )
    phase_label: str = os.getenv("APP_PHASE", "GenAI Academic Project")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


CONFIG = AppConfig()

MAX_PDF_SIZE_MB: int = 15
MAX_PDF_SIZE_BYTES: int = MAX_PDF_SIZE_MB * 1024 * 1024
# Phase 3 bounded-text fallback limit when RAG retrieval cannot be used.
MAX_GEMINI_SOURCE_CHARS: int = 24000
PDF_PREVIEW_CHARS: int = 2500

# Phase 4 RAG configuration
RAG_CHUNK_SIZE: int = 1000
RAG_CHUNK_OVERLAP: int = 200
RAG_TOP_K: int = 5
RAG_MAX_COSINE_DISTANCE: float = 0.65
RAG_CONTEXT_PREVIEW_CHARS: int = 320
CHROMA_COLLECTION_NAME: str = "study_notes_chunks"
CHROMA_PERSIST_DIR: str = "data/chroma"
SQLITE_DB_PATH: str = "data/study_notes.db"


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key from environment or .env."""
    if not os.getenv("GEMINI_API_KEY", "").strip():
        load_dotenv(override=True)
    raw = os.getenv("GEMINI_API_KEY", "").strip()
    if raw.lower() in {"your_gemini_api_key_here", "your_real_api_key_here"}:
        return ""
    return raw


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    if not os.getenv("GEMINI_MODEL", "").strip():
        load_dotenv(override=True)
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    return model or "gemini-2.5-flash"


def get_gemini_embedding_model() -> str:
    """Return the configured Gemini embedding model name."""
    if not os.getenv("GEMINI_EMBEDDING_MODEL", "").strip():
        load_dotenv(override=True)
    model = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001").strip()
    return model or "gemini-embedding-001"

NAV_ITEMS: list[dict[str, str]] = [
    {"label": "Dashboard", "icon": "🏠", "desc": "Overview & quick generator"},
    {"label": "Generate Notes", "icon": "✨", "desc": "Create tailored study notes"},
    {"label": "Upload Material", "icon": "📄", "desc": "Manage PDFs & texts"},
    {"label": "Revision Mode", "icon": "🧠", "desc": "Flashcards & active recall"},
    {"label": "Quiz Generator", "icon": "📝", "desc": "Practice with MCQs"},
    {"label": "Note History", "icon": "📚", "desc": "Browse saved notes"},
    {"label": "About", "icon": "ℹ️", "desc": "Architecture & roadmap"},
]

NOTE_STYLES: list[str] = [
    "Quick Revision",
    "Detailed Notes",
    "Exam Focused",
    "Simple Explanation",
]

STUDY_MODES: list[str] = [
    "Quick Revision",
    "Detailed Notes",
    "Exam Focused",
    "Simple Explanation",
    "Flashcards",
]

NOTE_STYLE_DESCRIPTIONS: dict[str, str] = {
    "Quick Revision": "Condensed notes for last-minute review.",
    "Detailed Notes": "Comprehensive structured learning material.",
    "Exam Focused": "High-priority exam preparation.",
    "Simple Explanation": "Beginner-friendly explanations and examples.",
    "Flashcards": "Active recall cards for revision.",
}

FLASHCARD_COUNTS: list[int] = [5, 10, 15, 20]
DEFAULT_FLASHCARD_COUNT: int = 10

OUTPUT_OPTIONS: list[str] = [
    "Summary",
    "Key Concepts",
    "Definitions",
    "Examples",
    "Revision Questions",
    "MCQs",
]
