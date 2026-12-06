"""Main entrypoint for AI Study Notes Generator (Phase 1)."""

import streamlit as st

from src.components.flashcards import init_study_session_state
from src.components.pdf_helpers import init_pdf_session_state
from src.components.sidebar import render_sidebar
from src.components.study_runner import init_quiz_session_state
from src.config import CONFIG
from src.mock_data import get_initial_history
from src.services.database_service import DatabaseServiceError, initialize_database
from src.styles import inject_custom_css
from src.views.about import render_about
from src.views.dashboard import render_dashboard
from src.views.generate_notes import render_generate_notes
from src.views.note_history import render_note_history
from src.views.quiz_generator import render_quiz_generator
from src.views.revision_mode import render_revision_mode
from src.views.upload_material import render_upload_material


def init_session_state() -> None:
    """Initialize default session state entries once per user session."""
    if "note_history" not in st.session_state:
        st.session_state["note_history"] = get_initial_history()
    init_pdf_session_state()
    init_study_session_state()
    init_quiz_session_state()


def main() -> None:
    """Configure page, apply theme, and route to the selected view."""
    st.set_page_config(
        page_title=f"{CONFIG.app_name} — {CONFIG.app_tagline}",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_custom_css()
    init_session_state()

    try:
        initialize_database()
    except DatabaseServiceError as exc:
        st.warning(str(exc))

    active_page = render_sidebar()

    page_routes = {
        "Dashboard": render_dashboard,
        "Generate Notes": render_generate_notes,
        "Upload Material": render_upload_material,
        "Revision Mode": render_revision_mode,
        "Quiz Generator": render_quiz_generator,
        "Note History": render_note_history,
        "About": render_about,
    }

    render_fn = page_routes.get(active_page, render_dashboard)
    render_fn()


if __name__ == "__main__":
    main()
