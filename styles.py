"""Custom CSS styling for a modern Education / AI Streamlit interface."""

import streamlit as st


def inject_custom_css() -> None:
    """Inject global CSS for cards, hero banner, sidebar, and spacing."""
    st.markdown(
        """
        <style>
        /* Global page layout & spacing */
        .block-container {
            padding-top: 1.75rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0F172A 0%, #1E1B4B 100%);
            color: #F8FAFC;
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }

        section[data-testid="stSidebar"] * {
            color: #E2E8F0;
        }

        section[data-testid="stSidebar"] .stButton > button {
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            background: rgba(255, 255, 255, 0.04);
            color: #E2E8F0;
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 10px;
            padding: 0.62rem 0.9rem;
            font-weight: 500;
            transition: all 0.18s ease;
        }

        section[data-testid="stSidebar"] .stButton > button:hover {
            background: rgba(99, 102, 241, 0.24);
            border-color: rgba(129, 140, 248, 0.55);
            color: #FFFFFF;
            transform: translateX(2px);
        }

        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #4F46E5 0%, #2563EB 100%);
            border-color: #6366F1;
            color: #FFFFFF;
            font-weight: 600;
            box-shadow: 0 6px 16px rgba(79, 70, 229, 0.35);
        }

        /* Brand card in sidebar */
        .sidebar-brand {
            background: rgba(255, 255, 255, 0.07);
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 14px;
            padding: 1rem 1rem 0.9rem 1rem;
            margin-bottom: 1rem;
        }

        .sidebar-brand-row {
            display: flex;
            align-items: center;
            gap: 0.75rem;
        }

        .sidebar-logo {
            width: 42px;
            height: 42px;
            border-radius: 11px;
            background: linear-gradient(135deg, #6366F1 0%, #06B6D4 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 1.35rem;
            box-shadow: 0 6px 14px rgba(6, 182, 212, 0.28);
            flex-shrink: 0;
        }

        .sidebar-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #FFFFFF !important;
            line-height: 1.25;
            margin: 0;
        }

        .sidebar-subtitle {
            font-size: 0.76rem;
            color: #94A3B8 !important;
            margin-top: 0.15rem;
        }

        .sidebar-phase-card {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(99, 102, 241, 0.35);
            border-radius: 12px;
            padding: 0.85rem;
            margin-top: 1rem;
            font-size: 0.8rem;
        }

        .sidebar-phase-badge {
            display: inline-block;
            background: rgba(6, 182, 212, 0.18);
            color: #67E8F9 !important;
            border: 1px solid rgba(6, 182, 212, 0.38);
            border-radius: 999px;
            padding: 0.15rem 0.55rem;
            font-size: 0.72rem;
            font-weight: 600;
            margin-bottom: 0.45rem;
        }

        /* Hero banner */
        .hero-card {
            background: linear-gradient(135deg, #EEF2FF 0%, #E0F2FE 55%, #F8FAFC 100%);
            border: 1px solid #C7D2FE;
            border-radius: 18px;
            padding: 1.75rem 2rem;
            margin-bottom: 1.35rem;
            box-shadow: 0 8px 24px rgba(79, 70, 229, 0.07);
        }

        .hero-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background: #FFFFFF;
            color: #4338CA;
            border: 1px solid #C7D2FE;
            border-radius: 999px;
            padding: 0.25rem 0.75rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin-bottom: 0.7rem;
        }

        .hero-title {
            font-size: 2.05rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0 0 0.4rem 0;
            letter-spacing: -0.02em;
        }

        .hero-subtitle {
            font-size: 1.05rem;
            color: #334155;
            margin: 0;
            line-height: 1.55;
        }

        /* Metric & info cards */
        .metric-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
        }

        .metric-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.35rem;
        }

        .metric-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #0F172A;
            margin-bottom: 0.2rem;
        }

        .metric-caption {
            font-size: 0.82rem;
            color: #475569;
        }

        /* Section cards */
        .ui-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 16px;
            padding: 1.35rem 1.45rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.04);
        }

        .ui-card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.75rem;
        }

        .ui-card-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
        }

        .badge {
            display: inline-block;
            padding: 0.2rem 0.62rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: #EEF2FF;
            color: #4338CA;
            border: 1px solid #C7D2FE;
        }

        .badge-teal {
            background: #ECFEFF;
            color: #0E7490;
            border-color: #A5F3FC;
        }

        .badge-amber {
            background: #FFFBEB;
            color: #B45309;
            border-color: #FDE68A;
        }

        /* Output note cards */
        .note-section-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 5px solid #4F46E5;
            border-radius: 14px;
            padding: 1.2rem 1.35rem;
            margin-bottom: 1rem;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
        }

        .note-section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #1E293B;
            margin-bottom: 0.55rem;
        }

        .note-section-body {
            color: #334155;
            font-size: 0.95rem;
            line-height: 1.65;
        }

        /* Flashcard styling */
        .flashcard {
            background: linear-gradient(145deg, #FFFFFF 0%, #F8FAFC 100%);
            border: 1px solid #CBD5E1;
            border-top: 5px solid #4F46E5;
            border-radius: 16px;
            padding: 1.6rem;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.06);
            margin: 0.75rem 0 1rem 0;
        }

        .flashcard-tag {
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: #4F46E5;
            margin-bottom: 0.55rem;
        }

        .flashcard-text {
            font-size: 1.12rem;
            font-weight: 600;
            color: #0F172A;
            line-height: 1.55;
        }

        /* Primary CTA button polish */
        div[data-testid="stButton"] > button[kind="primary"] {
            border-radius: 10px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
