"""
app.py
------
Enterprise SaaS Streamlit entrypoint for the AI Ticket Classification & Triage System (RAG).

Architecture:
- `style.css` + `src/ui/theme.py`         : Midnight Blue Dark & complementary Light palettes
- `src/ui/components.py`                  : Reusable KPI cards, pills, empty states, Altair charts
- `src/ui/auth.py`                        : Centered Sign In / Create Account experience
- `src/ui/shell.py`                       : Hybrid navigation shell (sidebar + top header)
- `src/ui/pages_workspace.py`             : AI Ticket Workspace & Employee Queue
- `src/ui/pages_admin.py`                 : Admin Console (Users, Tickets & HITL, Charts, Employees)
- `src/ui/pages_supporting.py`            : Analytics, History, Notifications, Profile & AI Assistant
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from src.rag_classifier import RAGTicketClassifier
from src.ui.auth import render_auth_screen
from src.ui.pages_admin import render_admin_console
from src.ui.pages_supporting import (
    render_ai_assistant_page,
    render_analytics_page,
    render_history_page,
    render_notifications_page,
    render_profile_settings_page,
)
from src.ui.pages_workspace import render_employee_workspace, render_home_workspace
from src.ui.shell import render_shell
from src.ui.theme import inject_design_system

INDEX_DIR = "index_store"
DATA_PATH = "data/historical_tickets.csv"

st.set_page_config(
    page_title="TriageRAG · AI Ticket Classification",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    defaults = {
        "ui_theme": "dark",
        "logged_in": False,
        "username": "",
        "role": "",
        "employee_name": "",
        "department": "",
        "active_page": "home",
        "global_search": "",
        "assistant_messages": [],
        "last_result": None,
        "last_ticket": "",
        "last_investigation": None,
        "pending_submission": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource
def load_classifier() -> RAGTicketClassifier:
    """Load the RAG classifier, auto-building the index or falling back to TF-IDF if needed."""
    preferred_backend = os.getenv("EMBEDDER_BACKEND", "sentence").lower().strip()
    try:
        classifier = RAGTicketClassifier(embedder_backend=preferred_backend, top_k=5)
        backend_used = preferred_backend
    except Exception:
        classifier = RAGTicketClassifier(embedder_backend="tfidf", top_k=5)
        backend_used = "tfidf"

    metadata_path = os.path.join(INDEX_DIR, "metadata.pkl")
    if os.path.exists(metadata_path):
        try:
            classifier.load(INDEX_DIR, embedder_backend=backend_used)
            return classifier
        except Exception:
            pass

    df = pd.read_csv(DATA_PATH)
    ticket_ids = df["ticket_id"].tolist() if "ticket_id" in df.columns else list(range(len(df)))
    classifier.build_index(
        texts=df["text"].tolist(),
        categories=df["category"].tolist(),
        ticket_ids=ticket_ids,
    )
    classifier.save(INDEX_DIR)
    return classifier


def main() -> None:
    _init_session_state()
    inject_design_system(os.path.dirname(os.path.abspath(__file__)))

    if not st.session_state.logged_in:
        render_auth_screen()
        return

    classifier = load_classifier()
    active_page = render_shell(classifier)
    role = st.session_state.get("role", "user")

    if active_page == "employee" and role == "employee":
        render_employee_workspace()
    elif active_page == "home" and role != "employee":
        render_home_workspace(classifier)
    elif active_page == "admin" and role == "admin":
        render_admin_console(classifier)
    elif active_page == "analytics" and role != "employee":
        render_analytics_page()
    elif active_page == "history" and role != "employee":
        render_history_page()
    elif active_page == "notifications":
        render_notifications_page()
    elif active_page == "assistant" and role != "employee":
        render_ai_assistant_page()
    elif active_page == "profile":
        render_profile_settings_page()
    else:
        if role == "employee":
            render_employee_workspace()
        else:
            render_home_workspace(classifier)


if __name__ == "__main__":
    main()
