"""
shell.py
--------
Hybrid SaaS Application Shell:
- Compact collapsible sidebar with branding, avatar, role-filtered navigation,
  unread notification counter, expandable real Engine Status, and Sign Out.
- Top header bar with breadcrumb, page title, global search jump, notification
  shortcut, manual Dark/Light theme switcher, and profile shortcut.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from src.database import get_unread_notification_count
from src.gemini_ai import is_gemini_configured

PAGE_META: dict[str, tuple[str, str, str]] = {
    "home": ("Workspace / AI Triage", "AI Ticket Workspace", "Classify, route, and inspect historical RAG evidence in real time."),
    "analytics": ("Insights / Analytics", "Analytics Dashboard", "Live metrics and distributions across your support history."),
    "history": ("Records / History", "Ticket History", "Search, filter, and export your analyzed support requests."),
    "notifications": ("Inbox / Notifications", "Notification Center", "Ticket submission, assignment, and resolution alerts."),
    "profile": ("Account / Profile & Settings", "Profile & Settings", "Manage account credentials, statistics, and session preferences."),
    "assistant": ("Copilot / AI Assistant", "AI Ticket Assistant", "Ask follow-up questions grounded in your latest analyzed ticket."),
    "admin": ("Operations / Admin Console", "Admin Console", "Manage users, staff workload, ticket triage, and HITL corrections."),
    "employee": ("Operations / Queue", "Employee Workspace", "Review assigned tickets and update resolution status."),
}


def get_pages_for_role(role: str) -> list[tuple[str, str]]:
    """Return ordered `(page_key, display_label)` tuples for the signed-in role."""
    if role == "employee":
        return [
            ("employee", "💼  Ticket Queue"),
            ("notifications", "🔔  Notifications"),
            ("profile", "⚙️  Profile & Settings"),
        ]

    pages = [
        ("home", "✦  AI Workspace"),
        ("analytics", "📊  Analytics"),
        ("history", "📁  History"),
        ("notifications", "🔔  Notifications"),
        ("assistant", "🤖  AI Assistant"),
        ("profile", "⚙️  Profile & Settings"),
    ]
    if role == "admin":
        pages.insert(1, ("admin", "🛠️  Admin Console"))
    return pages


def _initials(name: str) -> str:
    parts = [p for p in name.strip().replace("_", " ").split() if p]
    if not parts:
        return "U"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[1][0]).upper()


def render_shell(classifier: Any) -> str:
    """Render compact sidebar + top header bar and return the active `page_key`."""
    username = st.session_state.get("username", "user")
    role = st.session_state.get("role", "user")
    display_name = st.session_state.get("employee_name") or username
    unread_count = get_unread_notification_count(username)

    pages = get_pages_for_role(role)
    valid_keys = [k for k, _ in pages]

    if st.session_state.get("active_page") not in valid_keys:
        st.session_state.active_page = valid_keys[0]

    # Build display labels with live unread count badge
    key_to_label = {}
    label_to_key = {}
    for key, label in pages:
        disp = f"🔔  Notifications ({unread_count})" if key == "notifications" and unread_count > 0 else label
        key_to_label[key] = disp
        label_to_key[disp] = key

    with st.sidebar:
        st.markdown(
            """
            <div class="saas-brand">
                <div class="saas-brand-mark">◈</div>
                <div>
                    <div class="saas-brand-name">TriageRAG</div>
                    <div class="saas-brand-tag">Enterprise Ticket AI</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="saas-user-card">
                <div class="saas-avatar">{html.escape(_initials(display_name))}</div>
                <div>
                    <div class="saas-user-name">{html.escape(display_name)}</div>
                    <div class="saas-user-role">{html.escape(role)}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="saas-nav-label">Navigation</div>', unsafe_allow_html=True)

        current_label = key_to_label[st.session_state.active_page]
        selected_label = st.radio(
            "Navigation",
            options=list(key_to_label.values()),
            index=list(key_to_label.values()).index(current_label),
            key="sidebar_nav_radio",
            label_visibility="collapsed",
        )
        selected_key = label_to_key[selected_label]
        if selected_key != st.session_state.active_page:
            st.session_state.active_page = selected_key
            st.rerun()

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # Real Engine Status inside compact expandable section
        embedder_map = {
            "sentence": "MiniLM-L6-v2",
            "tfidf": "Hybrid TF-IDF",
            "openai": "OpenAI-3-Small",
        }
        embedder_val = embedder_map.get(classifier.embedder_backend, classifier.embedder_backend)
        vector_val = (
            "FAISS IndexFlatIP"
            if (classifier.store and "FAISS" in classifier.store.backend_name)
            else "NumPy Cosine"
            if classifier.store
            else "Uninitialized"
        )
        indexed_count = len(classifier.store) if classifier.store else 0
        reasoning_val = (
            "GPT-4o-mini + Gemini"
            if classifier.use_llm and is_gemini_configured()
            else "GPT-4o-mini"
            if classifier.use_llm
            else "Gemini + RAG Vote"
            if is_gemini_configured()
            else "RAG Voting (Offline)"
        )

        with st.expander("Engine Status · Ready", expanded=False):
            st.markdown(
                f"""
                <div class="saas-engine-row">
                    <span class="saas-engine-key">Embedding</span>
                    <span class="saas-engine-val">{html.escape(embedder_val)}</span>
                </div>
                <div class="saas-engine-row">
                    <span class="saas-engine-key">Vector DB</span>
                    <span class="saas-engine-val">{html.escape(vector_val)}</span>
                </div>
                <div class="saas-engine-row">
                    <span class="saas-engine-key">Indexed</span>
                    <span class="saas-engine-val">{indexed_count} tickets</span>
                </div>
                <div class="saas-engine-row">
                    <span class="saas-engine-key">Reasoning</span>
                    <span class="saas-engine-val">{html.escape(reasoning_val)}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        if st.button("Sign Out", key="sidebar_signout", type="secondary", use_container_width=True):
            theme_keep = st.session_state.get("ui_theme", "dark")
            st.session_state.clear()
            st.session_state.ui_theme = theme_keep
            st.rerun()

    # ==================================================================
    # TOP HEADER BAR
    # ==================================================================
    active_key = st.session_state.active_page
    breadcrumb, title, subtitle = PAGE_META.get(active_key, ("App", "Dashboard", ""))
    active_theme = st.session_state.get("ui_theme", "dark")

    h_title, h_search, h_actions = st.columns([2.0, 1.35, 1.95], vertical_alignment="center")

    with h_title:
        st.markdown(
            f"""
            <div style="padding:2px 0 6px 0;">
                <div class="saas-breadcrumb">{html.escape(breadcrumb)}</div>
                <div class="saas-page-title">{html.escape(title)}</div>
                <div class="saas-page-desc">{html.escape(subtitle)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with h_search:
        if role != "employee":
            q = st.text_input(
                "Global search",
                value=st.session_state.get("global_search", ""),
                placeholder="🔍 Search history...",
                label_visibility="collapsed",
                key="header_search_input",
            )
            if q != st.session_state.get("global_search", ""):
                st.session_state.global_search = q
                if q.strip() and active_key not in ("history", "admin"):
                    st.session_state.active_page = "history"
                    st.rerun()

    with h_actions:
        b_notif, b_theme, b_prof = st.columns([0.9, 1.1, 1.1])
        with b_notif:
            notif_btn = f"🔔 {unread_count}"
            if st.button(notif_btn, key="hdr_notif", help="Notification Center", use_container_width=True):
                st.session_state.active_page = "notifications"
                st.rerun()
        with b_theme:
            theme_label = "☀️ Light" if active_theme == "dark" else "🌙 Dark"
            if st.button(theme_label, key="hdr_theme", help="Switch Dark / Light appearance", use_container_width=True):
                st.session_state.ui_theme = "light" if active_theme == "dark" else "dark"
                st.rerun()
        with b_prof:
            if st.button("👤 Profile", key="hdr_profile", help="Profile & Settings", use_container_width=True):
                st.session_state.active_page = "profile"
                st.rerun()

    st.markdown(
        "<hr style='border:none;border-top:1px solid var(--border-subtle);margin:4px 0 18px 0;'>",
        unsafe_allow_html=True,
    )
    return active_key
