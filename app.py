"""
app.py
------
Multi-role Streamlit web application for the AI Ticket Classification RAG System.

Roles:
  - Customer (`user`): Submit tickets, review duplicate historical matches, inspect
    Explainable AI evidence, track personal analytics & history, and chat with Gemini.
  - Support Employee (`employee`): Manage assigned tickets and update resolution status
    (automatically adjusting live workload and notifying customers).
  - Administrator (`admin`): Manage users & employees, monitor KPIs and charts,
    and submit Human-in-the-Loop (HITL) category corrections to improve future triage.
"""

from __future__ import annotations

import html
import os
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.database import (
    add_employee,
    add_notification,
    assign_employee,
    change_password,
    delete_employee,
    delete_ticket,
    delete_user,
    finish_ticket,
    get_all_employees,
    get_all_tickets,
    get_all_users,
    get_employee_name,
    get_employee_tickets,
    get_notifications,
    get_ticket_owner,
    get_unread_notification_count,
    load_history,
    login_employee,
    login_user,
    mark_notifications_read,
    register_user,
    save_feedback,
    save_ticket,
    update_employee_status,
    update_ticket_status,
)
from src.gemini_ai import chat_with_ai, generate_ai_investigation, is_gemini_configured
from src.rag_classifier import CATEGORY_CONFIG, RAGTicketClassifier

INDEX_DIR = "index_store"
DATA_PATH = "data/historical_tickets.csv"

st.set_page_config(
    page_title="AI Ticket Classification",
    page_icon="🎫",
    layout="wide",
)


def _load_custom_css() -> None:
    css_path = os.path.join(os.path.dirname(__file__), "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def _init_session_state() -> None:
    defaults = {
        "logged_in": False,
        "username": "",
        "role": "",
        "employee_name": "",
        "department": "",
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


def _persist_analyzed_ticket(username: str, ticket: str, result: dict) -> dict:
    """Assign an employee once, persist the ticket, and dispatch notifications."""
    assigned_username = assign_employee(result["department"])
    assigned_name = get_employee_name(assigned_username)

    saved_result = dict(result)
    saved_result["assigned_to"] = assigned_username
    saved_result["assigned_to_name"] = assigned_name

    save_ticket(username, saved_result, ticket)
    add_notification(username, f"Your ticket ({saved_result['category']}) has been submitted.")
    add_notification(
        assigned_username,
        f"New {saved_result['priority']}-priority ticket assigned to you ({saved_result['category']}).",
    )
    return saved_result


def _pill(label: str, variant: str = "neutral", icon: str = "") -> str:
    safe_label = html.escape(label)
    prefix = f"{icon} " if icon else ""
    return f'<span class="hig-pill hig-pill-{variant}">{prefix}{safe_label}</span>'


def _priority_variant(priority: str) -> str:
    return {"High": "danger", "Medium": "warning", "Low": "info"}.get(priority, "neutral")


def _urgency_variant(urgency: str) -> str:
    return {"Critical": "danger", "High": "warning", "Medium": "info"}.get(urgency, "neutral")


def _sentiment_variant(sentiment: str) -> tuple[str, str]:
    if sentiment == "Positive":
        return "success", "😊"
    if sentiment == "Negative":
        return "danger", "😠"
    return "neutral", "😐"


def _render_empty_state(icon: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="hig-empty-state">
            <div class="hig-empty-icon">{icon}</div>
            <div class="hig-empty-title">{html.escape(title)}</div>
            <div class="hig-empty-desc">{html.escape(description)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_analysis_panel(result: dict, ai_report: dict | None) -> None:
    """Render structured RAG classification, explainability, sentiment/emotion, and evidence."""
    confidence = max(0.0, min(float(result["confidence"]), 1.0))
    sentiment = result.get("sentiment", "Neutral")
    sent_var, sent_icon = _sentiment_variant(sentiment)
    emotion = str(result.get("emotion", "neutral")).capitalize()
    urgency = result.get("urgency", "Low")
    priority = result.get("priority", "Medium")

    pills_html = "".join(
        [
            _pill(f"Priority: {priority}", _priority_variant(priority), "●"),
            _pill(f"Urgency: {urgency}", _urgency_variant(urgency), "▲"),
            _pill(f"Sentiment: {sentiment}", sent_var, sent_icon),
            _pill(f"Emotion: {emotion}", "info", "✦"),
        ]
    )

    st.markdown(
        f"""
        <div class="hig-card">
            <div class="hig-card-header">
                <div>
                    <div class="hig-eyebrow">Classification Verdict</div>
                    <div class="hig-title">{html.escape(result['category'])}</div>
                </div>
                <div>{_pill(f"{confidence * 100:.1f}% Confidence", "success" if confidence >= 0.65 else "warning", "✓")}</div>
            </div>
            <div class="hig-pill-row">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="hig-meta-grid">
            <div class="hig-meta-item">
                <div class="hig-meta-label">Department</div>
                <div class="hig-meta-value">{html.escape(str(result["department"]))}</div>
            </div>
            <div class="hig-meta-item">
                <div class="hig-meta-label">Assigned To</div>
                <div class="hig-meta-value">{html.escape(str(result.get("assigned_to_name", "Pending")))}</div>
            </div>
            <div class="hig-meta-item">
                <div class="hig-meta-label">Target ETA</div>
                <div class="hig-meta-value">{html.escape(str(result["resolution_time"]))}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(confidence)

    if result.get("used_feedback"):
        st.markdown(
            f"""
            <div class="hig-card">
                <div class="hig-eyebrow">Human-in-the-Loop Override</div>
                <div style="font-weight:600;margin-bottom:6px;">Matched Admin Correction ({result['feedback_similarity']:.1f}% similarity)</div>
                <div style="font-size:0.9rem;color:var(--text-secondary);">"{html.escape(result['feedback_ticket'])}" → <strong>{html.escape(result['feedback_corrected'])}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if ai_report is not None:
        with st.expander("🔍 Gemini Root-Cause Investigation", expanded=True):
            if ai_report["success"]:
                st.markdown(ai_report["text"])
            elif "429" in ai_report["text"]:
                st.warning("Gemini API quota reached. Local RAG analysis remains active.")
            else:
                st.info(ai_report["text"])

    st.markdown(
        f"""
        <div class="hig-card">
            <div class="hig-eyebrow">Summary &amp; Reasoning</div>
            <div style="font-weight:600;margin-bottom:6px;">{html.escape(result.get('summary', ''))}</div>
            <div style="font-size:0.9rem;color:var(--text-secondary);">{html.escape(result.get('reason', ''))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    steps = result.get("solution", [])
    if steps:
        st.subheader("Recommended Resolution")
        items_html = "".join(
            f'<li class="hig-step-item"><span class="hig-step-num">{idx}</span><span>{html.escape(step)}</span></li>'
            for idx, step in enumerate(steps, start=1)
        )
        st.markdown(f'<ul class="hig-step-list">{items_html}</ul>', unsafe_allow_html=True)

    with st.expander("✉️ Draft Customer Reply", expanded=False):
        edited_reply = st.text_area(
            "Edit Reply",
            value=result.get("reply", ""),
            height=130,
            key="suggested_reply_editor",
        )
        st.code(edited_reply, language=None)

    exp = result.get("explanation", {})
    with st.expander("🧠 Explainable AI & Retrieved Evidence", expanded=True):
        st.markdown(
            f"""
            <div class="hig-meta-grid">
                <div class="hig-meta-item">
                    <div class="hig-meta-label">Avg Similarity</div>
                    <div class="hig-meta-value">{exp.get('average_similarity', 0):.1f}%</div>
                </div>
                <div class="hig-meta-item">
                    <div class="hig-meta-label">Neighbor Vote</div>
                    <div class="hig-meta-value">{exp.get('agreement', 0)}/{exp.get('total_neighbors', 0)}</div>
                </div>
                <div class="hig-meta-item">
                    <div class="hig-meta-label">Dominant Class</div>
                    <div class="hig-meta-value">{html.escape(str(exp.get('dominant_category', 'N/A')))}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        keywords = exp.get("keywords", [])
        if keywords:
            kw_pills = "".join(
                _pill(f"{item['keyword']} ({item['score']:.2f})", "neutral")
                for item in keywords
            )
            st.markdown(
                f'<div class="hig-eyebrow" style="margin-top:8px;">Extracted Keyphrases</div><div class="hig-pill-row">{kw_pills}</div>',
                unsafe_allow_html=True,
            )

        for reason in exp.get("reasons", []):
            st.caption(f"• {reason}")

        if result.get("evidence"):
            ev_df = pd.DataFrame(result["evidence"]).rename(
                columns={"category": "Category", "similarity": "Similarity", "text": "Ticket"}
            )
            st.dataframe(ev_df, use_container_width=True, hide_index=True)


# ==================================================================
# BOOTSTRAP & AUTHENTICATION
# ==================================================================
_load_custom_css()
_init_session_state()

if not st.session_state.logged_in:
    _, center_col, _ = st.columns([1, 1.35, 1])
    with center_col:
        st.markdown(
            """
            <div style="text-align:center;margin:1.5rem 0 1.25rem 0;">
                <div style="font-size:2.4rem;line-height:1;">🎫</div>
                <h1 style="margin-top:0.4rem;">AI Support Desk</h1>
                <div class="page-subtitle" style="margin-bottom:0.5rem;">
                    Retrieval-Augmented Ticket Triage &amp; Explainable Routing
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab1, tab2 = st.tabs(["Sign In", "Create Account"])

        with tab1:
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")

            if st.button("Sign In", type="primary", use_container_width=True):
                user = login_user(username, password)
                if user:
                    if user["role"] == "employee":
                        employee = login_employee(username, password)
                        if employee:
                            st.session_state.logged_in = True
                            st.session_state.username = employee["username"]
                            st.session_state.employee_name = employee["name"]
                            st.session_state.department = employee["department"]
                            st.session_state.role = "employee"
                            st.rerun()
                    else:
                        st.session_state.logged_in = True
                        st.session_state.username = user["username"]
                        st.session_state.role = user["role"]
                        st.rerun()

                st.error("Invalid username or password.")

            st.caption("Demo accounts: `admin` / `admin123` · Employee `ahmed` / `1234`")

        with tab2:
            new_username = st.text_input("New Username", placeholder="Choose a username")
            new_password = st.text_input("New Password", type="password", placeholder="At least 4 characters")

            if st.button("Create Account", type="primary", use_container_width=True):
                if not new_username.strip() or not new_password.strip():
                    st.warning("Username and password cannot be empty.")
                elif register_user(new_username, new_password):
                    st.success("Account created! Switch to Sign In to continue.")
                else:
                    st.error("Username already exists or is reserved.")

    st.stop()


# ==================================================================
# SIDEBAR NAVIGATION (Functional Layer)
# ==================================================================
classifier = load_classifier()
unread_count = get_unread_notification_count(st.session_state.username)

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div class="sidebar-brand-icon">🎫</div>
            <div>
                <div class="sidebar-brand-title">Ticket RAG</div>
                <div class="sidebar-brand-sub">{html.escape(st.session_state.username)} · {html.escape(st.session_state.role.capitalize())}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("role") == "employee":
        pages = ["👨‍💼 Employee Dashboard"]
    else:
        notif_label = f"🔔 Notifications ({unread_count})" if unread_count > 0 else "🔔 Notifications"
        pages = [
            "🏠 Home",
            "📊 Analytics",
            "📁 History",
            "👤 Profile",
            notif_label,
            "⚙️ Settings",
            "🤖 AI Assistant",
        ]
        if st.session_state.get("role") == "admin":
            pages.append("🛠️ Admin")

    page = st.radio("Navigation", pages, key="nav_radio", label_visibility="collapsed")

    embedder_label = {
        "sentence": "all-MiniLM-L6-v2",
        "tfidf": "Hybrid TF-IDF",
        "openai": "text-embedding-3-small",
    }.get(classifier.embedder_backend, classifier.embedder_backend)

    store_label = "FAISS IndexFlatIP" if (classifier.store and "FAISS" in classifier.store.backend_name) else "NumPy Cosine"
    llm_label = (
        "GPT-4o-mini + Gemini"
        if classifier.use_llm and is_gemini_configured()
        else "GPT-4o-mini"
        if classifier.use_llm
        else "Gemini 2.5 + RAG"
        if is_gemini_configured()
        else "Offline Voting"
    )

    st.markdown(
        f"""
        <div class="sidebar-status-card">
            <div class="hig-eyebrow" style="margin-bottom:6px;">Engine Status · Ready</div>
            <div class="sidebar-status-row">
                <span class="sidebar-status-label">Embedder</span>
                <span class="sidebar-status-value">{html.escape(embedder_label)}</span>
            </div>
            <div class="sidebar-status-row">
                <span class="sidebar-status-label">Vector DB</span>
                <span class="sidebar-status-value">{html.escape(store_label)}</span>
            </div>
            <div class="sidebar-status-row">
                <span class="sidebar-status-label">Reasoning</span>
                <span class="sidebar-status-value">{html.escape(llm_label)}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("🚪 Sign Out", key="sidebar_logout", use_container_width=True):
        st.session_state.clear()
        st.rerun()


# ==================================================================
# PAGE: HOME
# ==================================================================
if page == "🏠 Home":
    st.title("🎫 AI Ticket Classification")
    st.markdown(
        '<div class="page-subtitle">Submit a support request for instant RAG retrieval, explainable routing, and automated staff assignment.</div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([0.95, 1.25], gap="large")

    with left:
        st.subheader("New Support Ticket")
        ticket_input = st.text_area(
            "Ticket description",
            label_visibility="collapsed",
            height=220,
            placeholder="Describe the issue in detail...\n\nExample: I was charged twice for my subscription this month and need a refund.",
        )
        analyze = st.button("🚀 Analyze Ticket", type="primary", use_container_width=True)

    if analyze:
        if not ticket_input.strip():
            st.warning("Please enter a ticket description.")
        else:
            with st.spinner("Retrieving historical cases & running AI analysis..."):
                result = classifier.classify(ticket_input)
                ai_report = (
                    generate_ai_investigation(
                        ticket_input, result["category"], result["department"]
                    )
                    if is_gemini_configured()
                    else None
                )

            if result.get("historical_found"):
                st.session_state.pending_submission = {
                    "ticket": ticket_input,
                    "result": result,
                    "ai_report": ai_report,
                }
            else:
                saved = _persist_analyzed_ticket(st.session_state.username, ticket_input, result)
                st.session_state.pending_submission = None
                st.session_state.last_result = saved
                st.session_state.last_ticket = ticket_input
                st.session_state.last_investigation = ai_report
                st.toast("Ticket classified and assigned!", icon="✅")

    with right:
        pending = st.session_state.pending_submission
        if pending is not None:
            res = pending["result"]
            st.markdown(
                f"""
                <div class="hig-duplicate-box">
                    <div class="hig-eyebrow" style="color:var(--info-fg);">Similar Historical Ticket Found · {res['similarity_score']:.1f}% Match</div>
                    <div style="font-weight:600;margin:4px 0 8px 0;">Category: {html.escape(res['historical_category'])}</div>
                    <div style="font-size:0.92rem;color:var(--text-primary);">"{html.escape(res['historical_ticket'])}"</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            bc1, bc2 = st.columns(2)
            if bc1.button("✅ Submit Anyway", type="primary", use_container_width=True):
                saved = _persist_analyzed_ticket(
                    st.session_state.username, pending["ticket"], res
                )
                st.session_state.last_result = saved
                st.session_state.last_ticket = pending["ticket"]
                st.session_state.last_investigation = pending["ai_report"]
                st.session_state.pending_submission = None
                st.rerun()

            if bc2.button("Dismiss", type="secondary", use_container_width=True):
                st.session_state.pending_submission = None
                st.rerun()

            _render_analysis_panel(res, pending["ai_report"])

        elif st.session_state.last_result is not None:
            _render_analysis_panel(
                st.session_state.last_result,
                st.session_state.last_investigation,
            )
        else:
            _render_empty_state(
                "✨",
                "Ready to Analyze",
                "Enter a customer ticket on the left to inspect its predicted category, sentiment, keyphrases, and nearest historical precedents.",
            )


# ==================================================================
# PAGE: ANALYTICS
# ==================================================================
elif page == "📊 Analytics":
    st.title("📊 Analytics")
    st.markdown(
        '<div class="page-subtitle">Overview of your submitted support tickets, confidence scores, and triage distribution.</div>',
        unsafe_allow_html=True,
    )
    history = load_history(st.session_state.username)

    total = len(history)
    resolved = sum(1 for x in history if x.get("status") == "Resolved")
    open_tickets = total - resolved
    avg_conf = (sum(float(x["confidence"]) for x in history) / total) if total > 0 else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Tickets", total)
    col2.metric("Resolved", resolved)
    col3.metric("Active", open_tickets)
    col4.metric("Avg Confidence", f"{avg_conf * 100:.1f}%")

    if not history:
        st.markdown("<br>", unsafe_allow_html=True)
        _render_empty_state(
            "📊",
            "No Analytics Yet",
            "Submit your first ticket on the Home page to populate category, priority, and sentiment charts.",
        )
    else:
        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Tickets by Category")
            st.bar_chart(Counter(item["category"] for item in history))
        with c2:
            st.subheader("Priority Distribution")
            st.bar_chart(Counter(item["priority"] for item in history))

        c3, c4 = st.columns(2)
        with c3:
            st.subheader("Sentiment Distribution")
            st.bar_chart(Counter(item["sentiment"] for item in history))
        with c4:
            st.subheader("Urgency Distribution")
            st.bar_chart(Counter(item["urgency"] for item in history))

        st.divider()
        st.subheader("Recent Tickets")
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)


# ==================================================================
# PAGE: PROFILE
# ==================================================================
elif page == "👤 Profile":
    st.title("👤 Profile")
    st.markdown(
        '<div class="page-subtitle">Your account summary and recent support activity.</div>',
        unsafe_allow_html=True,
    )
    history = load_history(st.session_state.username)
    total = len(history)

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Tickets", total)
    if total > 0:
        avg = sum(float(x["confidence"]) for x in history) / total
        top_cat = Counter(item["category"] for item in history).most_common(1)[0][0]
        c2.metric("Avg Confidence", f"{avg * 100:.1f}%")
        c3.metric("Top Category", top_cat)
    else:
        c2.metric("Avg Confidence", "—")
        c3.metric("Top Category", "—")

    st.markdown(
        f"""
        <div class="hig-card" style="margin-top:12px;">
            <div class="hig-eyebrow">Signed In Account</div>
            <div class="hig-title">{html.escape(st.session_state.username)}</div>
            <div class="hig-pill-row">{_pill(st.session_state.role.capitalize(), "info")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Recent Activity")
    if total > 0:
        st.dataframe(pd.DataFrame(history[:5]), use_container_width=True, hide_index=True)
    else:
        _render_empty_state("🎫", "No Tickets Yet", "Tickets you analyze will appear here.")


# ==================================================================
# PAGE: NOTIFICATIONS
# ==================================================================
elif page.startswith("🔔 Notifications"):
    st.title("🔔 Notifications")
    st.markdown(
        '<div class="page-subtitle">Updates on ticket submissions, assignments, and resolutions.</div>',
        unsafe_allow_html=True,
    )
    notifications = get_notifications(st.session_state.username)

    if not notifications:
        _render_empty_state(
            "🔔",
            "You're All Caught Up",
            "New notifications will appear here when tickets are submitted or resolved.",
        )
    else:
        if unread_count > 0:
            mark_notifications_read(st.session_state.username)
        for n in notifications:
            badge = _pill("New", "info") if not n["is_read"] else _pill("Read", "neutral")
            st.markdown(
                f"""
                <div class="hig-card" style="padding:14px 16px;margin-bottom:10px;">
                    <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;margin-bottom:4px;">
                        <span style="font-size:0.8rem;color:var(--text-muted);">{html.escape(n['created_at'])}</span>
                        {badge}
                    </div>
                    <div style="font-size:0.95rem;color:var(--text-primary);">{html.escape(n['message'])}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ==================================================================
# PAGE: ADMIN
# ==================================================================
elif page == "🛠️ Admin":
    st.title("🛠️ Admin Console")
    st.markdown(
        '<div class="page-subtitle">Manage users, staff workload, ticket triage, and Human-in-the-Loop AI corrections.</div>',
        unsafe_allow_html=True,
    )

    users = get_all_users()
    tickets = get_all_tickets()

    total_users = len(users)
    total_tickets = len(tickets)
    open_count = sum(1 for t in tickets if t["status"] == "Open")
    resolved_count = sum(1 for t in tickets if t["status"] == "Resolved")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Users", total_users)
    col2.metric("Tickets", total_tickets)
    col3.metric("Open", open_count)
    col4.metric("Resolved", resolved_count)

    st.divider()
    tab1, tab2, tab3, tab4 = st.tabs(["👥 Users", "🎫 Tickets & HITL", "📊 Charts", "🧑‍💼 Employees"])

    with tab1:
        st.subheader("Registered Accounts")
        if users:
            df_users = pd.DataFrame(users).rename(columns={"username": "Username", "role": "Role"})
            st.dataframe(df_users, use_container_width=True, hide_index=True)

            deletable_users = [u["username"] for u in users if u["username"] != "admin"]
            if deletable_users:
                st.divider()
                selected_user = st.selectbox("Select User to Remove", deletable_users)
                if st.button("Delete User", key="delete_user_btn", type="secondary"):
                    delete_user(selected_user)
                    st.success(f"User '{selected_user}' deleted.")
                    st.rerun()
        else:
            _render_empty_state("👥", "No Users", "No registered users found.")

    with tab2:
        if not tickets:
            _render_empty_state("🎫", "No Tickets Yet", "Submitted tickets will appear here for review and HITL feedback.")
        else:
            df = pd.DataFrame(tickets).rename(
                columns={
                    "id": "ID",
                    "username": "User",
                    "ticket": "Ticket",
                    "category": "Category",
                    "priority": "Priority",
                    "department": "Department",
                    "assigned_to": "Assigned To",
                    "status": "Status",
                    "created_at": "Created",
                }
            )
            df["Assigned To"] = df["Assigned To"].apply(get_employee_name)

            st.subheader("Search & Filter")
            fc1, fc2, fc3 = st.columns(3)
            keyword = fc1.text_input("Search ticket text", placeholder="Filter by keyword...")
            category_filter = fc2.selectbox(
                "Category", ["All"] + sorted(df["Category"].dropna().unique().tolist())
            )
            priority_filter = fc3.selectbox(
                "Priority", ["All"] + sorted(df["Priority"].dropna().unique().tolist())
            )

            filtered = df
            if keyword:
                filtered = filtered[filtered["Ticket"].str.contains(keyword, case=False, na=False)]
            if category_filter != "All":
                filtered = filtered[filtered["Category"] == category_filter]
            if priority_filter != "All":
                filtered = filtered[filtered["Priority"] == priority_filter]

            st.dataframe(filtered, use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("🧠 Human-in-the-Loop AI Feedback")
            if not filtered.empty:
                selected_id = st.selectbox("Select Ticket", filtered["ID"].tolist())
                selected = filtered[filtered["ID"] == selected_id].iloc[0]

                st.markdown(
                    f"""
                    <div class="hig-card">
                        <div class="hig-eyebrow">Predicted: {html.escape(str(selected['Category']))}</div>
                        <div style="font-size:0.95rem;">{html.escape(str(selected['Ticket']))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                all_categories = sorted(set(CATEGORY_CONFIG.keys()) | set(classifier.categories))
                default_idx = (
                    all_categories.index(selected["Category"])
                    if selected["Category"] in all_categories
                    else 0
                )
                correct_category = st.selectbox("Verified Category", all_categories, index=default_idx)

                if st.button("Save Feedback", type="primary"):
                    save_feedback(selected["Ticket"], selected["Category"], correct_category)
                    st.success("Feedback saved! Future similar tickets will use this correction.")

            st.divider()
            ac1, ac2 = st.columns(2)
            with ac1:
                st.subheader("Update Status")
                ticket_id = st.selectbox("Ticket ID", df["ID"].tolist(), key="status_ticket_select")
                new_status = st.selectbox("New Status", ["Open", "In Progress", "Resolved"])
                if st.button("Update Status", key="update_ticket_status", type="secondary"):
                    update_ticket_status(int(ticket_id), new_status)
                    st.success("Ticket status updated.")
                    st.rerun()

            with ac2:
                st.subheader("Remove Ticket")
                delete_id = st.selectbox("Ticket ID", df["ID"].tolist(), key="delete_ticket_select")
                if st.button("Delete Ticket", key="delete_ticket_btn", type="secondary"):
                    delete_ticket(int(delete_id))
                    st.success("Ticket deleted.")
                    st.rerun()

    with tab3:
        if not tickets:
            _render_empty_state("📊", "No Chart Data", "Charts will populate once tickets are submitted.")
        else:
            user_counter = Counter(t["username"] for t in tickets)
            category_counter = Counter(t["category"] for t in tickets)
            priority_counter = Counter(t["priority"] for t in tickets)
            status_counter = Counter(t["status"] for t in tickets)

            m1, m2 = st.columns(2)
            most_user = user_counter.most_common(1)[0]
            most_cat = category_counter.most_common(1)[0]
            m1.metric("Most Active User", most_user[0], f"{most_user[1]} Tickets")
            m2.metric("Top Category", most_cat[0], f"{most_cat[1]} Tickets")

            st.divider()
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Tickets by Category")
                st.bar_chart(category_counter)
            with c2:
                st.subheader("Tickets by Priority")
                st.bar_chart(priority_counter)

            st.subheader("Status Breakdown")
            st.bar_chart(status_counter)

            daily_counter = Counter(
                str(t["created_at"]).split(" ")[0] for t in tickets if t.get("created_at")
            )
            if daily_counter:
                st.subheader("Tickets Per Day")
                st.line_chart(dict(sorted(daily_counter.items())))

            st.divider()
            p1, p2 = st.columns(2)
            pie_colors = ["#0a84ff", "#30d158", "#ff9f0a", "#ff453a", "#bf5af2", "#64d2ff"]
            with p1:
                st.subheader("Category Share")
                fig, ax = plt.subplots()
                fig.patch.set_alpha(0.0)
                ax.set_facecolor("none")
                ax.pie(
                    category_counter.values(),
                    labels=category_counter.keys(),
                    autopct="%1.1f%%",
                    colors=pie_colors[: len(category_counter)],
                    wedgeprops={"edgecolor": "#1e293b", "linewidth": 1.5},
                    textprops={"color": "#f8fafc", "fontsize": 11, "fontweight": "bold"},
                )
                st.pyplot(fig)
                plt.close(fig)

            with p2:
                st.subheader("Priority Share")
                fig2, ax2 = plt.subplots()
                fig2.patch.set_alpha(0.0)
                ax2.set_facecolor("none")
                ax2.pie(
                    priority_counter.values(),
                    labels=priority_counter.keys(),
                    autopct="%1.1f%%",
                    colors=pie_colors[: len(priority_counter)],
                    wedgeprops={"edgecolor": "#1e293b", "linewidth": 1.5},
                    textprops={"color": "#f8fafc", "fontsize": 11, "fontweight": "bold"},
                )
                st.pyplot(fig2)
                plt.close(fig2)

    with tab4:
        st.subheader("Support Staff")
        employees = get_all_employees()
        if employees:
            emp_df = pd.DataFrame(employees).rename(
                columns={
                    "id": "ID",
                    "username": "Username",
                    "name": "Name",
                    "department": "Department",
                    "workload": "Workload",
                    "status": "Status",
                }
            )
            st.dataframe(emp_df, use_container_width=True, hide_index=True)
        else:
            emp_df = pd.DataFrame()
            _render_empty_state("🧑‍💼", "No Employees", "Add support staff below.")

        st.divider()
        st.subheader("Add Employee")
        ec1, ec2 = st.columns(2)
        emp_name = ec1.text_input("Full Name", placeholder="e.g. Tariq Nabil")
        emp_dept = ec2.selectbox(
            "Department",
            ["Finance", "Technical Support", "Account", "Product Team", "Support"],
        )
        if st.button("Add Employee", key="add_employee_btn", type="primary"):
            if not emp_name.strip():
                st.warning("Employee name cannot be empty.")
            elif add_employee(emp_name, emp_dept):
                st.success(f"Employee '{emp_name}' added (default password: 1234).")
                st.rerun()
            else:
                st.error("An employee with that username already exists.")

        if not emp_df.empty:
            st.divider()
            uc1, uc2 = st.columns(2)
            with uc1:
                st.subheader("Update Availability")
                emp_id = st.selectbox("Employee ID", emp_df["ID"].tolist(), key="emp_status_id")
                emp_status = st.selectbox("Status", ["Available", "Busy", "Offline"], key="emp_status_val")
                if st.button("Update Availability", key="update_employee_status", type="secondary"):
                    update_employee_status(int(emp_id), emp_status)
                    st.success("Employee status updated.")
                    st.rerun()

            with uc2:
                st.subheader("Remove Employee")
                del_emp_id = st.selectbox("Employee ID", emp_df["ID"].tolist(), key="delete_employee")
                if st.button("Delete Employee", key="delete_employee_btn", type="secondary"):
                    delete_employee(int(del_emp_id))
                    st.success("Employee removed.")
                    st.rerun()


# ==================================================================
# PAGE: EMPLOYEE DASHBOARD
# ==================================================================
elif page == "👨‍💼 Employee Dashboard":
    st.title("👨‍💻 Employee Workspace")
    st.markdown(
        f'<div class="page-subtitle">Welcome, {html.escape(st.session_state.employee_name)} · {html.escape(st.session_state.department)} Department</div>',
        unsafe_allow_html=True,
    )

    assigned_tickets = get_employee_tickets(st.session_state.username)
    if not assigned_tickets:
        _render_empty_state(
            "🎉",
            "Queue Clear",
            "No support tickets are currently assigned to you.",
        )
    else:
        statuses = ["Open", "In Progress", "Resolved"]
        for ticket in assigned_tickets:
            with st.expander(f"Ticket #{ticket['id']} — {ticket['category']} [{ticket['status']}]"):
                st.write(ticket["ticket"])
                st.caption(f"Priority: {ticket['priority']} · Created: {ticket['created_at']}")

                current_idx = statuses.index(ticket["status"]) if ticket["status"] in statuses else 0
                status = st.selectbox(
                    "Status",
                    statuses,
                    index=current_idx,
                    key=f"status_{ticket['id']}",
                )

                if st.button("Update Status", key=f"btn_{ticket['id']}", type="primary"):
                    if status == "Resolved":
                        finish_ticket(ticket["id"])
                        customer = get_ticket_owner(ticket["id"])
                        add_notification(
                            customer, f"Your ticket #{ticket['id']} has been resolved."
                        )
                    else:
                        update_ticket_status(ticket["id"], status)
                    st.success("Status updated.")
                    st.rerun()


# ==================================================================
# PAGE: HISTORY
# ==================================================================
elif page == "📁 History":
    st.title("📁 Ticket History")
    st.markdown(
        '<div class="page-subtitle">Search, review, and export your past ticket classifications.</div>',
        unsafe_allow_html=True,
    )
    history = load_history(st.session_state.username)

    if not history:
        _render_empty_state(
            "📁",
            "No History Yet",
            "Analyzed tickets will be logged here for search and CSV export.",
        )
    else:
        keyword = st.text_input("Search tickets", placeholder="Filter by keyword...")
        filtered = (
            [item for item in history if keyword.lower() in item["ticket"].lower()]
            if keyword
            else history
        )

        if not filtered:
            st.warning("No matching tickets found.")
        else:
            df = pd.DataFrame(filtered).rename(
                columns={
                    "id": "ID",
                    "ticket": "Ticket",
                    "category": "Category",
                    "priority": "Priority",
                    "department": "Department",
                    "assigned_to": "Assigned To",
                    "confidence": "Confidence",
                    "sentiment": "Sentiment",
                    "urgency": "Urgency",
                    "status": "Status",
                    "created_at": "Created",
                }
            )
            df["Assigned To"] = df["Assigned To"].apply(get_employee_name)
            df["Confidence"] = (df["Confidence"].astype(float) * 100).round(1).astype(str) + "%"

            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "📥 Download CSV",
                df.to_csv(index=False),
                "ticket_history.csv",
                "text/csv",
            )


# ==================================================================
# PAGE: SETTINGS
# ==================================================================
elif page == "⚙️ Settings":
    st.title("⚙️ Settings")
    st.markdown(
        '<div class="page-subtitle">Manage your account credentials and session.</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Change Password")

    new_password = st.text_input("New Password", type="password", placeholder="At least 4 characters")
    if st.button("Update Password", type="primary"):
        if not new_password.strip():
            st.warning("Password cannot be empty.")
        elif len(new_password) < 4:
            st.warning("Password must be at least 4 characters.")
        else:
            change_password(st.session_state.username, new_password)
            st.success("Password updated successfully.")

    st.divider()
    if st.button("🚪 Sign Out", key="settings_logout", type="secondary"):
        st.session_state.clear()
        st.rerun()


# ==================================================================
# PAGE: AI ASSISTANT
# ==================================================================
elif page == "🤖 AI Assistant":
    st.title("🤖 AI Ticket Assistant")
    st.markdown(
        '<div class="page-subtitle">Ask follow-up questions grounded in your most recently analyzed ticket.</div>',
        unsafe_allow_html=True,
    )

    latest = st.session_state.last_result
    ticket = st.session_state.last_ticket

    if latest is None:
        _render_empty_state(
            "🤖",
            "No Active Ticket Context",
            "Analyze a ticket on the Home page first, then return here to ask follow-up questions.",
        )
        st.stop()

    if not is_gemini_configured():
        st.warning("Set `GEMINI_API_KEY` in your `.env` file to chat with the Gemini AI Assistant.")

    for msg in st.session_state.assistant_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a question about your ticket...")
    if question:
        st.session_state.assistant_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        prompt = f"""
You are an AI customer support assistant.

Analyzed Ticket Context:
- Ticket: {ticket}
- Category: {latest['category']}
- Department: {latest['department']}
- Priority: {latest['priority']}
- Summary: {latest.get('summary', '')}
- Sentiment: {latest.get('sentiment', '')}

User Question:
{question}

Answer clearly, concisely, and professionally using the context above.
"""
        answer = chat_with_ai(prompt)
        with st.chat_message("assistant"):
            if answer["success"]:
                st.markdown(answer["text"])
            elif "429" in answer["text"]:
                st.warning("Gemini API quota reached. Please try again later.")
            else:
                st.error(answer["text"])

        st.session_state.assistant_messages.append(
            {
                "role": "assistant",
                "content": answer["text"] if answer["success"] else "AI service unavailable.",
            }
        )
