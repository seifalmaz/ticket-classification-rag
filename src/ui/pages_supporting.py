"""
pages_supporting.py
-------------------
Supporting application pages:
- Analytics
- History
- Notifications
- Profile & Settings
- AI Assistant (Gemini)
"""

from __future__ import annotations

import html
import re
from collections import Counter

import pandas as pd
import streamlit as st

from src.database import (
    change_password,
    get_employee_name,
    get_notifications,
    load_history,
    mark_notifications_read,
)
from src.gemini_ai import chat_with_ai, is_gemini_configured

from .components import (
    render_bar_chart,
    render_empty_state,
    render_kpi_grid,
    status_pill,
)
from .theme import get_chart_style


def render_analytics_page() -> None:
    """Render personal analytics KPIs, 4 clean charts, and recent activity."""
    username = st.session_state.get("username", "")
    history = load_history(username)

    total = len(history)
    resolved = sum(1 for item in history if item.get("status") == "Resolved")
    active = total - resolved
    avg_conf = (sum(float(item["confidence"]) for item in history) / total) if total > 0 else 0.0

    render_kpi_grid(
        [
            {"label": "Total Tickets", "value": str(total)},
            {"label": "Resolved Tickets", "value": str(resolved)},
            {"label": "Active Tickets", "value": str(active)},
            {"label": "Avg Confidence", "value": f"{avg_conf * 100:.1f}%" if total > 0 else "—"},
        ]
    )

    if not history:
        render_empty_state(
            "📊",
            "No Analytics Data Yet",
            "Analyze and submit a ticket in the AI Workspace to populate your charts and activity table.",
        )
        return

    style = get_chart_style()
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Tickets by Category")
        render_bar_chart(Counter(x["category"] for x in history), "Category", color_hex=str(style["primary"]))
    with c2:
        st.subheader("Priority Distribution")
        render_bar_chart(Counter(x["priority"] for x in history), "Priority", color_hex=str(style["secondary"]))

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Sentiment Distribution")
        render_bar_chart(Counter(x["sentiment"] for x in history), "Sentiment", color_hex=str(style["primary"]))
    with c4:
        st.subheader("Urgency Distribution")
        render_bar_chart(Counter(x["urgency"] for x in history), "Urgency", color_hex=str(style["secondary"]))

    st.divider()
    st.subheader("Recent Tickets")
    recent_df = pd.DataFrame(history[:10]).rename(
        columns={
            "id": "ID",
            "ticket": "Ticket",
            "category": "Category",
            "priority": "Priority",
            "department": "Department",
            "assigned_to": "Assigned Employee",
            "confidence": "Confidence",
            "sentiment": "Sentiment",
            "urgency": "Urgency",
            "status": "Status",
            "created_at": "Created",
        }
    )
    recent_df["Assigned Employee"] = recent_df["Assigned Employee"].apply(get_employee_name)
    recent_df["Confidence"] = (recent_df["Confidence"].astype(float) * 100).round(1).astype(str) + "%"
    st.dataframe(recent_df, use_container_width=True, hide_index=True)


def render_history_page() -> None:
    """Render searchable, filterable ticket history with filtered CSV export."""
    username = st.session_state.get("username", "")
    history = load_history(username)

    if not history:
        render_empty_state(
            "📁",
            "No Ticket History",
            "Your submitted tickets will appear here with search, filtering, and CSV export.",
        )
        return

    df = pd.DataFrame(history)
    df["customer"] = username
    df["assigned_employee"] = df["assigned_to"].apply(get_employee_name)

    f1, f2, f3, f4 = st.columns(4)
    default_kw = st.session_state.get("global_search", "")
    keyword = f1.text_input("Search", value=default_kw, placeholder="Search ticket text...", key="hist_kw")
    cat_flt = f2.selectbox("Category", ["All"] + sorted(df["category"].dropna().unique().tolist()), key="hist_cat")
    pri_flt = f3.selectbox("Priority", ["All"] + sorted(df["priority"].dropna().unique().tolist()), key="hist_pri")
    sts_flt = f4.selectbox("Status", ["All"] + sorted(df["status"].dropna().unique().tolist()), key="hist_sts")

    filtered = df
    if keyword:
        mask = (
            filtered["ticket"].str.contains(keyword, case=False, na=False)
            | filtered["category"].str.contains(keyword, case=False, na=False)
            | filtered["assigned_employee"].str.contains(keyword, case=False, na=False)
            | filtered["status"].str.contains(keyword, case=False, na=False)
        )
        filtered = filtered[mask]
    if cat_flt != "All":
        filtered = filtered[filtered["category"] == cat_flt]
    if pri_flt != "All":
        filtered = filtered[filtered["priority"] == pri_flt]
    if sts_flt != "All":
        filtered = filtered[filtered["status"] == sts_flt]

    if filtered.empty:
        render_empty_state("🔍", "No Matching Records", "Try clearing one or more search filters.")
        return

    display_df = filtered[
        [
            "id",
            "customer",
            "category",
            "assigned_employee",
            "priority",
            "status",
            "confidence",
            "created_at",
            "ticket",
        ]
    ].rename(
        columns={
            "id": "ID",
            "customer": "Customer",
            "category": "Category",
            "assigned_employee": "Assigned Employee",
            "priority": "Priority",
            "status": "Status",
            "confidence": "Confidence",
            "created_at": "Created Date",
            "ticket": "Ticket",
        }
    )
    display_df["Confidence"] = (display_df["Confidence"].astype(float) * 100).round(1).astype(str) + "%"

    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Export Filtered CSV",
        display_df.to_csv(index=False),
        "ticket_history.csv",
        "text/csv",
        type="secondary",
    )


def render_notifications_page() -> None:
    """Render notification center with unread count and mark-as-read persistence."""
    username = st.session_state.get("username", "")
    notifications = get_notifications(username)
    unread = sum(1 for n in notifications if not n["is_read"])

    c_info, c_act = st.columns([3, 1], vertical_alignment="center")
    with c_info:
        st.markdown(
            f"**{len(notifications)}** total notifications · **{unread}** unread"
        )
    with c_act:
        if unread > 0 and st.button("Mark All Read", type="secondary", use_container_width=True, key="notif_mark_read"):
            mark_notifications_read(username)
            st.rerun()

    if not notifications:
        render_empty_state(
            "🔔",
            "All Caught Up",
            "Notifications for ticket submissions, assignments, and resolutions will appear here.",
        )
        return

    # Persist read state on viewing after rendering unread indicators for this visit
    for n in notifications:
        is_new = not n["is_read"]
        badge = status_pill("New", "violet", "●") if is_new else status_pill("Read", "neutral", "✓")

        ticket_match = re.search(r"#(\d+)", str(n["message"]))
        ticket_badge = status_pill(f"Ticket #{ticket_match.group(1)}", "ice") if ticket_match else ""

        title = "Ticket Resolved" if "resolved" in n["message"].lower() else (
            "New Assignment" if "assigned" in n["message"].lower() else "Ticket Update"
        )

        st.markdown(
            f"""
            <div class="saas-card" style="padding:14px 16px;margin-bottom:10px;">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
                    <div style="display:flex;align-items:center;gap:8px;">
                        <strong style="font-size:0.92rem;color:var(--text-primary);">{html.escape(title)}</strong>
                        {ticket_badge}
                    </div>
                    <div style="display:flex;align-items:center;gap:8px;">
                        <span style="font-size:0.78rem;color:var(--text-secondary);">{html.escape(str(n['created_at']))}</span>
                        {badge}
                    </div>
                </div>
                <div style="font-size:0.88rem;color:var(--text-secondary);">{html.escape(str(n['message']))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if unread > 0:
        mark_notifications_read(username)


def render_profile_settings_page() -> None:
    """Render account info, personal ticket stats, password update, and Sign Out."""
    username = st.session_state.get("username", "")
    role = st.session_state.get("role", "user")
    history = load_history(username)

    total = len(history)
    resolved = sum(1 for x in history if x.get("status") == "Resolved")
    top_cat = Counter(x["category"] for x in history).most_common(1)[0][0] if total > 0 else "—"

    st.markdown(
        f"""
        <div class="saas-card">
            <div class="saas-eyebrow">Account Details</div>
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
                <div>
                    <div class="saas-verdict-category" style="font-size:1.35rem;">{html.escape(username)}</div>
                    <div style="font-size:0.85rem;color:var(--text-secondary);margin-top:2px;">Authenticated session</div>
                </div>
                <div class="saas-pill-row" style="margin-top:0;">
                    {status_pill(f"Role: {role.capitalize()}", "violet", "◈")}
                    {status_pill("Status: Signed In", "success", "●")}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if role != "employee":
        render_kpi_grid(
            [
                {"label": "Submitted Tickets", "value": str(total)},
                {"label": "Resolved", "value": str(resolved)},
                {"label": "Most Common Category", "value": str(top_cat)},
            ]
        )

    st.divider()
    st.subheader("Security · Change Password")
    show_pw = st.checkbox("Show password fields", key="settings_show_pw")
    pw1 = st.text_input(
        "New Password",
        type="default" if show_pw else "password",
        placeholder="Minimum 4 characters",
        key="settings_pw_1",
    )
    pw2 = st.text_input(
        "Confirm New Password",
        type="default" if show_pw else "password",
        placeholder="Re-enter new password",
        key="settings_pw_2",
    )

    c_upd, c_out = st.columns([1.2, 1])
    with c_upd:
        if st.button("Update Password", type="primary", use_container_width=True, key="settings_upd_pw_btn"):
            if not pw1.strip():
                st.warning("Password cannot be empty.")
            elif len(pw1) < 4:
                st.warning("Password must be at least 4 characters.")
            elif pw1 != pw2:
                st.error("Passwords do not match.")
            else:
                change_password(username, pw1)
                st.success("Password updated successfully.")
    with c_out:
        if st.button("Sign Out", type="secondary", use_container_width=True, key="settings_signout_btn"):
            theme_keep = st.session_state.get("ui_theme", "dark")
            st.session_state.clear()
            st.session_state.ui_theme = theme_keep
            st.rerun()


def render_ai_assistant_page() -> None:
    """Render conversational Gemini AI Assistant grounded in the latest analyzed ticket."""
    latest = st.session_state.get("last_result")
    ticket = st.session_state.get("last_ticket", "")

    if latest is None:
        render_empty_state(
            "🤖",
            "No Ticket Context Yet",
            "Analyze a support ticket in the AI Workspace first, then ask follow-up questions grounded in that analysis.",
        )
        return

    st.markdown(
        f"""
        <div class="saas-card-subtle">
            <div class="saas-eyebrow">Active Ticket Context · {html.escape(str(latest['category']))} ({html.escape(str(latest['priority']))} Priority)</div>
            <div style="font-size:0.9rem;color:var(--text-primary);">{html.escape(ticket)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not is_gemini_configured():
        st.info(
            "Gemini AI Assistant is unavailable because `GEMINI_API_KEY` is not set in your `.env` file. "
            "Offline RAG classification and Explainable AI continue working without an API key."
        )

    for msg in st.session_state.assistant_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    question = st.chat_input("Ask a follow-up question about this ticket...")
    if question:
        st.session_state.assistant_messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        if not is_gemini_configured():
            err_msg = "Cannot generate a Gemini response: `GEMINI_API_KEY` is not configured."
            with st.chat_message("assistant"):
                st.warning(err_msg)
            st.session_state.assistant_messages.append({"role": "assistant", "content": err_msg})
            return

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

Answer clearly, concisely, and professionally using only the context above.
"""
        with st.spinner("Generating response..."):
            answer = chat_with_ai(prompt)

        with st.chat_message("assistant"):
            if answer["success"]:
                st.markdown(answer["text"])
                reply_text = answer["text"]
            else:
                st.error(answer["text"])
                reply_text = answer["text"]

        st.session_state.assistant_messages.append({"role": "assistant", "content": reply_text})
