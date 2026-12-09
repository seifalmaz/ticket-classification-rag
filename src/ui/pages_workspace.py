"""
pages_workspace.py
------------------
Role-specific operational workspaces:
- Customer & Admin Home: Coordinated 3-area AI Ticket Workspace
  (Ticket Composer, Ticket Context & Duplicate Guard, AI Analysis & Results).
- Employee Dashboard: Assigned ticket queue with live status workflow.
"""

from __future__ import annotations

import html
from typing import Any

import pandas as pd
import streamlit as st

from src.database import (
    add_notification,
    assign_employee,
    finish_ticket,
    get_employee_name,
    get_employee_tickets,
    get_ticket_owner,
    load_history,
    save_ticket,
    update_ticket_status,
)
from src.gemini_ai import generate_ai_investigation, is_gemini_configured

from .components import (
    priority_variant,
    render_empty_state,
    render_kpi_grid,
    render_meta_grid,
    render_step_list,
    sentiment_pill,
    status_pill,
    ticket_status_pill,
    urgency_variant,
)


def _persist_ticket(username: str, ticket_text: str, result: dict[str, Any]) -> dict[str, Any]:
    """Assign least-loaded employee, persist ticket, and send notifications."""
    assigned_username = assign_employee(result["department"])
    assigned_name = get_employee_name(assigned_username)

    saved = dict(result)
    saved["assigned_to"] = assigned_username
    saved["assigned_to_name"] = assigned_name

    ticket_id = save_ticket(username, saved, ticket_text)
    saved["saved_ticket_id"] = ticket_id

    add_notification(
        username,
        f"Ticket #{ticket_id} ({saved['category']}) submitted and routed to {assigned_name}.",
    )
    add_notification(
        assigned_username,
        f"Ticket #{ticket_id} ({saved['priority']} priority · {saved['category']}) assigned to you.",
    )
    return saved


def _render_analysis_results(result: dict[str, Any], ai_report: dict[str, Any] | None) -> None:
    """Render AI Classification Verdict, Routing, Summary, Resolution, Reply & Evidence."""
    confidence = max(0.0, min(float(result.get("confidence", 0.0)), 1.0))
    priority = str(result.get("priority", "Medium"))
    urgency = str(result.get("urgency", "Low"))
    sentiment = str(result.get("sentiment", "Neutral"))
    emotion = str(result.get("emotion", "neutral")).capitalize()

    conf_pill = status_pill(
        f"{confidence * 100:.1f}% Confidence",
        "success" if confidence >= 0.65 else "warning",
        "✓",
    )
    pills_html = "".join(
        [
            status_pill(f"Priority: {priority}", priority_variant(priority), "●"),
            status_pill(f"Urgency: {urgency}", urgency_variant(urgency), "▲"),
            sentiment_pill(sentiment),
            status_pill(f"Emotion: {emotion}", "violet", "✦"),
        ]
    )

    st.markdown(
        f"""
        <div class="saas-card-elevated">
            <div style="display:flex;justify-content:space-between;align-items:flex-start;gap:12px;flex-wrap:wrap;">
                <div>
                    <div class="saas-eyebrow">Classification Verdict</div>
                    <div class="saas-verdict-category">{html.escape(str(result['category']))}</div>
                </div>
                <div>{conf_pill}</div>
            </div>
            <div class="saas-pill-row">{pills_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(confidence)

    # Routing Information
    assigned_display = result.get("assigned_to_name") or "Pending Submission"
    render_meta_grid(
        [
            ("Department", str(result.get("department", "Support"))),
            ("Assigned Employee", str(assigned_display)),
            ("Target ETA", str(result.get("resolution_time", "Unknown"))),
        ]
    )

    if result.get("used_feedback"):
        st.markdown(
            f"""
            <div class="saas-card-subtle">
                <div class="saas-eyebrow" style="color:var(--accent-violet);">Human-in-the-Loop Override · {result['feedback_similarity']:.1f}% Match</div>
                <div style="font-size:0.9rem;color:var(--text-primary);margin-top:4px;">
                    Matched admin-verified precedent: "{html.escape(str(result['feedback_ticket']))}" → <strong>{html.escape(str(result['feedback_corrected']))}</strong>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Summary & Internal Reasoning (clearly separated)
    method_labels = {
        "rag_similarity_voting": "Offline RAG Similarity Voting",
        "llm_rag": "OpenAI GPT-4o-mini + RAG Context",
        "human_feedback": "Administrator Feedback Match",
    }
    method_label = method_labels.get(str(result.get("method", "")), str(result.get("method", "RAG")))
    st.markdown(
        f"""
        <div class="saas-card">
            <div class="saas-eyebrow">Customer Summary</div>
            <div style="font-weight:600;font-size:0.96rem;color:var(--text-primary);margin-bottom:10px;">
                {html.escape(str(result.get('summary', 'No summary available.')))}
            </div>
            <div class="saas-eyebrow">Routing &amp; Classification Reasoning ({html.escape(method_label)})</div>
            <div style="font-size:0.88rem;color:var(--text-secondary);line-height:1.45;">
                {html.escape(str(result.get('reason', 'Classified via vector similarity retrieval.')))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Optional Gemini Investigation
    if ai_report is not None:
        with st.expander("🔍 Gemini Root-Cause Investigation", expanded=True):
            if ai_report["success"]:
                st.markdown(ai_report["text"])
            elif "429" in ai_report["text"]:
                st.warning("Gemini API quota reached. Local RAG triage remains operational.")
            else:
                st.error(ai_report["text"])
    elif not is_gemini_configured():
        st.caption("Optional: configure `GEMINI_API_KEY` in `.env` to enable Gemini root-cause investigation.")

    # Recommended Resolution
    steps = result.get("solution", [])
    if steps:
        st.markdown('<div class="saas-eyebrow" style="margin:12px 0 4px 2px;">Recommended Resolution</div>', unsafe_allow_html=True)
        render_step_list(steps)

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # Draft Customer Reply (collapsible with copy block)
    with st.expander("✉️ Draft Customer Reply", expanded=False):
        edited_reply = st.text_area(
            "Customize reply",
            value=str(result.get("reply", "")),
            height=120,
            key="home_draft_reply_editor",
        )
        st.caption("Copyable response:")
        st.code(edited_reply, language=None)

    # Explainable AI & Retrieved Evidence
    exp = result.get("explanation", {})
    with st.expander("🧠 Explainable AI & Retrieved Evidence", expanded=True):
        render_meta_grid(
            [
                ("Avg Similarity", f"{exp.get('average_similarity', 0):.1f}%"),
                ("Neighbor Vote", f"{exp.get('agreement', 0)}/{exp.get('total_neighbors', 0)}"),
                ("Dominant Class", str(exp.get("dominant_category", "N/A"))),
            ]
        )

        keywords = exp.get("keywords", [])
        if keywords:
            kw_pills = "".join(
                status_pill(f"{item['keyword']} ({item['score']:.2f})", "ice")
                for item in keywords
            )
            st.markdown(
                f'<div class="saas-eyebrow">Extracted Keyphrases (KeyBERT)</div>'
                f'<div class="saas-pill-row" style="margin-bottom:10px;">{kw_pills}</div>',
                unsafe_allow_html=True,
            )

        for reason in exp.get("reasons", []):
            st.caption(f"• {reason}")

        evidence = result.get("evidence", [])
        if evidence:
            ev_rows = [
                {
                    "Rank": f"#{idx}",
                    "Historical Ticket": item["text"],
                    "Category": item["category"],
                    "Similarity": f"{float(item['similarity']) * 100:.1f}%",
                }
                for idx, item in enumerate(evidence, start=1)
            ]
            st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)


def render_home_workspace(classifier: Any) -> None:
    """Render the coordinated 3-area AI Ticket Workspace for Customers & Admins."""
    username = st.session_state.get("username", "user")
    role = st.session_state.get("role", "user")
    user_history = load_history(username)

    left_col, right_col = st.columns([0.92, 1.38], gap="large")

    # ------------------------------------------------------------------
    # AREA 1 & AREA 2: Ticket Composer + Ticket Context
    # ------------------------------------------------------------------
    with left_col:
        st.markdown(
            """
            <div class="saas-card" style="margin-bottom:10px;">
                <div class="saas-eyebrow">1 · Ticket Composer</div>
                <div class="saas-card-title">Describe the Support Request</div>
                <div style="font-size:0.84rem;color:var(--text-secondary);">
                    Enter the issue text below. The RAG engine embeds the request, checks for similar historical cases, and routes it automatically.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        ticket_text = st.text_area(
            "Ticket description",
            label_visibility="collapsed",
            height=190,
            placeholder="Example: I was charged twice for my subscription this month and need a refund...",
            key="workspace_ticket_input",
        )

        char_count = len(ticket_text.strip())
        st.caption(f"{char_count} characters")

        analyze_clicked = st.button(
            "Analyze Ticket",
            type="primary",
            use_container_width=True,
            key="workspace_analyze_btn",
        )

        if analyze_clicked:
            if not ticket_text.strip():
                st.warning("Please enter a ticket description before analyzing.")
            elif len(ticket_text.strip()) < 8:
                st.warning("Please provide a slightly more detailed description (at least 8 characters).")
            else:
                with st.spinner("Running vector retrieval & AI classification..."):
                    result = classifier.classify(ticket_text.strip())
                    ai_report = (
                        generate_ai_investigation(
                            ticket_text.strip(),
                            result["category"],
                            result["department"],
                        )
                        if is_gemini_configured()
                        else None
                    )

                if result.get("historical_found"):
                    st.session_state.pending_submission = {
                        "ticket": ticket_text.strip(),
                        "result": result,
                        "ai_report": ai_report,
                    }
                else:
                    saved = _persist_ticket(username, ticket_text.strip(), result)
                    st.session_state.pending_submission = None
                    st.session_state.last_result = saved
                    st.session_state.last_ticket = ticket_text.strip()
                    st.session_state.last_investigation = ai_report
                    st.toast(f"Ticket #{saved['saved_ticket_id']} classified & assigned.", icon="✅")
                    st.rerun()

        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

        # AREA 2: Ticket Context (Customer info & recent tickets)
        recent_count = len(user_history)
        open_count = sum(1 for t in user_history if t.get("status") != "Resolved")
        st.markdown(
            f"""
            <div class="saas-card">
                <div class="saas-eyebrow">2 · Ticket Context</div>
                <div class="saas-card-title">Requester Overview</div>
                <div style="font-size:0.84rem;color:var(--text-secondary);margin-bottom:8px;">
                    Signed in as <strong>{html.escape(username)}</strong> ({html.escape(role)}) · {recent_count} total tickets ({open_count} active)
                </div>
            """,
            unsafe_allow_html=True,
        )

        if user_history:
            for item in user_history[:3]:
                snippet = item["ticket"] if len(item["ticket"]) <= 68 else item["ticket"][:65] + "..."
                st.markdown(
                    f"""
                    <div class="saas-card-subtle" style="padding:9px 11px;margin-bottom:6px;">
                        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                            <span style="font-size:0.78rem;font-weight:600;color:var(--text-primary);">#{item['id']} · {html.escape(str(item['category']))}</span>
                            {ticket_status_pill(str(item['status']))}
                        </div>
                        <div style="font-size:0.80rem;color:var(--text-secondary);margin-top:3px;">{html.escape(snippet)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No prior tickets submitted by this account yet.")

        st.markdown("</div>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # AREA 3: Duplicate Guard + AI Classification & Triage Results
    # ------------------------------------------------------------------
    with right_col:
        st.markdown('<div class="saas-eyebrow" style="margin-bottom:6px;">3 · AI Analysis &amp; Triage</div>', unsafe_allow_html=True)
        pending = st.session_state.get("pending_submission")

        if pending is not None:
            res = pending["result"]
            st.markdown(
                f"""
                <div class="saas-duplicate-card">
                    <div class="saas-eyebrow" style="color:var(--accent-ice);">Similar Historical Ticket Detected · {res['similarity_score']:.1f}% Match</div>
                    <div style="font-weight:600;color:var(--text-primary);margin:4px 0;">
                        Historical Category: {html.escape(str(res['historical_category']))}
                    </div>
                    <div style="font-size:0.88rem;color:var(--text-secondary);">
                        "{html.escape(str(res['historical_ticket']))}"
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            c_sub, c_dis = st.columns(2)
            with c_sub:
                if st.button("Submit Anyway", type="primary", use_container_width=True, key="dup_submit_btn"):
                    saved = _persist_ticket(username, pending["ticket"], res)
                    st.session_state.last_result = saved
                    st.session_state.last_ticket = pending["ticket"]
                    st.session_state.last_investigation = pending["ai_report"]
                    st.session_state.pending_submission = None
                    st.toast(f"Ticket #{saved['saved_ticket_id']} submitted.", icon="✅")
                    st.rerun()
            with c_dis:
                if st.button("Dismiss", type="secondary", use_container_width=True, key="dup_dismiss_btn"):
                    st.session_state.pending_submission = None
                    st.rerun()

            _render_analysis_results(res, pending.get("ai_report"))

        elif st.session_state.get("last_result") is not None:
            _render_analysis_results(
                st.session_state.last_result,
                st.session_state.get("last_investigation"),
            )
        else:
            render_empty_state(
                "◈",
                "Ready for Ticket Analysis",
                "Submit a support ticket on the left to inspect its RAG classification, staff routing, sentiment/emotion signals, and retrieved historical evidence.",
            )


def render_employee_workspace() -> None:
    """Render the dedicated Employee Workspace with ticket queue and status workflow."""
    emp_username = st.session_state.get("username", "")
    emp_name = st.session_state.get("employee_name", emp_username)
    department = st.session_state.get("department", "Support")

    assigned = get_employee_tickets(emp_username)
    total = len(assigned)
    open_cnt = sum(1 for t in assigned if t["status"] == "Open")
    prog_cnt = sum(1 for t in assigned if t["status"] == "In Progress")
    res_cnt = sum(1 for t in assigned if t["status"] == "Resolved")

    st.markdown(
        f"""
        <div class="saas-card">
            <div class="saas-eyebrow">Active Staff Member</div>
            <div class="saas-card-title" style="font-size:1.2rem;">Welcome back, {html.escape(emp_name)}</div>
            <div style="font-size:0.86rem;color:var(--text-secondary);">Department: <strong>{html.escape(department)}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    render_kpi_grid(
        [
            {"label": "Assigned Total", "value": str(total)},
            {"label": "Open", "value": str(open_cnt)},
            {"label": "In Progress", "value": str(prog_cnt)},
            {"label": "Resolved", "value": str(res_cnt)},
        ]
    )

    if not assigned:
        render_empty_state(
            "🎉",
            "Queue Clear",
            "No support tickets are currently assigned to you.",
        )
        return

    status_filter = st.selectbox(
        "Filter Queue by Status",
        ["All", "Open", "In Progress", "Resolved"],
        key="emp_queue_filter",
    )
    visible = (
        assigned if status_filter == "All" else [t for t in assigned if t["status"] == status_filter]
    )

    if not visible:
        render_empty_state("🔍", "No Matching Tickets", f"No tickets with status '{status_filter}'.")
        return

    statuses = ["Open", "In Progress", "Resolved"]
    for ticket in visible:
        customer = get_ticket_owner(ticket["id"]) or "Unknown"
        header_label = f"Ticket #{ticket['id']} · {ticket['category']} · {ticket['status']} (Priority: {ticket['priority']})"

        with st.expander(header_label, expanded=(ticket["status"] != "Resolved")):
            pills = "".join(
                [
                    ticket_status_pill(str(ticket["status"])),
                    status_pill(f"Priority: {ticket['priority']}", priority_variant(str(ticket["priority"])), "●"),
                    status_pill(f"Customer: {customer}", "neutral", "👤"),
                ]
            )
            st.markdown(f'<div class="saas-pill-row" style="margin-bottom:10px;">{pills}</div>', unsafe_allow_html=True)
            st.markdown(
                f"""
                <div class="saas-card-subtle">
                    <div class="saas-eyebrow">Created {html.escape(str(ticket['created_at']))}</div>
                    <div style="font-size:0.93rem;color:var(--text-primary);">{html.escape(str(ticket['ticket']))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.caption("Note: Detailed AI confidence/reasoning logs are not stored in the employee ticket query schema.")

            c_sel, c_btn = st.columns([2, 1], vertical_alignment="bottom")
            current_idx = statuses.index(ticket["status"]) if ticket["status"] in statuses else 0
            with c_sel:
                new_status = st.selectbox(
                    "Workflow Status (Open → In Progress → Resolved)",
                    statuses,
                    index=current_idx,
                    key=f"emp_status_{ticket['id']}",
                )
            with c_btn:
                if st.button("Update Status", key=f"emp_btn_{ticket['id']}", type="primary", use_container_width=True):
                    if new_status == "Resolved":
                        finish_ticket(ticket["id"])
                        add_notification(
                            customer,
                            f"Your ticket #{ticket['id']} ({ticket['category']}) has been resolved by {emp_name}.",
                        )
                    else:
                        update_ticket_status(ticket["id"], new_status)
                    st.toast(f"Ticket #{ticket['id']} updated to {new_status}.", icon="✅")
                    st.rerun()
