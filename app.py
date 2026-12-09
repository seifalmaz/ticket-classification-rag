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

    # Auto-build index on first run if index_store is missing or incompatible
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


def _render_analysis_panel(result: dict, ai_report: dict | None) -> None:
    """Render full RAG classification, explainability, sentiment/emotion, and evidence."""
    st.subheader("🤖 AI Analysis")

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Category", result["category"])
        st.metric("Department", result["department"])
        st.metric("Assigned Employee", result.get("assigned_to_name", "Pending Submission"))
    with c2:
        st.metric("Priority", result["priority"])
        st.metric("ETA", result["resolution_time"])
        st.metric("Urgency", result.get("urgency", "Low"))

    confidence = max(0.0, min(float(result["confidence"]), 1.0))
    st.metric("Confidence", f"{confidence * 100:.1f}%")
    st.progress(confidence)

    if result.get("used_feedback"):
        st.divider()
        st.subheader("🧠 Learned From Human Feedback")
        fc1, fc2 = st.columns(2)
        fc1.metric("Similarity", f"{result['feedback_similarity']:.1f}%")
        fc2.metric("Corrected Category", result["feedback_corrected"])
        st.info(result["feedback_ticket"])
        st.success("This prediction was improved using previous administrator feedback.")

    if ai_report is not None:
        st.divider()
        st.subheader("🔍 AI Root-Cause Investigation")
        if ai_report["success"]:
            st.markdown(ai_report["text"])
        elif "429" in ai_report["text"]:
            st.warning(
                "Gemini API quota reached. Local RAG analysis remains fully operational."
            )
        else:
            st.info(ai_report["text"])

    st.divider()
    sc1, sc2 = st.columns(2)
    with sc1:
        st.subheader("😊 AI Sentiment")
        sentiment = result.get("sentiment", "Neutral")
        if sentiment == "Positive":
            st.success(f"😊 {sentiment}")
        elif sentiment == "Negative":
            st.error(f"😠 {sentiment}")
        else:
            st.warning(f"😐 {sentiment}")
        st.caption(f"Confidence: {result.get('sentiment_confidence', 0) * 100:.1f}%")

    with sc2:
        st.subheader("🎭 Detected Emotion")
        emotion = str(result.get("emotion", "neutral")).capitalize()
        st.info(emotion)
        st.caption(f"Confidence: {result.get('emotion_confidence', 0) * 100:.1f}%")

    st.subheader("📝 Summary")
    st.info(result.get("summary", ""))

    st.subheader("📌 Reason")
    st.write(result.get("reason", ""))

    st.divider()
    st.subheader("🧠 Explainable AI")
    exp = result.get("explanation", {})
    st.success(
        f"Classified as **{result['category']}** based on retrieved historical evidence and keyphrases:"
    )

    keywords = exp.get("keywords", [])
    if keywords:
        st.write("### 🔑 Keyphrases")
        cols = st.columns(2)
        for idx, item in enumerate(keywords):
            with cols[idx % 2]:
                st.metric(item["keyword"], f"{item['score']:.2f}")

    st.write("### 📈 Nearest-Neighbor Reasoning")
    for reason in exp.get("reasons", []):
        st.write(f"✅ {reason}")

    e1, e2, e3 = st.columns(3)
    e1.metric("Average Similarity", f"{exp.get('average_similarity', 0):.1f}%")
    e2.metric("Neighbor Agreement", f"{exp.get('agreement', 0)}/{exp.get('total_neighbors', 0)}")
    e3.metric("Dominant Category", exp.get("dominant_category", "N/A"))

    st.divider()
    st.subheader("✅ Suggested Solution Playbook")
    for step in result.get("solution", []):
        st.success(step)

    st.divider()
    st.subheader("✉️ AI Suggested Reply")
    edited_reply = st.text_area(
        "Edit Reply",
        value=result.get("reply", ""),
        height=140,
        key="suggested_reply_editor",
    )
    st.code(edited_reply, language=None)

    st.subheader("📚 Retrieved Similar Tickets")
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
    st.title("🔐 AI Support Desk Login")
    tab1, tab2 = st.tabs(["Login", "Register"])

    with tab1:
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login", use_container_width=True):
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

    with tab2:
        new_username = st.text_input("New Username")
        new_password = st.text_input("New Password", type="password")

        if st.button("Register", use_container_width=True):
            if not new_username.strip() or not new_password.strip():
                st.warning("Username and password cannot be empty.")
            elif register_user(new_username, new_password):
                st.success("Account created! You can now log in.")
            else:
                st.error("Username already exists or is reserved.")

    st.stop()


# ==================================================================
# SIDEBAR NAVIGATION
# ==================================================================
classifier = load_classifier()
unread_count = get_unread_notification_count(st.session_state.username)

with st.sidebar:
    st.title("🎫 AI Ticket RAG")
    st.markdown("---")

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

    page = st.radio("Navigation", pages, key="nav_radio")

    st.markdown("---")
    st.success("RAG Engine Ready")
    st.info(f"👤 {st.session_state.username} ({st.session_state.role})")

    embedder_label = {
        "sentence": "all-MiniLM-L6-v2",
        "tfidf": "Hybrid TF-IDF",
        "openai": "text-embedding-3-small",
    }.get(classifier.embedder_backend, classifier.embedder_backend)

    st.caption("Embedding Backend")
    st.code(embedder_label)
    st.caption("Vector Store")
    st.code(classifier.store.backend_name if classifier.store else "Not Loaded")
    st.caption("LLM Reasoning")
    llm_label = (
        "OpenAI GPT-4o-mini + Gemini"
        if classifier.use_llm and is_gemini_configured()
        else "OpenAI GPT-4o-mini"
        if classifier.use_llm
        else "Gemini 2.5 Flash + Local RAG"
        if is_gemini_configured()
        else "Offline Similarity Voting"
    )
    st.code(llm_label)

    st.markdown("---")
    if st.button("🚪 Logout", key="sidebar_logout"):
        st.session_state.clear()
        st.rerun()


# ==================================================================
# PAGE: HOME
# ==================================================================
if page == "🏠 Home":
    st.title("🎫 AI Ticket Classification System")
    st.write("Smart Retrieval-Augmented Generation (RAG) Support Ticket Analyzer")

    left, right = st.columns([1, 1])

    with left:
        st.subheader("📝 Enter Support Ticket")
        ticket_input = st.text_area(
            "Ticket description",
            label_visibility="collapsed",
            height=240,
            placeholder="Example:\nI was charged twice for my subscription this month and need a refund...",
        )
        analyze = st.button("🚀 Analyze Ticket", use_container_width=True)

    if analyze:
        if not ticket_input.strip():
            st.warning("Please enter a ticket description.")
        else:
            with st.spinner("Running RAG retrieval & AI analysis..."):
                result = classifier.classify(ticket_input)
                ai_report = (
                    generate_ai_investigation(
                        ticket_input, result["category"], result["department"]
                    )
                    if is_gemini_configured()
                    else None
                )

            if result.get("historical_found"):
                # Pause submission so user can inspect the similar historical ticket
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
            st.subheader("📚 Similar Historical Ticket Detected")
            st.info(
                "A closely matching ticket already exists in the knowledge base. "
                "Review it below or submit your ticket anyway."
            )
            mc1, mc2 = st.columns(2)
            mc1.metric("Similarity", f"{res['similarity_score']:.1f}%")
            mc2.metric("Historical Category", res["historical_category"])
            st.success(res["historical_ticket"])

            bc1, bc2 = st.columns(2)
            if bc1.button("✅ Submit Ticket Anyway", use_container_width=True):
                saved = _persist_analyzed_ticket(
                    st.session_state.username, pending["ticket"], res
                )
                st.session_state.last_result = saved
                st.session_state.last_ticket = pending["ticket"]
                st.session_state.last_investigation = pending["ai_report"]
                st.session_state.pending_submission = None
                st.rerun()

            if bc2.button("❌ Dismiss Duplicate", use_container_width=True):
                st.session_state.pending_submission = None
                st.rerun()

            st.divider()
            _render_analysis_panel(res, pending["ai_report"])

        elif st.session_state.last_result is not None:
            _render_analysis_panel(
                st.session_state.last_result,
                st.session_state.last_investigation,
            )
        else:
            st.info("Submit a ticket on the left to see real-time RAG classification and explainability.")


# ==================================================================
# PAGE: ANALYTICS
# ==================================================================
elif page == "📊 Analytics":
    st.title("📊 Analytics Dashboard")
    history = load_history(st.session_state.username)

    total = len(history)
    resolved = sum(1 for x in history if x.get("status") == "Resolved")
    open_tickets = total - resolved
    avg_conf = (sum(float(x["confidence"]) for x in history) / total) if total > 0 else 0.0

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Tickets", total)
    col2.metric("Resolved", resolved)
    col3.metric("Open / In Progress", open_tickets)
    col4.metric("Avg Confidence", f"{avg_conf * 100:.1f}%")

    st.divider()

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Tickets by Category")
        category_counter = Counter(item["category"] for item in history)
        if category_counter:
            st.bar_chart(category_counter)
        else:
            st.info("No data yet.")
    with c2:
        st.subheader("Priority Distribution")
        priority_counter = Counter(item["priority"] for item in history)
        if priority_counter:
            st.bar_chart(priority_counter)
        else:
            st.info("No data yet.")

    st.divider()

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Sentiment Distribution")
        sentiment_counter = Counter(item["sentiment"] for item in history)
        if sentiment_counter:
            st.bar_chart(sentiment_counter)
        else:
            st.info("No data yet.")
    with c4:
        st.subheader("Urgency Distribution")
        urgency_counter = Counter(item["urgency"] for item in history)
        if urgency_counter:
            st.bar_chart(urgency_counter)
        else:
            st.info("No data yet.")

    st.divider()
    st.subheader("Recent Tickets")
    if history:
        st.dataframe(pd.DataFrame(history), use_container_width=True, hide_index=True)
    else:
        st.info("No tickets analyzed yet.")


# ==================================================================
# PAGE: PROFILE
# ==================================================================
elif page == "👤 Profile":
    st.title("👤 My Profile")
    history = load_history(st.session_state.username)
    total = len(history)

    c1, c2, c3 = st.columns(3)
    c1.metric("🎫 Total Tickets", total)
    if total > 0:
        avg = sum(float(x["confidence"]) for x in history) / total
        top_cat = Counter(item["category"] for item in history).most_common(1)[0][0]
        c2.metric("Average Confidence", f"{avg * 100:.1f}%")
        c3.metric("Most Used Category", top_cat)
    else:
        c2.metric("Average Confidence", "—")
        c3.metric("Most Used Category", "—")

    st.write("### Username")
    st.success(st.session_state.username)

    st.subheader("Recent Tickets")
    if total > 0:
        st.dataframe(pd.DataFrame(history[:5]), use_container_width=True, hide_index=True)
    else:
        st.info("No tickets yet.")


# ==================================================================
# PAGE: NOTIFICATIONS
# ==================================================================
elif page.startswith("🔔 Notifications"):
    st.title("🔔 Notifications")
    notifications = get_notifications(st.session_state.username)

    if not notifications:
        st.info("No notifications yet.")
    else:
        if unread_count > 0:
            mark_notifications_read(st.session_state.username)
        for n in notifications:
            prefix = "🆕 " if not n["is_read"] else ""
            st.info(f"{prefix}{n['created_at']}  |  {n['message']}")


# ==================================================================
# PAGE: ADMIN
# ==================================================================
elif page == "🛠️ Admin":
    st.title("🛠️ Admin Dashboard")

    users = get_all_users()
    tickets = get_all_tickets()

    total_users = len(users)
    total_tickets = len(tickets)
    open_count = sum(1 for t in tickets if t["status"] == "Open")
    resolved_count = sum(1 for t in tickets if t["status"] == "Resolved")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("👥 Users", total_users)
    col2.metric("🎫 Tickets", total_tickets)
    col3.metric("📂 Open", open_count)
    col4.metric("✅ Resolved", resolved_count)

    st.divider()

    tab1, tab2, tab3, tab4 = st.tabs(["👥 Users", "🎫 Tickets", "📊 Charts", "👥 Employees"])

    # --- USERS TAB ---
    with tab1:
        st.subheader("Registered Users")
        if users:
            df_users = pd.DataFrame(users).rename(columns={"username": "Username", "role": "Role"})
            st.dataframe(df_users, use_container_width=True, hide_index=True)

            deletable_users = [u["username"] for u in users if u["username"] != "admin"]
            if deletable_users:
                st.divider()
                selected_user = st.selectbox("Delete User", deletable_users)
                if st.button("🗑 Delete User", key="delete_user_btn"):
                    delete_user(selected_user)
                    st.success(f"User '{selected_user}' deleted.")
                    st.rerun()
        else:
            st.info("No registered users.")

    # --- TICKETS TAB ---
    with tab2:
        if not tickets:
            st.info("No tickets submitted yet.")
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

            st.subheader("🔍 Search & Filter Tickets")
            fc1, fc2, fc3 = st.columns(3)
            keyword = fc1.text_input("Search by ticket text")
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
                selected_id = st.selectbox("Select Ticket for Feedback", filtered["ID"].tolist())
                selected = filtered[filtered["ID"] == selected_id].iloc[0]

                st.info(selected["Ticket"])
                st.write("**AI Prediction:**", selected["Category"])

                all_categories = sorted(set(CATEGORY_CONFIG.keys()) | set(classifier.categories))
                default_idx = (
                    all_categories.index(selected["Category"])
                    if selected["Category"] in all_categories
                    else 0
                )
                correct_category = st.selectbox("Correct Category", all_categories, index=default_idx)

                if st.button("💾 Save Feedback"):
                    save_feedback(selected["Ticket"], selected["Category"], correct_category)
                    st.success("Feedback saved! Future similar tickets will use this correction.")

            st.divider()
            ac1, ac2 = st.columns(2)
            with ac1:
                st.subheader("Update Ticket Status")
                ticket_id = st.selectbox("Ticket ID", df["ID"].tolist(), key="status_ticket_select")
                new_status = st.selectbox("Status", ["Open", "In Progress", "Resolved"])
                if st.button("Update Status", key="update_ticket_status"):
                    update_ticket_status(int(ticket_id), new_status)
                    st.success("Ticket status updated.")
                    st.rerun()

            with ac2:
                st.subheader("Delete Ticket")
                delete_id = st.selectbox("Ticket ID", df["ID"].tolist(), key="delete_ticket_select")
                if st.button("🗑 Delete Ticket", key="delete_ticket_btn"):
                    delete_ticket(int(delete_id))
                    st.success("Ticket deleted.")
                    st.rerun()

    # --- CHARTS TAB ---
    with tab3:
        if not tickets:
            st.info("No ticket data available for charts yet.")
        else:
            user_counter = Counter(t["username"] for t in tickets)
            category_counter = Counter(t["category"] for t in tickets)
            priority_counter = Counter(t["priority"] for t in tickets)
            status_counter = Counter(t["status"] for t in tickets)

            m1, m2 = st.columns(2)
            most_user = user_counter.most_common(1)[0]
            most_cat = category_counter.most_common(1)[0]
            m1.metric("👑 Most Active User", most_user[0], f"{most_user[1]} Tickets")
            m2.metric("🏆 Most Common Category", most_cat[0], f"{most_cat[1]} Tickets")

            st.divider()
            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Tickets by Category")
                st.bar_chart(category_counter)
            with c2:
                st.subheader("Tickets by Priority")
                st.bar_chart(priority_counter)

            st.subheader("Ticket Status Breakdown")
            st.bar_chart(status_counter)

            st.divider()
            st.subheader("📅 Tickets Per Day")
            daily_counter = Counter(
                str(t["created_at"]).split(" ")[0] for t in tickets if t.get("created_at")
            )
            if daily_counter:
                st.line_chart(dict(sorted(daily_counter.items())))

            st.divider()
            p1, p2 = st.columns(2)
            pie_colors = ["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6", "#06b6d4"]
            with p1:
                st.subheader("🥧 Category Distribution")
                fig, ax = plt.subplots()
                fig.patch.set_alpha(0.0)
                ax.set_facecolor("none")
                ax.pie(
                    category_counter.values(),
                    labels=category_counter.keys(),
                    autopct="%1.1f%%",
                    colors=pie_colors[: len(category_counter)],
                    textprops={"color": "#e2e8f0", "fontsize": 10},
                )
                st.pyplot(fig)
                plt.close(fig)

            with p2:
                st.subheader("🥧 Priority Distribution")
                fig2, ax2 = plt.subplots()
                fig2.patch.set_alpha(0.0)
                ax2.set_facecolor("none")
                ax2.pie(
                    priority_counter.values(),
                    labels=priority_counter.keys(),
                    autopct="%1.1f%%",
                    colors=pie_colors[: len(priority_counter)],
                    textprops={"color": "#e2e8f0", "fontsize": 10},
                )
                st.pyplot(fig2)
                plt.close(fig2)

    # --- EMPLOYEES TAB ---
    with tab4:
        st.subheader("Employee Management")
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
            st.info("No employees registered.")

        st.divider()
        st.subheader("Add Employee")
        ec1, ec2 = st.columns(2)
        emp_name = ec1.text_input("Employee Full Name")
        emp_dept = ec2.selectbox(
            "Department",
            ["Finance", "Technical Support", "Account", "Product Team", "Support"],
        )
        if st.button("➕ Add Employee", key="add_employee_btn"):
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
                if st.button("Update Status", key="update_employee_status"):
                    update_employee_status(int(emp_id), emp_status)
                    st.success("Employee status updated.")
                    st.rerun()

            with uc2:
                st.subheader("Delete Employee")
                del_emp_id = st.selectbox("Employee ID", emp_df["ID"].tolist(), key="delete_employee")
                if st.button("🗑 Delete Employee", key="delete_employee_btn"):
                    delete_employee(int(del_emp_id))
                    st.success("Employee removed.")
                    st.rerun()


# ==================================================================
# PAGE: EMPLOYEE DASHBOARD
# ==================================================================
elif page == "👨‍💼 Employee Dashboard":
    st.title("👨‍💻 Employee Dashboard")
    st.success(f"Welcome, {st.session_state.employee_name} ({st.session_state.department})")

    assigned_tickets = get_employee_tickets(st.session_state.username)
    if not assigned_tickets:
        st.info("No tickets assigned to you right now.")
    else:
        statuses = ["Open", "In Progress", "Resolved"]
        for ticket in assigned_tickets:
            with st.expander(f"Ticket #{ticket['id']} — {ticket['category']} [{ticket['status']}]"):
                st.write(ticket["ticket"])
                st.caption(f"Priority: {ticket['priority']} | Created: {ticket['created_at']}")

                current_idx = statuses.index(ticket["status"]) if ticket["status"] in statuses else 0
                status = st.selectbox(
                    "Status",
                    statuses,
                    index=current_idx,
                    key=f"status_{ticket['id']}",
                )

                if st.button("Update Status", key=f"btn_{ticket['id']}"):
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
    history = load_history(st.session_state.username)

    if not history:
        st.info("No analyzed tickets yet.")
    else:
        keyword = st.text_input("🔍 Search Ticket History")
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
    st.subheader("🔒 Change Password")

    new_password = st.text_input("New Password", type="password")
    if st.button("Update Password"):
        if not new_password.strip():
            st.warning("Password cannot be empty.")
        elif len(new_password) < 4:
            st.warning("Password must be at least 4 characters.")
        else:
            change_password(st.session_state.username, new_password)
            st.success("Password updated successfully.")

    st.divider()
    if st.button("🚪 Logout", key="settings_logout"):
        st.session_state.clear()
        st.rerun()


# ==================================================================
# PAGE: AI ASSISTANT
# ==================================================================
elif page == "🤖 AI Assistant":
    st.title("🤖 AI Ticket Assistant")

    latest = st.session_state.last_result
    ticket = st.session_state.last_ticket

    if latest is None:
        st.info("Analyze a ticket on the Home page first to ask follow-up questions.")
        st.stop()

    if not is_gemini_configured():
        st.warning("Set `GEMINI_API_KEY` in your `.env` file to chat with the Gemini AI Assistant.")

    st.divider()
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
