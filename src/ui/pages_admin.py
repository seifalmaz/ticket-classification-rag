"""
pages_admin.py
--------------
Administrator Console:
- Top KPI overview (Total Users, Total Tickets, Pending Tickets, Resolution Rate)
- 4 Tabs: Users, Tickets & HITL, Charts, Employees
- Destructive action confirmation guards & real database persistence.
"""

from __future__ import annotations

import html
from collections import Counter
from typing import Any

import pandas as pd
import streamlit as st

from src.database import (
    add_employee,
    delete_employee,
    delete_ticket,
    delete_user,
    get_all_employees,
    get_all_tickets,
    get_all_users,
    get_employee_name,
    get_feedback,
    save_feedback,
    update_employee_status,
    update_ticket_status,
)
from src.rag_classifier import CATEGORY_CONFIG

from .components import (
    render_bar_chart,
    render_donut_chart,
    render_empty_state,
    render_kpi_grid,
    render_line_chart,
)
from .theme import get_chart_style


def render_admin_console(classifier: Any) -> None:
    """Render the full Admin Console."""
    users = get_all_users()
    tickets = get_all_tickets()
    employees = get_all_employees()

    total_users = len(users)
    total_tickets = len(tickets)
    resolved_count = sum(1 for t in tickets if t["status"] == "Resolved")
    pending_count = total_tickets - resolved_count
    resolution_rate = f"{(resolved_count / total_tickets * 100):.1f}%" if total_tickets > 0 else "—"

    render_kpi_grid(
        [
            {"label": "Total Users", "value": str(total_users)},
            {"label": "Total Tickets", "value": str(total_tickets)},
            {"label": "Pending Tickets", "value": str(pending_count), "sub": "Open + In Progress"},
            {"label": "Resolution Rate", "value": resolution_rate},
        ]
    )

    tab_users, tab_tickets, tab_charts, tab_employees = st.tabs(
        ["👥 Users", "🎫 Tickets & HITL", "📊 Charts", "🧑‍💼 Employees"]
    )

    # ------------------------------------------------------------------
    # TAB A: USERS
    # ------------------------------------------------------------------
    with tab_users:
        st.subheader("Registered Accounts")
        if not users:
            render_empty_state("👥", "No Users Found", "No accounts exist in the database.")
        else:
            df_users = pd.DataFrame(users).rename(columns={"username": "Username", "role": "Role"})
            st.caption("Schema fields persisted: `username`, `role`.")
            st.dataframe(df_users, use_container_width=True, hide_index=True)

            deletable = [u["username"] for u in users if u["username"] != "admin"]
            if deletable:
                st.divider()
                st.subheader("Remove User Account")
                target_user = st.selectbox("Select User", deletable, key="admin_del_user_select")
                confirm_user = st.checkbox(
                    f"Confirm permanent deletion of '{target_user}' and their tickets",
                    key="admin_del_user_confirm",
                )
                if st.button(
                    "Delete User",
                    key="admin_del_user_btn",
                    type="secondary",
                    disabled=not confirm_user,
                ):
                    delete_user(target_user)
                    st.success(f"User '{target_user}' deleted.")
                    st.rerun()

    # ------------------------------------------------------------------
    # TAB B: TICKETS & HITL
    # ------------------------------------------------------------------
    with tab_tickets:
        if not tickets:
            render_empty_state(
                "🎫",
                "No Tickets Submitted",
                "Tickets analyzed in the workspace will appear here for inspection and HITL feedback.",
            )
        else:
            df = pd.DataFrame(tickets).rename(
                columns={
                    "id": "ID",
                    "username": "Customer",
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

            st.subheader("Search & Filter Tickets")
            f1, f2, f3, f4 = st.columns(4)
            default_kw = st.session_state.get("global_search", "")
            keyword = f1.text_input("Keyword", value=default_kw, placeholder="Search text...", key="admin_ticket_kw")
            cat_filter = f2.selectbox(
                "Category", ["All"] + sorted(df["Category"].dropna().unique().tolist()), key="admin_cat_flt"
            )
            pri_filter = f3.selectbox(
                "Priority", ["All"] + sorted(df["Priority"].dropna().unique().tolist()), key="admin_pri_flt"
            )
            sts_filter = f4.selectbox(
                "Status", ["All"] + sorted(df["Status"].dropna().unique().tolist()), key="admin_sts_flt"
            )

            filtered = df
            if keyword:
                filtered = filtered[filtered["Ticket"].str.contains(keyword, case=False, na=False)]
            if cat_filter != "All":
                filtered = filtered[filtered["Category"] == cat_filter]
            if pri_filter != "All":
                filtered = filtered[filtered["Priority"] == pri_filter]
            if sts_filter != "All":
                filtered = filtered[filtered["Status"] == sts_filter]

            st.dataframe(filtered, use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("🧠 Human-in-the-Loop (HITL) Category Correction")
            if not filtered.empty:
                sel_id = st.selectbox("Select Ticket ID", filtered["ID"].tolist(), key="admin_hitl_id")
                sel_row = filtered[filtered["ID"] == sel_id].iloc[0]

                st.markdown(
                    f"""
                    <div class="saas-card-subtle">
                        <div class="saas-eyebrow">Ticket #{sel_row['ID']} · Current Category: {html.escape(str(sel_row['Category']))}</div>
                        <div style="font-size:0.92rem;color:var(--text-primary);">{html.escape(str(sel_row['Ticket']))}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                all_categories = sorted(set(CATEGORY_CONFIG.keys()) | set(classifier.categories))
                def_idx = (
                    all_categories.index(sel_row["Category"])
                    if sel_row["Category"] in all_categories
                    else 0
                )
                corrected = st.selectbox("Verified Category", all_categories, index=def_idx, key="admin_hitl_cat")
                if st.button("Save HITL Feedback", type="primary", key="admin_save_hitl_btn"):
                    save_feedback(sel_row["Ticket"], sel_row["Category"], corrected)
                    st.success("Correction saved. Future similar tickets will inherit this label.")

            feedback_log = get_feedback()
            if feedback_log:
                with st.expander(f"Recorded HITL Corrections ({len(feedback_log)})", expanded=False):
                    st.dataframe(pd.DataFrame(feedback_log), use_container_width=True, hide_index=True)

            st.divider()
            c_upd, c_del = st.columns(2)
            with c_upd:
                st.subheader("Update Ticket Status")
                t_id = st.selectbox("Ticket ID", df["ID"].tolist(), key="admin_upd_tid")
                new_status = st.selectbox("Status", ["Open", "In Progress", "Resolved"], key="admin_upd_sts")
                if st.button("Update Status", key="admin_upd_btn", type="secondary"):
                    update_ticket_status(int(t_id), new_status)
                    st.success(f"Ticket #{t_id} updated to {new_status}.")
                    st.rerun()

            with c_del:
                st.subheader("Delete Ticket")
                del_id = st.selectbox("Ticket ID", df["ID"].tolist(), key="admin_del_tid")
                confirm_del_ticket = st.checkbox(
                    f"Confirm deletion of Ticket #{del_id}",
                    key="admin_del_ticket_confirm",
                )
                if st.button(
                    "Delete Ticket",
                    key="admin_del_t_btn",
                    type="secondary",
                    disabled=not confirm_del_ticket,
                ):
                    delete_ticket(int(del_id))
                    st.success(f"Ticket #{del_id} deleted.")
                    st.rerun()

    # ------------------------------------------------------------------
    # TAB C: CHARTS
    # ------------------------------------------------------------------
    with tab_charts:
        if not tickets:
            render_empty_state("📊", "No Chart Data", "Charts will appear once tickets are submitted.")
        else:
            style = get_chart_style()
            cat_counts = Counter(t["category"] for t in tickets)
            pri_counts = Counter(t["priority"] for t in tickets)
            sts_counts = Counter(t["status"] for t in tickets)
            daily_counts = Counter(
                str(t["created_at"]).split(" ")[0] for t in tickets if t.get("created_at")
            )
            resolved_daily = Counter(
                str(t["created_at"]).split(" ")[0]
                for t in tickets
                if t.get("created_at") and t.get("status") == "Resolved"
            )

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Category Distribution")
                render_donut_chart(cat_counts, "Category")
            with c2:
                st.subheader("Priority Distribution")
                render_donut_chart(pri_counts, "Priority")

            st.divider()
            c3, c4 = st.columns(2)
            with c3:
                st.subheader("Ticket Volume by Day")
                render_line_chart(daily_counts, "Date", "Created")
            with c4:
                st.subheader("Status Breakdown")
                render_bar_chart(sts_counts, "Status", "Tickets", color_hex=str(style["secondary"]))

            if resolved_daily:
                st.subheader("Resolved Tickets by Creation Day")
                render_bar_chart(resolved_daily, "Date", "Resolved", color_hex=str(style["primary"]))

    # ------------------------------------------------------------------
    # TAB D: EMPLOYEES
    # ------------------------------------------------------------------
    with tab_employees:
        st.subheader("Support Staff & Live Workload")
        if employees:
            emp_df = pd.DataFrame(employees).rename(
                columns={
                    "id": "ID",
                    "username": "Username",
                    "name": "Name",
                    "department": "Department",
                    "workload": "Active Workload",
                    "status": "Status",
                }
            )
            st.dataframe(emp_df, use_container_width=True, hide_index=True)
        else:
            emp_df = pd.DataFrame()
            render_empty_state("🧑‍💼", "No Employees Found", "Add a support employee below.")

        st.divider()
        st.subheader("Add Employee")
        ec1, ec2 = st.columns(2)
        emp_name = ec1.text_input("Full Name", placeholder="e.g. Tariq Nabil", key="admin_new_emp_name")
        emp_dept = ec2.selectbox(
            "Department",
            ["Finance", "Technical Support", "Account", "Product Team", "Support"],
            key="admin_new_emp_dept",
        )
        if st.button("Add Employee", key="admin_add_emp_btn", type="primary"):
            if not emp_name.strip():
                st.warning("Employee name cannot be empty.")
            elif add_employee(emp_name, emp_dept):
                st.success(f"Employee '{emp_name}' added (default development password: 1234).")
                st.rerun()
            else:
                st.error("An employee with that username already exists.")

        if not emp_df.empty:
            st.divider()
            u1, u2 = st.columns(2)
            with u1:
                st.subheader("Update Availability")
                emp_id = st.selectbox("Employee ID", emp_df["ID"].tolist(), key="admin_emp_sts_id")
                emp_status = st.selectbox(
                    "Availability", ["Available", "Busy", "Offline"], key="admin_emp_sts_val"
                )
                if st.button("Update Availability", key="admin_emp_sts_btn", type="secondary"):
                    update_employee_status(int(emp_id), emp_status)
                    st.success("Availability updated.")
                    st.rerun()

            with u2:
                st.subheader("Remove Employee")
                del_emp_id = st.selectbox("Employee ID", emp_df["ID"].tolist(), key="admin_emp_del_id")
                confirm_emp = st.checkbox(
                    f"Confirm removal of Employee #{del_emp_id}",
                    key="admin_emp_del_confirm",
                )
                if st.button(
                    "Delete Employee",
                    key="admin_emp_del_btn",
                    type="secondary",
                    disabled=not confirm_emp,
                ):
                    delete_employee(int(del_emp_id))
                    st.success("Employee removed.")
                    st.rerun()
