"""
auth.py
-------
Centered SaaS authentication view (Sign In & Create Account) with
form validation, password visibility toggle, and manual theme switcher.
"""

from __future__ import annotations

import streamlit as st

from src.database import login_employee, login_user, register_user


def render_auth_screen() -> None:
    """Render the Sign In / Create Account experience."""
    active_theme = st.session_state.get("ui_theme", "dark")

    _, top_right = st.columns([5, 1])
    with top_right:
        label = "☀️ Light" if active_theme == "dark" else "🌙 Dark"
        if st.button(label, key="auth_theme_toggle", use_container_width=True):
            st.session_state.ui_theme = "light" if active_theme == "dark" else "dark"
            st.rerun()

    _, center, _ = st.columns([1.1, 1.4, 1.1])
    with center:
        st.markdown(
            """
            <div class="saas-auth-header">
                <div class="saas-auth-logo">◈</div>
                <h1 style="margin:0;font-size:1.7rem;">TriageRAG</h1>
                <p style="color:var(--text-secondary);font-size:0.92rem;margin-top:6px;">
                    AI-Powered Ticket Classification &amp; Explainable Support Routing
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        tab_signin, tab_register = st.tabs(["Sign In", "Create Account"])

        with tab_signin:
            username = st.text_input("Username", placeholder="Enter your username", key="login_user_input")
            show_pw = st.checkbox("Show password", key="login_show_pw")
            password = st.text_input(
                "Password",
                type="default" if show_pw else "password",
                placeholder="Enter your password",
                key="login_pass_input",
            )

            if st.button("Sign In", type="primary", use_container_width=True, key="login_submit_btn"):
                if not username.strip() or not password:
                    st.warning("Please enter both your username and password.")
                else:
                    user = login_user(username, password)
                    if user:
                        if user["role"] == "employee":
                            emp = login_employee(username, password)
                            if emp:
                                st.session_state.logged_in = True
                                st.session_state.username = emp["username"]
                                st.session_state.employee_name = emp["name"]
                                st.session_state.department = emp["department"]
                                st.session_state.role = "employee"
                                st.session_state.active_page = "employee"
                                st.rerun()
                        else:
                            st.session_state.logged_in = True
                            st.session_state.username = user["username"]
                            st.session_state.role = user["role"]
                            st.session_state.active_page = "home"
                            st.rerun()
                    st.error("Invalid username or password.")

            with st.expander("Local Demo Credentials (Development Only)", expanded=False):
                st.caption("Admin: `admin` / `admin123`")
                st.caption("Employee (Finance): `ahmed` / `1234`")
                st.caption("Customers can create a new account in the adjacent tab.")

        with tab_register:
            new_user = st.text_input("Username", placeholder="Choose a unique username", key="reg_user_input")
            show_reg_pw = st.checkbox("Show password", key="reg_show_pw")
            new_pw = st.text_input(
                "Password",
                type="default" if show_reg_pw else "password",
                placeholder="Minimum 4 characters",
                key="reg_pass_input",
            )
            confirm_pw = st.text_input(
                "Confirm Password",
                type="default" if show_reg_pw else "password",
                placeholder="Re-enter password",
                key="reg_confirm_input",
            )

            if st.button("Create Account", type="primary", use_container_width=True, key="reg_submit_btn"):
                if not new_user.strip():
                    st.warning("Username cannot be empty.")
                elif len(new_pw) < 4:
                    st.warning("Password must be at least 4 characters long.")
                elif new_pw != confirm_pw:
                    st.error("Passwords do not match.")
                elif register_user(new_user, new_pw):
                    st.success("Account created successfully. Switch to Sign In to continue.")
                else:
                    st.error("That username already exists or is reserved.")
