import streamlit as st
from auth import (
    login_user, register_user, verify_email, reset_password,
    complete_password_reset, is_authenticated, logout_user,
    google_login_url, handle_oauth_return, auth_browser_ready, browser_setup_url
)


def _result(result, login=False):
    if result["success"]:
        if login:
            st.rerun()
        st.success(result["message"])
    else:
        st.error(result["message"])


def show_auth_page():
    st.title("DataRevive AI")
    st.caption("Intelligent Data Cleaning and Recovery Engine")
    left, center, right = st.columns([1, 2, 1])
    with center:
        st.subheader("Sign in to DataRevive")
        if not auth_browser_ready():
            try:
                st.link_button("Continue to secure sign-in", browser_setup_url())
            except Exception:
                st.error("Local sign-in service unavailable. Check port 8765.")
            return
        try:
            st.link_button("Continue with Google", google_login_url(),
                           use_container_width=True)
            st.caption("Google sign-in opens a new browser tab.")
        except Exception:
            st.warning("Google sign-in is unavailable. Email login is still available.")

        st.divider()
        login, register, verify, reset = st.tabs([
            "Login", "Register", "Verify email", "Forgot password"
        ])
        with login:
            with st.form("login_form", clear_on_submit=True):
                email = st.text_input("Email", key="login_email")
                password = st.text_input("Password", type="password", key="login_password")
                submitted = st.form_submit_button("Login", use_container_width=True)
            if submitted:
                if not email.strip() or not password:
                    st.warning("Enter your email and password.")
                else:
                    with st.spinner("Signing in..."):
                        _result(login_user(email, password), login=True)

        with register:
            with st.form("registration_form", clear_on_submit=True):
                email = st.text_input("Email", key="signup_email")
                password = st.text_input("Create password", type="password", key="signup_password")
                confirm = st.text_input("Confirm password", type="password", key="signup_confirm")
                st.caption("At least 8 characters, including uppercase, lowercase and digits.")
                submitted = st.form_submit_button("Create account", use_container_width=True)
            if submitted:
                if password != confirm:
                    st.error("Passwords do not match.")
                else:
                    with st.spinner("Creating account..."):
                        _result(register_user(email, password))
            st.caption("After registration, open Verify email and enter the code sent to you.")

        with verify:
            with st.form("verify_form", clear_on_submit=True):
                email = st.text_input("Registered email", key="verify_email")
                code = st.text_input("Email verification code", key="verify_code")
                submitted = st.form_submit_button("Verify and sign in", use_container_width=True)
            if submitted:
                with st.spinner("Verifying..."):
                    _result(verify_email(email, code), login=True)

        with reset:
            with st.form("request_reset_form", clear_on_submit=True):
                email = st.text_input("Registered email", key="reset_request_email")
                submitted = st.form_submit_button("Send recovery code", use_container_width=True)
            if submitted:
                with st.spinner("Requesting recovery code..."):
                    _result(reset_password(email))

            with st.form("complete_reset_form", clear_on_submit=True):
                email = st.text_input("Email address", key="recovery_email")
                code = st.text_input("Recovery code", key="recovery_code")
                password = st.text_input("New password", type="password", key="recovery_password")
                confirm = st.text_input("Confirm new password", type="password", key="recovery_confirm")
                submitted = st.form_submit_button("Update password", use_container_width=True)
            if submitted:
                if password != confirm:
                    st.error("Passwords do not match.")
                else:
                    with st.spinner("Updating password..."):
                        _result(complete_password_reset(email, code, password))


def require_auth():
    """Must run before any DataRevive dashboard content or data processing."""
    handle_oauth_return()
    if not is_authenticated():
        if st.session_state.get("authenticated"):
            logout_user()
            st.warning("Your session is unavailable. Please sign in again.")
        show_auth_page()
        st.stop()
    with st.sidebar:
        st.caption("Signed in as")
        st.text(st.session_state.get("user_email", ""))
        if st.button("Logout", key="datarevive_logout", use_container_width=True):
            logout_user()
            st.rerun()
        st.divider()
