"""Supabase auth for DataRevive. No global authenticated client."""
import os
import base64
import json
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client
from supabase.lib.client_options import SyncClientOptions
from supabase_auth._sync.storage import SyncMemoryStorage
from oauth_bridge import APP_URL, BRIDGE_URL, COOKIE, start_bridge, consume_ticket
import session_store as sessions

load_dotenv(Path(__file__).resolve().parent / ".env")


def new_client():
    url = os.getenv("SUPABASE_URL", "")
    key = os.getenv("SUPABASE_KEY", "")
    if not url or not key:
        raise ValueError("Supabase configuration is missing.")
    if not key.startswith("sb_publishable_"):
        # Also accept a legacy anon JWT; never accept service_role or secret keys.
        try:
            payload = key.split(".")[1]
            claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
            if claims.get("role") != "anon":
                raise ValueError("Not an anon key")
        except Exception as exc:
            raise ValueError("Use the Supabase publishable key or legacy anon key.") from exc
    if os.getenv("APP_URL", APP_URL).rstrip("/") != APP_URL:
        raise ValueError("This local OAuth configuration requires localhost:8501.")
    return create_client(url, key, options=SyncClientOptions(
        flow_type="pkce", storage=SyncMemoryStorage(), auto_refresh_token=False
    ))


def _success(message):
    return {"success": True, "message": message}


def _failure(message):
    return {"success": False, "message": message}


def strong_password(password):
    return (len(password) >= 8 and any(c.isupper() for c in password)
            and any(c.islower() for c in password)
            and any(c.isdigit() for c in password))


def _sign_out(client):
    if client is not None:
        try:
            client.auth.sign_out({"scope": "local"})
        except Exception:
            # Local state is still cleared on failure.
            pass


def get_supabase():
    if "supabase_client" not in st.session_state:
        st.session_state["supabase_client"] = new_client()
    return st.session_state["supabase_client"]


def _browser_id():
    return st.context.cookies.get(sessions.BROWSER_COOKIE)


def auth_browser_ready():
    return sessions.lookup(_browser_id()) is not None


def browser_setup_url():
    start_bridge(new_client)
    return BRIDGE_URL + "/browser"


def _set_identity(generation, client, user_id, email):
    if st.session_state.get("auth_generation") != generation:
        # A new browser tab or identity must not inherit another user's data.
        st.session_state.clear()
    st.session_state.update(
        supabase_client=client, authenticated=True, auth_generation=generation,
        user_id=user_id, user_email=email
    )


def _establish(client, response):
    if not response.session or not response.user:
        raise ValueError("No authenticated session.")
    verified = client.auth.get_user().user
    if not verified or str(verified.id) != str(response.user.id):
        raise ValueError("Invalid user session.")
    generation = sessions.bind(_browser_id(), client, verified.id)
    _set_identity(generation, client, str(verified.id), verified.email or "")


def register_user(email, password):
    if not email.strip() or not strong_password(password):
        return _failure("Enter an email and a password with at least eight characters, uppercase, lowercase and digits.")
    client = None
    try:
        client = new_client()
        response = client.auth.sign_up({"email": email.strip(), "password": password})
        if response.session:
            _sign_out(client)
        return _success("Registration submitted. Check your inbox for a verification code, or log in if already verified.")
    except Exception:
        return _failure("Registration unavailable. Check your details and email delivery settings.")


def login_user(email, password):
    if not auth_browser_ready():
        return _failure("Open secure sign-in again before continuing.")
    client = None
    try:
        client = new_client()
        response = client.auth.sign_in_with_password({
            "email": email.strip(), "password": password
        })
        _establish(client, response)
        return _success("Login successful.")
    except Exception:
        _sign_out(client)
        return _failure("Unable to sign in. Check your password and email verification.")


def verify_email(email, code):
    if not auth_browser_ready():
        return _failure("Open secure sign-in again before continuing.")
    client = None
    try:
        client = new_client()
        response = client.auth.verify_otp({
            "email": email.strip(), "token": code.strip(), "type": "email"
        })
        _establish(client, response)
        return _success("Email verified.")
    except Exception:
        _sign_out(client)
        return _failure("Verification failed. Check your email and code.")


def reset_password(email):
    if not email.strip():
        return _failure("Enter your registered email address.")
    try:
        new_client().auth.reset_password_for_email(email.strip())
        return _success("If the account can receive recovery email, a verification code has been requested.")
    except Exception:
        return _failure("Unable to request a recovery code. Try again later.")


def complete_password_reset(email, code, new_password):
    if not strong_password(new_password):
        return _failure("Choose a password with at least eight characters, uppercase, lowercase and digits.")
    client = None
    try:
        client = new_client()
        response = client.auth.verify_otp({
            "email": email.strip(), "token": code.strip(), "type": "recovery"
        })
        if not response.session or not response.user:
            raise ValueError("Recovery session unavailable")
        client.auth.update_user({"password": new_password})
        return _success("Password updated. Please log in with your new password.")
    except Exception:
        return _failure("Password reset failed. Check the recovery code or request a new one.")
    finally:
        _sign_out(client)


def is_authenticated():
    """Revalidate on every rerun, including a fresh Streamlit WebSocket."""
    identity = sessions.verify(_browser_id())
    if identity is None:
        if st.session_state.get("authenticated"):
            st.session_state.clear()
        return False
    _set_identity(*identity)
    return True


def logout_user():
    sessions.logout(_browser_id(), st.session_state.get("auth_generation"))
    st.session_state.clear()
    st.query_params.clear()


def google_login_url():
    return start_bridge(new_client)


def handle_oauth_return():
    view = st.query_params.get("auth_view")
    if view == "login":
        del st.query_params["auth_view"]
        st.session_state["route"] = "login"
    ticket = st.query_params.get("auth_ticket")
    status = st.query_params.get("auth_status")
    if ticket is None and status is None:
        return
    st.query_params.clear()
    if ticket:
        tokens = consume_ticket(ticket, st.context.cookies.get(COOKIE), _browser_id())
        if tokens:
            client = None
            try:
                client = new_client()
                response = client.auth.set_session(*tokens)
                _establish(client, response)
                st.rerun()
                return
            except Exception:
                _sign_out(client)
    st.session_state["route"] = "login"
    st.error("Google sign-in could not be completed. Start a fresh Google login in this browser.")
