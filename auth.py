"""Supabase authentication for the Render demo, scoped to Streamlit sessions."""
import os
import base64
import json
import time
from pathlib import Path
from urllib.parse import urlparse
import streamlit as st
from dotenv import load_dotenv
from supabase import create_client
from supabase.lib.client_options import SyncClientOptions
from supabase_auth._sync.storage import SyncMemoryStorage

load_dotenv(Path(__file__).resolve().parent / '.env')


def new_client():
    url = os.getenv('SUPABASE_URL', '')
    key = os.getenv('SUPABASE_KEY', '')
    if not url or not key or urlparse(url).scheme != 'https':
        raise ValueError('Valid HTTPS Supabase configuration is required.')
    if not key.startswith('sb_publishable_'):
        try:
            payload = key.split('.')[1]
            claims = json.loads(base64.urlsafe_b64decode(payload + '=' * (-len(payload) % 4)))
            if claims.get('role') != 'anon':
                raise ValueError('Not an anon key')
        except Exception as exc:
            raise ValueError('Use a Supabase publishable or legacy anon key.') from exc
    return create_client(url, key, options=SyncClientOptions(
        flow_type='pkce', storage=SyncMemoryStorage(), auto_refresh_token=False))


def _success(message):
    return {'success': True, 'message': message}


def _failure(message):
    return {'success': False, 'message': message}


def strong_password(password):
    return (len(password) >= 8 and any(c.isupper() for c in password)
            and any(c.islower() for c in password) and any(c.isdigit() for c in password))


def _sign_out(client):
    if client is not None:
        try:
            client.auth.sign_out({'scope': 'local'})
        except Exception:
            pass


def get_supabase():
    if not is_authenticated():
        raise PermissionError('Sign in first.')
    return st.session_state['supabase_client']


def auth_browser_ready():
    # No external browser-cookie setup is needed for a WebSocket-scoped session.
    return True


def browser_setup_url():
    raise RuntimeError('Browser setup is not required.')


def google_login_url():
    raise RuntimeError('Google OAuth is unavailable in this deployment.')


def handle_oauth_return():
    for key in ('auth_ticket', 'auth_status', 'auth_view'):
        if key in st.query_params:
            del st.query_params[key]


def _establish(client, response):
    if not response.session or not response.user:
        raise ValueError('No authenticated session.')
    verified = client.auth.get_user(response.session.access_token).user
    if not verified or str(verified.id) != str(response.user.id):
        raise ValueError('Invalid user session.')
    if st.session_state.get('authenticated'):
        raise ValueError('Log out before switching accounts.')
    st.session_state.clear()
    st.session_state.update(supabase_client=client, authenticated=True,
                            user_id=str(verified.id), user_email=verified.email or '',
                            auth_deadline=time.monotonic() + 8 * 60 * 60)


def register_user(email, password):
    if not email.strip() or not strong_password(password):
        return _failure('Enter an email and a password with at least eight characters, uppercase, lowercase and digits.')
    client = None
    try:
        client = new_client()
        response = client.auth.sign_up({'email': email.strip(), 'password': password})
        if response.session:
            _sign_out(client)
        return _success('Registration submitted. Check your inbox for a verification code, or log in if already verified.')
    except Exception:
        return _failure('Registration unavailable. Check your details and email delivery settings.')


def login_user(email, password):
    client = None
    try:
        client = new_client()
        response = client.auth.sign_in_with_password({'email': email.strip(), 'password': password})
        _establish(client, response)
        return _success('Login successful.')
    except Exception:
        _sign_out(client)
        return _failure('Unable to sign in. Check your password, email verification and server configuration.')


def verify_email(email, code):
    client = None
    try:
        client = new_client()
        response = client.auth.verify_otp({'email': email.strip(), 'token': code.strip(), 'type': 'email'})
        _establish(client, response)
        return _success('Email verified.')
    except Exception:
        _sign_out(client)
        return _failure('Verification failed. Check your email and code.')


def reset_password(email):
    if not email.strip():
        return _failure('Enter your registered email address.')
    try:
        new_client().auth.reset_password_for_email(email.strip())
        return _success('If the account can receive recovery email, a verification code has been requested.')
    except Exception:
        return _failure('Unable to request a recovery code. Try again later.')


def complete_password_reset(email, code, new_password):
    if not strong_password(new_password):
        return _failure('Choose a password with at least eight characters, uppercase, lowercase and digits.')
    client = None
    try:
        client = new_client()
        response = client.auth.verify_otp({'email': email.strip(), 'token': code.strip(), 'type': 'recovery'})
        if not response.session or not response.user:
            raise ValueError('Recovery session unavailable')
        client.auth.update_user({'password': new_password})
        return _success('Password updated. Please log in with your new password.')
    except Exception:
        return _failure('Password reset failed. Check the recovery code or request a new one.')
    finally:
        _sign_out(client)


def is_authenticated():
    state = st.session_state
    if not state.get('authenticated'):
        return False
    client = state.get('supabase_client')
    try:
        if client is None or time.monotonic() >= state.get('auth_deadline', 0):
            raise ValueError('Session expired')
        session = client.auth.get_session()
        if not session:
            raise ValueError('Missing session')
        expires_at = getattr(session, 'expires_at', None)
        if expires_at is not None and expires_at <= time.time() + 60:
            renewed = client.auth.refresh_session(session.refresh_token)
            if not renewed.session:
                raise ValueError('Refresh failed')
            session = renewed.session
        user = client.auth.get_user(session.access_token).user
        if not user or str(user.id) != state.get('user_id'):
            raise ValueError('User mismatch')
        state['user_email'] = user.email or ''
        return True
    except Exception:
        state.clear()
        _sign_out(client)
        state.update(route='login', auth_notice='Your session expired or was signed out. Sign in again.')
        return False


def logout_user():
    client = st.session_state.get('supabase_client')
    st.session_state.clear()
    st.query_params.clear()
    _sign_out(client)
