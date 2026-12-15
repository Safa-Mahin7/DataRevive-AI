"""Process-local browser sessions. No tokens are written to disk or cookies."""
from dataclasses import dataclass, field
import secrets
import threading
import time

BROWSER_COOKIE = "datarevive_browser"
SESSION_SECONDS = 8 * 60 * 60
MAX_BROWSERS = 256
_lock = threading.RLock()
_records = {}


@dataclass
class BrowserSession:
    expires: float
    client: object = None
    user_id: str = ""
    generation: str = ""
    lock: object = field(default_factory=threading.RLock)


def _purge_locked():
    now = time.monotonic()
    for key, record in list(_records.items()):
        if record.expires <= now:
            del _records[key]


def purge():
    with _lock:
        _purge_locked()


def lookup(browser_id):
    if not isinstance(browser_id, str) or len(browser_id) != 43:
        return None
    with _lock:
        _purge_locked()
        return _records.get(browser_id)


def issue():
    with _lock:
        _purge_locked()
        if len(_records) >= MAX_BROWSERS:
            raise RuntimeError("Local session capacity reached")
        browser_id = secrets.token_urlsafe(32)
        _records[browser_id] = BrowserSession(time.monotonic() + SESSION_SECONDS)
        return browser_id


def cookie_header(browser_id):
    # HTTP loopback only; an HTTPS deployment needs Secure and a different bridge.
    return (f"{BROWSER_COOKIE}={browser_id}; Path=/; HttpOnly; "
            f"SameSite=Lax; Max-Age={SESSION_SECONDS}")


def invalidate(browser_id, record):
    with _lock:
        if _records.get(browser_id) is record:
            del _records[browser_id]
            return True
        return False


def revoke_client(client):
    if client is not None:
        try:
            client.auth.sign_out({"scope": "local"})
        except Exception:
            pass


def bind(browser_id, client, user_id):
    record = lookup(browser_id)
    if record is None:
        raise ValueError("Browser session expired")
    with record.lock:
        if lookup(browser_id) is not record:
            raise ValueError("Browser session expired")
        # Never replace a signed-in account with a stale login form or OAuth tab.
        if record.client is not None:
            raise ValueError("Browser already signed in; refresh or log out first")
        record.client = client
        record.user_id = str(user_id)
        record.generation = secrets.token_urlsafe(32)
        return record.generation


def verify(browser_id):
    record = lookup(browser_id)
    if record is None:
        return None
    with record.lock:
        if lookup(browser_id) is not record or record.client is None:
            return None
        try:
            # SDK get_session renews an expired access token using the stored
            # refresh token. Serialize calls to prevent refresh-token races.
            session = record.client.auth.get_session()
            if not session:
                raise ValueError("Missing session")
            expires_at = getattr(session, "expires_at", None)
            if expires_at is not None and expires_at <= time.time() + 60:
                renewed = record.client.auth.refresh_session(session.refresh_token)
                if not renewed.session:
                    raise ValueError("Refresh failed")
                session = renewed.session
            user = record.client.auth.get_user(session.access_token).user
            if not user or str(user.id) != record.user_id:
                raise ValueError("User mismatch")
            if lookup(browser_id) is not record:
                return None
            return record.generation, record.client, str(user.id), user.email or ""
        except Exception:
            # Fail closed. Do not leave a reusable local session on auth failure.
            invalidate(browser_id, record)
            revoke_client(record.client)
            return None


def logout(browser_id, generation):
    record = lookup(browser_id)
    if record is None or not generation:
        return
    with record.lock:
        if lookup(browser_id) is not record or record.generation != generation:
            return
        # Remove local access before contacting Supabase (even offline).
        invalidate(browser_id, record)
        revoke_client(record.client)
