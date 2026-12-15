"""Loopback-only Google OAuth bridge for DataRevive's local Streamlit demo."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from http.cookies import SimpleCookie
from urllib.parse import urlsplit, parse_qs, urlencode
import secrets
import threading
import time
import session_store as sessions

APP_URL = "http://localhost:8501"
BRIDGE_URL = "http://localhost:8765"
CALLBACK_URL = BRIDGE_URL + "/callback"
COOKIE = "datarevive_oauth_attempt"

_lock = threading.RLock()
_pending = {}
_ready = {}
_server = None


def _purge_locked():
    now = time.monotonic()
    for store in (_pending, _ready):
        for key in list(store):
            if store[key][0] <= now:
                del store[key]


def consume_ticket(ticket, browser_cookie, session_cookie):
    """Redeem once, only in the browser that started this flow."""
    if (not isinstance(ticket, str) or not isinstance(browser_cookie, str)
            or not isinstance(session_cookie, str)):
        return None
    if len(ticket) > 100 or len(browser_cookie) > 100 or len(session_cookie) > 100:
        return None
    with _lock:
        _purge_locked()
        entry = _ready.get(ticket)
        if not entry or not secrets.compare_digest(
            entry[1].encode(), browser_cookie.encode()
        ) or not secrets.compare_digest(entry[2], session_cookie) or not sessions.lookup(session_cookie):
            return None
        del _ready[ticket]
        return entry[3], entry[4]


def start_bridge(client_factory):
    """One callback listener per Python process; no shared authenticated client."""
    global _server
    with _lock:
        if _server is not None:
            return BRIDGE_URL + "/start"

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                # No request URLs, OAuth codes or tickets in terminal logs.
                pass

            def _cookie(self, name=COOKIE):
                try:
                    cookies = SimpleCookie()
                    cookies.load(self.headers.get("Cookie", ""))
                    value = cookies.get(name)
                    return value.value if value else ""
                except Exception:
                    return ""

            def _reply(self, status, location=None, cookie=None):
                self.send_response(status)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Content-Security-Policy", "default-src 'none'")
                if location:
                    self.send_header("Location", location)
                if cookie:
                    self.send_header("Set-Cookie", cookie)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def _fail(self):
                self._reply(303, APP_URL + "/?auth_status=failed")

            def do_GET(self):
                # Reject other Host values and absolute-form requests.
                if self.headers.get("Host", "").lower() != "localhost:8765":
                    self._reply(400)
                    return
                url = urlsplit(self.path)
                if url.netloc or url.scheme:
                    self._reply(400)
                    return
                if url.path in ("/browser", "/start"):
                    if self.headers.get("Sec-Fetch-Site") == "cross-site":
                        self._reply(403)
                        return
                    if url.path == "/browser":
                        self._browser()
                    else:
                        self._start()
                elif url.path == "/callback":
                    self._callback(parse_qs(url.query))
                else:
                    self._reply(404)

            def _browser(self):
                try:
                    browser_id = self._cookie(sessions.BROWSER_COOKIE)
                    if sessions.lookup(browser_id):
                        self._reply(303, APP_URL + "/?auth_view=login")
                    else:
                        browser_id = sessions.issue()
                        self._reply(303, APP_URL + "/?auth_view=login",
                                    sessions.cookie_header(browser_id))
                except Exception:
                    self._reply(303, APP_URL + "/?auth_status=failed")

            def _start(self):
                try:
                    session_cookie = self._cookie(sessions.BROWSER_COOKIE)
                    record = sessions.lookup(session_cookie)
                    if record is None or record.client is not None:
                        self._reply(303, APP_URL + "/?auth_view=login")
                        return
                    browser_id = secrets.token_urlsafe(32)
                    client = client_factory()
                    response = client.auth.sign_in_with_oauth({
                        "provider": "google",
                        "options": {
                            "redirect_to": CALLBACK_URL,
                            "query_params": {"prompt": "select_account"}
                        }
                    })
                    destination = urlsplit(response.url)
                    if destination.scheme != "https" or not destination.hostname:
                        raise ValueError("Invalid authorization URL")
                    with _lock:
                        _purge_locked()
                        _pending.pop(self._cookie(), None)
                        if len(_pending) >= 128:
                            raise RuntimeError("Too many pending attempts")
                        _pending[browser_id] = (time.monotonic() + 600, client, session_cookie)
                    cookie = (
                        f"{COOKIE}={browser_id}; Path=/; HttpOnly; "
                        "SameSite=Lax; Max-Age=600"
                    )
                    self._reply(303, response.url, cookie)
                except Exception:
                    self._fail()

            def _callback(self, params):
                browser_id = self._cookie()
                codes = params.get("code", [])
                with _lock:
                    _purge_locked()
                    attempt = _pending.pop(browser_id, None)
                if (not attempt or attempt[2] != self._cookie(sessions.BROWSER_COOKIE)
                        or not sessions.lookup(attempt[2])) or len(codes) != 1 or not codes[0] or params.get("error"):
                    self._fail()
                    return
                try:
                    # Client retains the original PKCE verifier in its own storage.
                    response = attempt[1].auth.exchange_code_for_session({
                        "auth_code": codes[0]
                    })
                    session = response.session
                    if not session or not response.user:
                        raise ValueError("No authenticated session")
                    ticket = secrets.token_urlsafe(32)
                    with _lock:
                        _purge_locked()
                        if len(_ready) >= 128:
                            raise RuntimeError("Too many completed attempts")
                        _ready[ticket] = (
                            time.monotonic() + 90, browser_id, attempt[2],
                            session.access_token, session.refresh_token
                        )
                    # Only an expiring, browser-bound one-use ticket in the URL.
                    self._reply(303, APP_URL + "/?" + urlencode({"auth_ticket": ticket}))
                except Exception:
                    self._fail()

        class SessionServer(ThreadingHTTPServer):
            def service_actions(self):
                sessions.purge()
                with _lock:
                    _purge_locked()

        server = SessionServer(("127.0.0.1", 8765), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True,
                         name="datarevive-oauth-loopback").start()
        _server = server
        return BRIDGE_URL + "/start"
