"""Offline auth integration tests: real local HTTP bridge, simulated Supabase."""
from types import SimpleNamespace
from urllib.parse import urlsplit, parse_qs
from concurrent.futures import ThreadPoolExecutor
import time
import httpx
import pytest
import auth
import oauth_bridge as bridge
import session_store as store


class FakeAuth:
    def __init__(self, user_id="u1"):
        self.user = SimpleNamespace(id=user_id, email=f"{user_id}@example.invalid")
        self.session = SimpleNamespace(access_token="access-secret", refresh_token="refresh-secret",
                                       expires_at=time.time()+3600)
        self.refreshes = 0
        self.signouts = 0
        self.fail = False

    def response(self):
        return SimpleNamespace(session=self.session, user=self.user)

    def sign_in_with_password(self, credentials):
        assert credentials["password"] == "Password123"
        return self.response()

    def verify_otp(self, credentials):
        return self.response()

    def get_session(self):
        return self.session

    def refresh_session(self, refresh_token):
        assert refresh_token == self.session.refresh_token
        self.refreshes += 1
        if self.fail:
            raise ValueError("revoked")
        self.session = SimpleNamespace(access_token="renewed-access", refresh_token="renewed-refresh",
                                       expires_at=time.time()+3600)
        return self.response()

    def get_user(self, jwt=None):
        if self.fail:
            raise ValueError("revoked")
        return SimpleNamespace(user=self.user)

    def sign_out(self, options):
        assert options == {"scope": "local"}
        self.signouts += 1
        self.session = None

    def sign_in_with_oauth(self, credentials):
        assert credentials["provider"] == "google"
        assert credentials["options"]["redirect_to"] == bridge.CALLBACK_URL
        return SimpleNamespace(url="https://supabase.example.invalid/auth/v1/authorize")

    def exchange_code_for_session(self, params):
        assert params["auth_code"] == "mock-code"
        return self.response()

    def set_session(self, access_token, refresh_token):
        assert (access_token, refresh_token) == ("access-secret", "refresh-secret")
        return self.response()


def client(user_id="u1"):
    return SimpleNamespace(auth=FakeAuth(user_id))


@pytest.fixture(autouse=True)
def reset_registry():
    with store._lock:
        store._records.clear()
    with bridge._lock:
        bridge._pending.clear()
        bridge._ready.clear()
    yield
    with store._lock:
        store._records.clear()


@pytest.fixture
def env(monkeypatch):
    browser_id = store.issue()
    fake = SimpleNamespace(session_state={}, query_params={},
                           context=SimpleNamespace(cookies={store.BROWSER_COOKIE: browser_id}),
                           rerun=lambda: None, error=lambda msg: None)
    monkeypatch.setattr(auth, "st", fake)
    c = client()
    monkeypatch.setattr(auth, "new_client", lambda: c)
    return fake, c, browser_id


def test_email_refresh_and_dataset_isolation(env):
    fake, c, browser = env
    assert auth.login_user("u1@example.invalid", "Password123")["success"]
    fake.session_state["current_df"] = "current tab dataset"
    assert auth.is_authenticated()
    assert fake.session_state["current_df"] == "current tab dataset"
    fake.session_state = {}  # browser refresh / new WebSocket
    assert auth.is_authenticated()
    assert fake.session_state["user_id"] == "u1"
    assert "current_df" not in fake.session_state
    assert fake.session_state["supabase_client"] is c


def test_verification_refresh(env):
    fake, c, browser = env
    assert auth.verify_email("u1@example.invalid", "123456")["success"]
    fake.session_state = {}
    assert auth.is_authenticated()


def test_no_cookie_no_access(env):
    fake, c, browser = env
    fake.context.cookies.clear()
    assert not auth.login_user("u1@example.invalid", "Password123")["success"]
    fake.session_state["authenticated"] = True
    fake.session_state["current_df"] = "private"
    assert not auth.is_authenticated()
    assert not fake.session_state


def test_another_browser_cannot_restore(env):
    fake, c, browser = env
    assert auth.login_user("u1@example.invalid", "Password123")["success"]
    fake.context.cookies[store.BROWSER_COOKIE] = store.issue()
    assert not auth.is_authenticated()
    assert not fake.session_state
    fake.context.cookies[store.BROWSER_COOKIE] = "x"*43
    assert not auth.is_authenticated()


def test_refresh_token_renewal_and_serialization(env):
    fake, c, browser = env
    assert auth.login_user("u1@example.invalid", "Password123")["success"]
    c.auth.session.expires_at = time.time() - 5
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: store.verify(browser), range(12)))
    assert all(r and r[2] == "u1" for r in results)
    assert c.auth.refreshes == 1
    assert c.auth.session.refresh_token == "renewed-refresh"
    fake.session_state = {}
    assert auth.is_authenticated()


def test_revoked_session_clears_state(env):
    fake, c, browser = env
    assert auth.login_user("u1@example.invalid", "Password123")["success"]
    c.auth.session.expires_at = time.time() - 5
    c.auth.fail = True
    assert not auth.is_authenticated()
    assert not fake.session_state
    assert store.lookup(browser) is None


def test_logout_invalidates_other_tabs(env):
    fake, c, browser = env
    assert auth.login_user("u1@example.invalid", "Password123")["success"]
    other_tab = dict(fake.session_state)
    auth.logout_user()
    assert c.auth.signouts == 1
    assert not fake.session_state
    assert store.lookup(browser) is None
    fake.session_state = other_tab
    assert not auth.is_authenticated()
    assert not fake.session_state


def test_logout_even_if_remote_fails(env, monkeypatch):
    fake, c, browser = env
    assert auth.login_user("u1@example.invalid", "Password123")["success"]
    def offline(*args):
        raise ConnectionError()
    monkeypatch.setattr(c.auth, "sign_out", offline)
    auth.logout_user()
    assert not store.verify(browser)
    assert not fake.session_state


def test_expiry_and_stale_login(env):
    fake, c, browser = env
    assert auth.login_user("u1@example.invalid", "Password123")["success"]
    with pytest.raises(ValueError):
        store.bind(browser, client("u2"), "u2")
    store.lookup(browser).expires = time.monotonic()-1
    assert not auth.is_authenticated()
    assert store.lookup(browser) is None


def test_user_mismatch(env):
    fake, c, browser = env
    assert auth.login_user("u1@example.invalid", "Password123")["success"]
    c.auth.user.id = "different"
    assert not auth.is_authenticated()
    assert not fake.session_state


@pytest.fixture
def http_bridge():
    bridge.start_bridge(lambda: client())
    with httpx.Client(base_url=bridge.BRIDGE_URL, trust_env=False) as h:
        yield h
    with bridge._lock:
        server = bridge._server
        bridge._server = None
    server.shutdown()
    server.server_close()


def test_real_http_cookie_and_google_callback(http_bridge, monkeypatch):
    h = http_bridge
    r = h.get("/browser")
    assert r.status_code == 303
    assert r.headers["location"] == bridge.APP_URL + "/?auth_view=login"
    cookie = r.headers["set-cookie"]
    assert all(x in cookie for x in ("HttpOnly", "SameSite=Lax", "Path=/", "Max-Age=28800"))
    assert "access-secret" not in cookie and "refresh-secret" not in cookie
    browser_id = h.cookies.get(store.BROWSER_COOKIE)
    assert store.lookup(browser_id)
    assert h.get("/browser").headers.get("set-cookie") is None
    r = h.get("/start")
    assert r.status_code == 303
    attempt = h.cookies.get(bridge.COOKIE)
    assert attempt
    r = h.get("/callback", params={"code":"mock-code"})
    assert r.status_code == 303
    assert "access-secret" not in r.headers["location"]
    ticket = parse_qs(urlsplit(r.headers["location"]).query)["auth_ticket"][0]
    assert bridge.consume_ticket(ticket, attempt, store.issue()) is None
    assert bridge.consume_ticket(ticket, "wrong", browser_id) is None
    fake = SimpleNamespace(session_state={}, query_params={"auth_ticket":ticket},
                           context=SimpleNamespace(cookies={store.BROWSER_COOKIE:browser_id,bridge.COOKIE:attempt}),
                           rerun=lambda:None, error=lambda msg: pytest.fail(msg))
    monkeypatch.setattr(auth, "st", fake)
    monkeypatch.setattr(auth, "new_client", lambda: client())
    auth.handle_oauth_return()
    assert fake.session_state["authenticated"]
    assert not fake.query_params
    assert bridge.consume_ticket(ticket, attempt, browser_id) is None
    fake.session_state = {}
    assert auth.is_authenticated()
    auth.logout_user()
    assert not auth.is_authenticated()


def test_http_host_and_cross_site_rejected(http_bridge):
    h = http_bridge
    assert h.get("/browser",headers={"Host":"attacker.invalid"}).status_code == 400
    assert h.get("/browser",headers={"Sec-Fetch-Site":"cross-site"}).status_code == 403
    assert h.get("/start",headers={"Sec-Fetch-Site":"cross-site"}).status_code == 403


def test_expired_oauth_ticket_and_invalidated_browser():
    browser_id = store.issue()
    with bridge._lock:
        bridge._ready["t"] = (time.monotonic()-1,"a",browser_id,"x","y")
    assert bridge.consume_ticket("t","a",browser_id) is None
    with bridge._lock:
        bridge._ready["t"] = (time.monotonic()+90,"a",browser_id,"x","y")
    store.invalidate(browser_id,store.lookup(browser_id))
    assert bridge.consume_ticket("t","a",browser_id) is None


def test_app_refresh_gate_and_active_dataset(monkeypatch):
    """Actual app entrypoint, auth gate, widget navigation and new session."""
    from pathlib import Path
    import pandas as pd
    from streamlit.testing.v1 import AppTest
    root = Path(__file__).resolve().parents[1]
    if not (root / "assets").exists():
        pytest.skip("Requires integrated project UI assets")
    browser = store.issue()
    monkeypatch.setenv("DATAREVIVE_EXTERNAL", "0")
    monkeypatch.setattr(auth, "_browser_id", lambda: browser)
    monkeypatch.setattr(auth, "new_client", lambda: client())
    monkeypatch.setattr(auth, "google_login_url", lambda: bridge.BRIDGE_URL+"/start")
    def fresh():
        at = AppTest.from_file(str(root/"app.py"), default_timeout=30)
        return at
    at = fresh()
    at.query_params["auth_view"] = "login"
    at.run()
    assert not at.exception
    at.text_input(key="auth_email").set_value("u1@example.invalid")
    at.text_input(key="auth_password").set_value("Password123")
    next(b for b in at.button if b.label=="Log in →").click().run()
    assert not at.exception and at.session_state["authenticated"]
    at.button(key="workspace_sample").click().run()
    assert isinstance(at.session_state["current_df"],pd.DataFrame)
    at.button(key="side_Data Quality").click().run()
    at.button(key="run_detection").click().run()
    assert at.session_state["detect_result"]["errors"]
    # The same authenticated tab retains the current dataset during reruns.
    assert isinstance(at.session_state["current_df"],pd.DataFrame)
    new_tab = fresh().run()
    assert not new_tab.exception and new_tab.session_state["authenticated"]
    assert new_tab.session_state["current_df"] is None
    new_tab.button(key="logout").click().run()
    assert not new_tab.exception and "authenticated" not in new_tab.session_state
    at.run()
    assert not at.exception and "authenticated" not in at.session_state
    assert at.session_state["current_df"] is None
