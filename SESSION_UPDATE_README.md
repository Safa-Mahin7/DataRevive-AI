# DataRevive AI — local authentication persistence update

This is a replacement patch for the uploaded DataRevive_auth_files.zip (latest redesigned app). It does not contain or modify .env, credentials, cleaning.py, ml_engine.py, ml_page.py, assets, or data files. The only app edits are auth imports, the gate, and the initial secure sign-in link. The replacement test_app_integration.py adds a single mock for browser setup to the existing offline UI tests.

## Install on macOS

1. Stop the existing Streamlit process with Ctrl+C in the terminal where it is running. Stop any second instance as well. Ports 8501 and 8765 must be available.
2. Download DataRevive-session-persistence-update.zip into Downloads.
3. Run:

```bash
cd ~/Desktop/DataRevive-AI
source venv/bin/activate
backup="$HOME/Desktop/DataRevive_session_backup_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$backup/tests"
cp app.py auth.py auth_ui.py oauth_bridge.py "$backup/"
[ ! -f session_store.py ] || cp session_store.py "$backup/"
[ ! -f tests/test_app_integration.py ] || cp tests/test_app_integration.py "$backup/tests/"
[ ! -f tests/test_auth_persistence.py ] || cp tests/test_auth_persistence.py "$backup/tests/"
unzip -o ~/Downloads/DataRevive-session-persistence-update.zip -d ~/Desktop/DataRevive-AI
python -m py_compile app.py auth.py auth_ui.py oauth_bridge.py session_store.py
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open exactly http://localhost:8501 (not 127.0.0.1 or a network address). If dependencies are missing, install from your existing requirements.txt. Expected versions used here: Streamlit 1.68.0, Supabase 2.34.1. Do not replace your .env. The existing APP_URL must be http://localhost:8501. Keep Supabase redirect allowlist entry http://localhost:8765/callback and previously configured Google OAuth Supabase callback unchanged.

## Manual acceptance test (real Supabase)

- On the landing page click Try demo. A fresh browser initially shows Continue to secure sign-in. Click it, and use the new tab; the setup sets an opaque HttpOnly cookie before login.
- Log in with a verified email/password (or verify email using the existing OTP form). Confirm the workspace appears. Refresh with Command+R. Confirm you stay logged in.
- In a second tab open http://localhost:8501 and confirm the same account opens.
- Log out in one tab, then refresh the second. It must not open the workspace. A tab already showing the workspace is invalidated on its next Streamlit interaction or reload.
- Sign in again via Continue to secure sign-in, then Continue with Google. Choose your Google account, and keep the callback in the same browser/profile. Refresh after the workspace appears.
- Check that ordinary widget interactions still retain active dataset and ML state within a tab. A full browser refresh may reset those data and workflow states; this patch persists authentication only.
- Optional Chrome check: DevTools > Application > Cookies > localhost. datarevive_browser should contain a random value with HttpOnly checked and SameSite Lax. It must not contain your email, password, JWT or refresh token. Do not share screenshots of cookie values.

## Implementation & boundaries

- Local server generates 256-bit opaque cookie IDs, records them in process-local memory, and ignores unknown or expired IDs. A browser cookie is not a hardware fingerprint: possession is the binding. Cookies use HttpOnly, SameSite=Lax and an 8-hour absolute lifetime from browser setup. They are not renewed indefinitely.
- One authenticated Supabase client per browser record. All access and refresh tokens stay in that server process. User identity is verified by Supabase, and expiry/renewal checks serialize per browser.
- Google uses the existing PKCE loopback callback, a separate short-lived attempt cookie and a one-use ticket bound to both cookies. No access or refresh tokens are in URLs.
- Logout removes the server record before best-effort local-scope Supabase sign-out. An old browser cookie cannot restore the session; there is no token in that cookie. A new sign-in needs a new browser setup cookie. A remote JWT may remain valid at Supabase until its own expiry; the local record is already blocked.
- Session records are capped at 256, cleaned at expiry, and not persisted on disk. A server restart, expiry, cleared cookies, another profile, invalid/revoked session or failed auth verification can require re-login. Login stays active between refreshes only while the same local Streamlit process and valid session are available.
- This is for trusted localhost development only. The cookie intentionally uses HTTP loopback without Secure to support local browsers. It is a bearer credential; any other local process serving localhost can be a security risk because cookies are not isolated by port. Do not expose Streamlit or the bridge to the network. A real deployment needs HTTPS, Secure cookies, proper production callback URLs, session rotation on authentication, and a hardened shared session store.
- The original redesigned UI is retained, except for a one-time browser setup step before email or Google login.
- Authentication tests simulate Supabase responses; the HTTP bridge and Streamlit AppTest tests are real. Actual Google sign-in and Chrome cookie behavior on your Mac still require the manual acceptance test. Chromium executable was unavailable here, and browser installation was blocked. No live credentials were used.
- Test result on integrated source plus the latest uploaded quality patch: 85 passed, including 14 authentication tests. One dependency deprecation warning. No changes pushed to GitHub.

## Rollback

Stop Streamlit and copy the four backed-up Python files and test files back from the printed backup directory. Remove only newly added session_store.py and tests/test_auth_persistence.py if they were not present before this patch. Do not change .env.
