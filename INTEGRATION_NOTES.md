# DataRevive AI — final integration candidate

Base: tested commit 7d801dc; redesigned frontend ZIP; Member 3 V4 ZIP and integration guidelines.

## Start locally
On the existing feature/final-integration branch, with a clean working tree and Streamlit stopped, extract this ZIP into the existing project root. The archive contains no .env and no .git metadata. Keep your existing .env, and use the already configured Supabase project.

Run:
```bash
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://localhost:8501 (not the network address). Google callback remains http://localhost:8765/callback. Google/SMTP credentials are configured in Supabase, not in the repository.

## Integration decisions
- Original redesigned theme.css, assets, and Streamlit theme are copied unchanged. Existing landing/auth/workspace layouts and sidebar buttons are retained; small in-app CSS additions style the authenticated upload button and mobile logout.
- The workspace requires verified authentication. Landing upload and sample buttons prompt sign-in; the supplied synthetic sample can be opened on Home after login. No anonymous workspace bypass or unimplemented Remember me control.
- auth.py and oauth_bridge.py, cleaning.py, ai_recommendation.py and their existing tests remain unchanged. Auth UI calls the tested auth functions while retaining the new design.
- ml_engine.py and test_ml_engine.py are Member 3 V4 unchanged; ml_page.py adapts to the redesigned page title, preserves selected target and preferences across navigation, and handles no dataset. Sidebar buttons consume navigation_request and update main_navigation (the design has no sidebar radio). Smart Cleaning retains original input and records the successfully applied strategy. V4 always trains on the original frame and fits preprocessing on train data only.
- New upload clears results, context, and ML strategy. A per-session dataset fingerprint blocks a second final test/training cycle on the same data after finalization, including a failed test. This is not proof that a differently modified/reuploaded dataset is independent; new genuinely independent data is required. No automatic fresh-test workflow.
- Dataset understanding is passed to cleaning/detection and ML; recommendations receive relevant target, purpose and limitations. External services use the existing opt-in environment configuration.
- Streamlit and Plotly pinned to the versions used in the tested environment. No public deployment support is added.

## Verification
Run the full test suite locally before committing. Offline test suite includes 66 teammate backend tests and 5 Streamlit interaction tests (authentication calls mocked). The real credential-dependent Google/email/OTP/SMTP/Gemini/Kaggle flows and actual desktop/mobile visual appearance require local confirmation with your existing credentials. The integration test environment used Python 3.12; the team's Mac uses Python 3.13.

Do not merge or push until local review is complete.
