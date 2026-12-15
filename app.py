from __future__ import annotations

import hashlib
import base64
import importlib
import json
import math
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from auth import (
    login_user, register_user, verify_email, reset_password,
    complete_password_reset, is_authenticated, logout_user,
    google_login_url, handle_oauth_return, auth_browser_ready, browser_setup_url
)

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
COMPONENTS = ROOT / "components"
load_dotenv(ROOT / ".env", override=False)

st.set_page_config(
    page_title="DataRevive AI — Data Recovery Workspace",
    page_icon=str(ASSETS / "crystal-mark.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": "DataRevive AI · Target-Driven Intelligent Data Cleaning and Recovery Engine"},
)

NAV_ITEMS = [
    ("Home", "⌂"),
    ("Dataset Overview", "▤"),
    ("Data Quality", "⌕"),
    ("Smart Cleaning", "✳"),
    ("ML Optimization", "⌁"),
    ("Dataset Recommendations", "◈"),
    ("Export Results", "⇩"),
]

# Optional teammate modules. These are adapters only; all algorithms remain external.
BACKENDS: dict[str, Any] = {}
BACKEND_IMPORT_ERRORS: dict[str, str] = {}
for module_name in ("cleaning", "ml_engine", "ai_recommendation"):
    try:
        BACKENDS[module_name] = importlib.import_module(module_name)
    except Exception as exc:  # a missing/incomplete backend must never block the frontend
        BACKEND_IMPORT_ERRORS[module_name] = str(exc)


def init_state() -> None:
    defaults = {
        "route": "landing",
        "workspace_page": "Home",
        "main_navigation": "Home",
        "demo_mode": False,
        "user": None,
        "current_df": None,
        "active_version": 0,
        "active_clean_strategy": None,
        "applied_clean_report": None,
        "original_df": None,
        "cleaned_df": None,
        "dataset_name": None,
        "dataset_source_bytes": None,
        "detect_result": None,
        "clean_result": None,
        "understanding_result": None,
        "ai_context": None,
        "recommendation_result": None,
        "ml_result": None,
        "last_backend_error": None,
        "auth_notice": None,
        "auth_mode": "login",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


handle_oauth_return()
was_authenticated = st.session_state.get("authenticated", False)
if is_authenticated():
    st.session_state["route"] = "workspace"
    st.session_state["user"] = {"id": st.session_state["user_id"], "email": st.session_state["user_email"]}
    st.session_state["demo_mode"] = False
elif was_authenticated:
    st.session_state.clear()
    st.session_state["auth_notice"] = "Your session expired or was signed out. Sign in again."
    st.session_state["route"] = "login"
init_state()


def clear_dataset_results():
    for key in list(st.session_state):
        if key.startswith("ml_") and key != "ml_finalized_datasets":
            st.session_state.pop(key, None)
    for key in ("detect_result", "clean_result", "understanding_result", "ai_context",
                "recommendation_result", "ml_result", "last_backend_error", "cleaned_df",
                "clean_target", "quality_filter_column", "quality_filter_values", "discovery_purpose"):
        st.session_state.pop(key, None)
    init_state()
    st.session_state.update(active_version=0, active_clean_strategy=None, applied_clean_report=None)


def activate_dataset(restore=False, go_ml=False):
    s = st.session_state
    source = s.original_df if restore else s.cleaned_df
    if not isinstance(source, pd.DataFrame):
        return
    selection = s.get("ml_selection", {}).copy()
    strategy = None if restore else s.get("ml_cleaning_strategy")
    report = None if restore else s.get("clean_result")
    version = 0 if restore else s.active_version + 1
    for key in list(s):
        if key.startswith("ml_") and key != "ml_finalized_datasets":
            s.pop(key, None)
    for key in ("detect_result", "clean_result", "cleaned_df", "recommendation_result",
                "understanding_result", "ai_context", "last_backend_error", "quality_filter_column",
                "quality_filter_values", "discovery_purpose"):
        s.pop(key, None)
    init_state()
    s.update(current_df=source.copy(deep=True), active_version=version,
             active_clean_strategy=strategy, applied_clean_report=report,
             ml_selection=selection, ml_cleaning_strategy=strategy)
    if go_ml:
        s.navigation_request = "ML Optimization"
    st.rerun()


def css() -> str:
    try:
        return (COMPONENTS / "theme.css").read_text(encoding="utf-8")
    except OSError:
        return ""


def install_theme(workspace: bool = False) -> None:
    sidebar_css = "section[data-testid='stSidebar']{display:block!important;visibility:visible!important;}@media(max-width:760px){section[data-testid='stSidebar']{display:none!important;}}" if workspace else "section[data-testid='stSidebar']{display:none!important;}"
    # st.html inserts style-only blocks into the app document; st.markdown sanitizes <style>.
    extra_css = """.stFormSubmitButton>button{color:#071329!important;font-size:14px!important;font-weight:600!important}.stFormSubmitButton>button [data-testid='stMarkdownContainer'],.stFormSubmitButton>button p{color:#071329!important;font-size:14px!important}.st-key-landing_csv [data-testid='stFileUploaderDropzone'] button{height:58px!important;min-height:58px!important;width:245px!important;border-radius:999px!important;border:1px solid rgba(255,255,255,.96)!important;background:linear-gradient(110deg,#fff,#dff8ff)!important;color:#071329!important;font-size:0!important;box-shadow:0 5px 28px rgba(56,190,255,.23)!important}.st-key-landing_csv [data-testid='stFileUploaderDropzone'] button:before{content:'↥';font:600 18px Inter,sans-serif!important;margin-right:10px;color:#167bff}.st-key-landing_csv [data-testid='stFileUploaderDropzone'] button:after{content:'Upload CSV';font:600 15px Inter,sans-serif!important;color:#071329}@media(max-width:760px){.upload-card{justify-content:flex-start!important;padding-top:37px!important}.st-key-workspace_csv [data-testid='stFileUploaderDropzone'] button{position:absolute!important;left:50%!important;bottom:25px!important;transform:translateX(-50%)!important;margin:0!important}}"""
    integration_css = """
    .st-key-landing_upload_auth button{height:58px!important;min-height:58px!important;max-width:245px!important;border-radius:999px!important;background:linear-gradient(110deg,#fff,#dff8ff)!important;color:#071329!important;box-shadow:0 5px 28px rgba(56,190,255,.23)!important}
    .st-key-mobile_logout{display:none!important}
    @media(max-width:760px){.st-key-mobile_logout{display:block!important}}
    """
    button_fix_css = """
[data-testid="stMainBlockContainer"] .stButton>button[kind="primary"],
[data-testid="stMainBlockContainer"] .stFormSubmitButton>button,
[data-testid="stMainBlockContainer"] .stDownloadButton>button,
.stMainBlockContainer:has(.hero-copy) [data-testid="stFileUploaderDropzone"] button,
.st-key-landing_csv [data-testid="stFileUploaderDropzone"] button,
.st-key-workspace_csv [data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(135deg, #1649a5, #087da4) !important;
    color: #ffffff !important;
    border: 1px solid #38bdf8 !important;
    box-shadow: 0 4px 18px rgba(56,189,248,.20) !important;
}

[data-testid="stMainBlockContainer"] .stButton>button[kind="primary"] *,
[data-testid="stMainBlockContainer"] .stFormSubmitButton>button *,
[data-testid="stMainBlockContainer"] .stDownloadButton>button *,
.stMainBlockContainer:has(.hero-copy) [data-testid="stFileUploaderDropzone"] button:before,
.stMainBlockContainer:has(.hero-copy) [data-testid="stFileUploaderDropzone"] button:after,
.st-key-landing_csv [data-testid="stFileUploaderDropzone"] button:before,
.st-key-landing_csv [data-testid="stFileUploaderDropzone"] button:after,
.st-key-workspace_csv [data-testid="stFileUploaderDropzone"] button:before,
.st-key-workspace_csv [data-testid="stFileUploaderDropzone"] button:after {
    color: #ffffff !important;
}

[data-testid="stMainBlockContainer"] .stButton>button[kind="primary"]:hover,
[data-testid="stMainBlockContainer"] .stFormSubmitButton>button:hover,
[data-testid="stMainBlockContainer"] .stDownloadButton>button:hover,
[data-testid="stMainBlockContainer"] [data-testid="stFileUploaderDropzone"] button:hover {
    filter: brightness(1.15);
}

[data-testid="stMainBlockContainer"] button:disabled {
    opacity: 0.45 !important;
    cursor: not-allowed !important;
}
"""
    st.html(f"<style>{css()}\n{sidebar_css}\n{extra_css}\n{integration_css}\n{button_fix_css}</style>")


def logo_html(size: int = 40) -> str:
    return f"<img class='brand-gem' src='data:image/svg+xml;base64,{base64.b64encode((ASSETS / 'crystal-mark.svg').read_bytes()).decode()}' style='width:{size}px;height:{size}px' alt='DataRevive crystal mark'>"


def brand(lockup: bool = True, size: int = 40) -> str:
    return f"<div class='brand-lockup'>{logo_html(size)}<span>DataRevive <b>AI</b></span></div>" if lockup else logo_html(size)


def cube_scene(height: int = 560, small: bool = False) -> None:
    image_path = ASSETS / "glass-cube.png"
    if not image_path.exists():
        st.markdown("<div class='cube-fallback' aria-hidden='true'><span>✧</span></div>", unsafe_allow_html=True)
        return
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    img_height = "84%" if small else "96%"
    html = f"""<!doctype html><html><head><meta charset='utf-8'><style>
    *{{box-sizing:border-box}}html,body{{margin:0;width:100%;height:100%;overflow:hidden;background:transparent}}
    .scene{{position:relative;width:100%;height:{height}px;overflow:hidden;isolation:isolate;background:transparent;perspective:1200px}}
    .glow{{position:absolute;inset:16% 7% 5% 5%;border-radius:50%;background:radial-gradient(ellipse at 57% 58%,rgba(26,111,255,.24),rgba(32,91,203,.09) 31%,transparent 69%);filter:blur(35px);animation:breathe 7s ease-in-out infinite alternate}}
    .floor{{position:absolute;bottom:3%;left:0;right:0;height:25%;background:radial-gradient(ellipse at 58% 39%,rgba(29,131,255,.22),rgba(59,70,180,.10) 28%,transparent 70%);filter:blur(19px);transform:rotateX(66deg);transform-origin:bottom;opacity:.7}}
    .cube{{position:absolute;width:100%;height:100%;object-fit:contain;object-position:center center;left:0;top:0;filter:drop-shadow(0 28px 42px rgba(15,79,209,.32));transform:translate3d(0,0,0) rotate(-1deg);animation:float 8s ease-in-out infinite;transition:transform .45s cubic-bezier(.2,.7,.2,1);will-change:transform}}
    .spark{{position:absolute;width:3px;height:3px;border-radius:50%;background:#d8f8ff;box-shadow:0 0 12px 3px rgba(61,215,255,.85);animation:twinkle 3s ease-in-out infinite;pointer-events:none}}
    .s1{{left:24%;top:28%;animation-delay:-.8s}}.s2{{left:78%;top:32%;width:2px;height:2px;animation-delay:-1.7s}}.s3{{left:67%;top:73%;animation-delay:-2.4s}}.s4{{left:34%;top:65%;width:2px;height:2px;animation-delay:-.1s}}
    .orbit{{position:absolute;width:65%;height:21%;left:12%;top:50%;border-top:1px solid rgba(84,202,255,.23);border-radius:50%;transform:rotate(-27deg);filter:drop-shadow(0 0 5px rgba(44,161,255,.45));pointer-events:none}}
    @keyframes float{{0%,100%{{transform:translate3d(0,0,0) rotate(-1deg)}}50%{{transform:translate3d(0,-11px,0) rotate(.4deg)}}}}
    @keyframes breathe{{from{{opacity:.48;transform:scale(.94)}}to{{opacity:.9;transform:scale(1.06)}}}}
    @keyframes twinkle{{0%,100%{{opacity:.22;transform:scale(.7)}}50%{{opacity:1;transform:scale(1.5)}}}}
    @media(prefers-reduced-motion:reduce){{*,*:before,*:after{{animation:none!important;transition:none!important}}}}
    </style></head><body><div class='scene' id='scene'><div class='glow'></div><div class='floor'></div><div class='orbit'></div><img class='cube' id='cube' src='data:image/png;base64,{encoded}' style='height:{img_height}' alt='Translucent sapphire glass cube being reconstructed from crystalline fragments'><i class='spark s1'></i><i class='spark s2'></i><i class='spark s3'></i><i class='spark s4'></i></div>
    <script>const s=document.getElementById('scene'),c=document.getElementById('cube');s.addEventListener('pointermove',e=>{{const r=s.getBoundingClientRect(),x=(e.clientX-r.left)/r.width-.5,y=(e.clientY-r.top)/r.height-.5;c.style.transform=`translate3d(${{x*12}}px,${{y*9-7}}px,0) rotate(${{-1+x*2}}deg)`}});s.addEventListener('pointerleave',()=>c.style.transform='');</script></body></html>"""
    st.components.v1.html(html, height=height, scrolling=False)


def set_route(route: str) -> None:
    st.session_state.route = route
    st.rerun()


def open_demo() -> None:
    # A sample workspace is still authenticated; no guest access to backend services.
    open_auth()


def open_auth() -> None:
    st.session_state.auth_mode = "login"
    st.session_state.route = "login"
    st.rerun()


def top_header(landing: bool = True) -> None:
    left, center, right = st.columns([1.3, 1.55, 1], vertical_alignment="center")
    with left:
        st.markdown(brand(size=42), unsafe_allow_html=True)
    with center:
        if landing:
            c1, c2, c3 = st.columns(3, gap="small")
            with c1:
                st.button("Overview", key="nav_overview", on_click=lambda: st.session_state.update(route="landing"))
            with c2:
                st.button("How it works", key="nav_how", on_click=open_auth)
            with c3:
                st.button("About", key="nav_about", on_click=lambda: st.session_state.update(route="landing"))
    with right:
        st.markdown("<div class='header-right'>", unsafe_allow_html=True)
        st.button("Try demo ↗", key="header_demo", on_click=open_auth, type="secondary")
        st.markdown("</div>", unsafe_allow_html=True)


def read_csv_upload(uploaded: Any) -> tuple[pd.DataFrame | None, str | None]:
    if uploaded is None:
        return None, None
    try:
        payload = uploaded.getvalue()
        if len(payload) > 200 * 1024 * 1024:
            return None, "This file exceeds the 200 MB limit."
        if not st.session_state.get("authenticated"):
            return None, "Sign in before uploading a dataset."
        frame = pd.read_csv(BytesIO(payload))
        if frame.empty and len(frame.columns) == 0:
            return None, "The CSV is empty or could not be parsed into columns."
        clear_dataset_results()
        st.session_state.current_df = frame.copy(deep=True)
        st.session_state.original_df = frame.copy(deep=True)
        st.session_state.cleaned_df = None
        st.session_state.dataset_name = uploaded.name
        st.session_state.dataset_source_bytes = payload
        return frame, None
    except Exception as exc:
        return None, f"Could not read this CSV: {exc}"


def maybe_capture_upload(widget_key: str, route_after: bool = True) -> None:
    file = st.session_state.get(widget_key)
    if file is None:
        return
    seen = st.session_state.get("_seen_uploads", {})
    signature = (file.name, hashlib.sha256(file.getvalue()).hexdigest())
    if seen.get(widget_key) == signature:
        return
    frame, error = read_csv_upload(file)
    seen[widget_key] = signature
    st.session_state._seen_uploads = seen
    if error:
        st.error(error)
    elif frame is not None and route_after:
        st.session_state.route = "workspace"
        st.session_state.navigation_request = "Home"
        st.rerun()


def upload_widget(key: str, label: str = "Drag and drop your CSV here · CSV only · Up to 200 MB") -> None:
    st.file_uploader(
        label,
        type=["csv"],
        accept_multiple_files=False,
        key=key,
        help="CSV format only. Maximum file size: 200 MB.",
        label_visibility="collapsed",
    )
    maybe_capture_upload(key)


def render_landing() -> None:
    install_theme()
    top_header(landing=True)
    left, right = st.columns([0.90, 1.10], vertical_alignment="center", gap="small")
    with left:
        st.markdown("""
        <section class="hero-copy">
          <div class="eyebrow"><i></i> A I &nbsp; D A T A &nbsp; R E C O V E R Y</div>
          <h1><span>Messy data.</span><span class="gradient-text">Made clear.</span></h1>
          <p>Find hidden errors, recover missing values<br class="desktop-break"> and measure how your data improves.</p>
        </section>
        """, unsafe_allow_html=True)
        a, b = st.columns([1.08, 1], vertical_alignment="center", gap="small")
        with a:
            st.button("Upload CSV", key="landing_upload_auth", on_click=open_auth, type="primary", use_container_width=True)
        with b:
            st.button("Explore sample →", key="explore_sample", on_click=open_auth)
    with right:
        st.markdown("<div class='hero-art-shell'>", unsafe_allow_html=True)
        cube_scene(height=560)
        st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<div class='scroll-cue'><span></span><i></i></div>", unsafe_allow_html=True)


def load_sample() -> None:
    path = ROOT / "datasets" / "demo_sample.csv"
    try:
        frame = pd.read_csv(path)
        clear_dataset_results()
        st.session_state.current_df = frame.copy(deep=True)
        st.session_state.original_df = frame.copy(deep=True)
        st.session_state.cleaned_df = None
        st.session_state.dataset_name = "demo_sample.csv · synthetic sample"
        st.session_state.dataset_source_bytes = path.read_bytes()
        st.session_state.demo_mode = False
        st.session_state.route = "workspace"
        st.session_state.navigation_request = "Home"
    except Exception as exc:
        st.session_state.last_backend_error = f"Sample could not be opened: {exc}"


def auth_result(result, signed_in=False):
    if result["success"]:
        if signed_in:
            st.rerun()
        st.success(result["message"])
    else:
        st.error(result["message"])


def render_auth() -> None:
    install_theme()
    head_l, _, head_r = st.columns([1, 1, 1], vertical_alignment="center")
    with head_l:
        st.markdown(brand(size=42), unsafe_allow_html=True)
    with head_r:
        st.button("← Back to home", key="back_home", on_click=lambda: set_route("landing"), type="secondary")
    form_col, art_col = st.columns([1.06, .94], vertical_alignment="center", gap="large")
    with form_col, st.container(key="auth_card"):
        if st.session_state.get("auth_notice"):
            st.warning(st.session_state.pop("auth_notice"))
        if not auth_browser_ready():
            st.markdown("<h1 class='auth-title'>Welcome <span class='gradient-text'>back</span></h1>", unsafe_allow_html=True)
            st.caption("Set up this browser once for secure sign-in and refresh recovery.")
            try:
                st.link_button("Continue to secure sign-in ↗", browser_setup_url(), use_container_width=True)
                st.caption("Continue in the new tab. Cookies must be enabled.")
            except Exception:
                st.error("Local sign-in service unavailable. Check that port 8765 is free.")
        else:
            mode = st.session_state.auth_mode
            if mode == "reset":
                st.markdown("<h1 class='auth-title'>Reset <span class='gradient-text'>password</span></h1><p class='auth-subtitle'>We'll send a recovery code to your email.</p>", unsafe_allow_html=True)
                with st.form("reset_form"):
                    email = st.text_input("Email address", placeholder="you@example.com", key="reset_email")
                    submit = st.form_submit_button("Send recovery code →", use_container_width=True)
                if submit:
                    auth_result(reset_password(email))
                with st.form("complete_reset_form", clear_on_submit=True):
                    email = st.text_input("Registered email address")
                    code = st.text_input("Recovery code")
                    password = st.text_input("New password", type="password")
                    confirm = st.text_input("Confirm new password", type="password")
                    submit = st.form_submit_button("Update password →", use_container_width=True)
                if submit:
                    if password != confirm:
                        st.error("The passwords do not match.")
                    else:
                        auth_result(complete_password_reset(email, code, password))
                st.button("Back to login", key="reset_back", on_click=lambda: st.session_state.update(auth_mode="login"))
            elif mode == "verify":
                st.markdown("<h1 class='auth-title'>Verify <span class='gradient-text'>email</span></h1><p class='auth-subtitle'>Enter the code sent to your registered email.</p>", unsafe_allow_html=True)
                with st.form("verify_form", clear_on_submit=True):
                    email = st.text_input("Email address", placeholder="you@example.com")
                    code = st.text_input("Verification code")
                    submit = st.form_submit_button("Verify and sign in →", use_container_width=True)
                if submit:
                    auth_result(verify_email(email, code), signed_in=True)
                st.button("Back to login", key="verify_back", on_click=lambda: st.session_state.update(auth_mode="login"))
            else:
                is_signup = mode == "signup"
                title = "Create your account" if is_signup else "Welcome <span class='gradient-text'>back</span>"
                subtitle = "Start a secure DataRevive AI workspace." if is_signup else "Log in to your DataRevive AI workspace."
                st.markdown(f"<h1 class='auth-title'>{title}</h1><p class='auth-subtitle'>{subtitle}</p>", unsafe_allow_html=True)
                with st.form("auth_form", clear_on_submit=True):
                    email = st.text_input("Email address", placeholder="you@example.com", key="auth_email")
                    password = st.text_input("Password", type="password", placeholder="Enter your password", key="auth_password")
                    confirm = st.text_input("Confirm password", type="password", placeholder="Re-enter your password") if is_signup else ""
                    if is_signup:
                        st.caption("Use at least 8 characters, uppercase, lowercase and a digit.")
                    submit = st.form_submit_button("Create account →" if is_signup else "Log in →", use_container_width=True)
                if submit:
                    if not valid_email(email):
                        st.error("Enter a valid email address.")
                    elif is_signup and password != confirm:
                        st.error("The passwords do not match.")
                    else:
                        auth_result(register_user(email, password) if is_signup else login_user(email,password), signed_in=not is_signup)
                if is_signup:
                    st.markdown("<div class='auth-switch'>Already have an account?</div>", unsafe_allow_html=True)
                    st.button("Log in", key="switch_login", on_click=lambda: st.session_state.update(auth_mode="login"))
                else:
                    x, y = st.columns([1, 1], vertical_alignment="bottom")
                    with x:
                        st.markdown("<div class='auth-switch'>New to DataRevive AI?</div>", unsafe_allow_html=True)
                        st.button("Sign up", key="switch_signup", on_click=lambda: st.session_state.update(auth_mode="signup"))
                    with y:
                        st.button("Forgot password?", key="forgot", on_click=lambda: st.session_state.update(auth_mode="reset"))
                st.button("Verify email", key="switch_verify", on_click=lambda: st.session_state.update(auth_mode="verify"))
            st.markdown("<div class='auth-divider'><span>OR</span></div>", unsafe_allow_html=True)
            try:
                st.link_button("Continue with Google ↗", google_login_url(), use_container_width=True)
            except Exception:
                st.warning("Google sign-in unavailable. Email sign-in is still available.")
    with art_col:
        cube_scene(height=590)


def valid_email(email: str) -> bool:
    return bool(re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", (email or "").strip()))


def workspace_sidebar() -> None:
    with st.sidebar:
        st.markdown(brand(size=36), unsafe_allow_html=True)
        st.markdown("<div class='sidebar-kicker'>W O R K S P A C E</div><div class='sidebar-rule'></div>", unsafe_allow_html=True)
        requested = st.session_state.pop("navigation_request", None)
        if requested in dict(NAV_ITEMS):
            st.session_state.main_navigation = requested
        st.session_state.workspace_page = st.session_state.main_navigation
        for item, icon in NAV_ITEMS:
            active = st.session_state.workspace_page == item
            if st.button(f"{icon}    {item}", key=f"side_{item}", type="primary" if active else "secondary", use_container_width=True):
                st.session_state.main_navigation = item
                st.session_state.workspace_page = item
                st.rerun()
        st.markdown("<div class='sidebar-spacer'></div><div class='sidebar-rule'></div>", unsafe_allow_html=True)
        filename = st.session_state.dataset_name or "No dataset uploaded"
        st.markdown(f"<div class='sidebar-dataset'><span class='db-icon'>◫</span><span>{escape_html(filename)}</span></div>", unsafe_allow_html=True)
        st.caption(st.session_state.get("user_email", "Signed in"))
        if st.button("Log out", key="logout", use_container_width=True):
            logout_user()
            st.rerun()


def escape_html(value: Any) -> str:
    text = str(value)
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#39;")


def workspace_header() -> None:
    if st.session_state.get("mobile_nav") != st.session_state.workspace_page:
        st.session_state.mobile_nav = st.session_state.workspace_page
    st.selectbox("Navigate workspace", [item for item, _ in NAV_ITEMS], key="mobile_nav", label_visibility="collapsed", on_change=lambda: st.session_state.update(main_navigation=st.session_state.mobile_nav, workspace_page=st.session_state.mobile_nav))
    left, right = st.columns([3, 1], vertical_alignment="center")
    with left:
        st.markdown(f"<div class='breadcrumb'>Workspace <span>/</span> {escape_html(st.session_state.workspace_page)}</div>", unsafe_allow_html=True)
    with right:
        if st.button("Log out", key="mobile_logout", use_container_width=True):
            logout_user()
            st.rerun()
    if current_frame() is not None:
        version = st.session_state.active_version
        st.caption(f"Active dataset: {'Cleaned version ' + str(version) if version else 'Original'} · {len(current_frame()):,} rows")
        if version and st.button("Restore original dataset", key="restore_active"):
            activate_dataset(restore=True)


def workspace_page_title(title: str, subtitle: str, highlight: str | None = None) -> None:
    st.markdown(f"<div class='eyebrow compact'><i></i> A I &nbsp; D A T A &nbsp; R E C O V E R Y</div><h1 class='workspace-title'>{title}{(' <span class=\"gradient-text\">' + highlight + '</span>') if highlight else ''}</h1><p class='workspace-subtitle'>{subtitle}</p>", unsafe_allow_html=True)


def current_frame() -> pd.DataFrame | None:
    frame = st.session_state.get("current_df")
    return frame if isinstance(frame, pd.DataFrame) else None


def metadata(target: str | None = None) -> dict[str, Any]:
    df = current_frame()
    if df is None:
        return {"columns": [], "dtypes": {}, "rows": 0, "column_count": 0, "purpose": "", "target_column": target}
    return {
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "rows": len(df),
        "column_count": len(df.columns),
        "purpose": (st.session_state.get("ai_context") or {}).get("purpose", ""),
        "target_column": target,
    }


def call_backend(module: str, function: str, *args: Any, **kwargs: Any) -> tuple[Any | None, str | None]:
    mod = BACKENDS.get(module)
    if mod is None:
        return None, f"Backend unavailable: {module}.{function} is not installed. Add the teammate module to the project root; the frontend contract is ready."
    fn = getattr(mod, function, None)
    if not callable(fn):
        return None, f"Backend unavailable: {module}.{function} was not found."
    try:
        return fn(*args, **kwargs), None
    except Exception as exc:
        return None, f"{module}.{function} returned an error: {exc}"


def unavailable(message: str, title: str = "Backend module unavailable") -> None:
    st.markdown(f"<div class='unavailable'><span class='unavailable-mark'>!</span><div><b>{escape_html(title)}</b><p>{escape_html(message)}</p></div></div>", unsafe_allow_html=True)


def metric_value(obj: Any, candidates: list[str]) -> Any:
    """Find named result fields without converting or generating metrics."""
    if isinstance(obj, dict):
        lowered = {str(k).lower(): v for k, v in obj.items()}
        for name in candidates:
            if name.lower() in lowered:
                return lowered[name.lower()]
        for value in obj.values():
            found = metric_value(value, candidates)
            if found is not None:
                return found
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            found = metric_value(value, candidates)
            if found is not None:
                return found
    return None


def dataframe_from_result(result: Any) -> pd.DataFrame | None:
    if isinstance(result, pd.DataFrame):
        return result.copy()
    if isinstance(result, dict):
        for key in ("cleaned_df", "cleaned_data", "dataframe", "df", "data"):
            value = result.get(key)
            if isinstance(value, pd.DataFrame):
                return value.copy()
    if isinstance(result, (tuple, list)):
        for value in result:
            if isinstance(value, pd.DataFrame):
                return value.copy()
    return None


def findings_frame(result: Any) -> pd.DataFrame | None:
    if isinstance(result, pd.DataFrame):
        return result.copy()
    if isinstance(result, dict):
        for key in ("errors", "findings", "issues", "error_records", "records", "error_table"):
            value = result.get(key)
            if isinstance(value, pd.DataFrame):
                return value.copy()
            if isinstance(value, list) and value and all(isinstance(item, dict) for item in value):
                return pd.DataFrame(value)
    if isinstance(result, (list, tuple)) and result and all(isinstance(item, dict) for item in result):
        return pd.DataFrame(result)
    return None


def show_backend_result(result: Any, label: str) -> None:
    if result is None:
        st.info(f"No {label} result is available yet.")
    elif isinstance(result, pd.DataFrame):
        st.dataframe(result, use_container_width=True, hide_index=True)
    elif isinstance(result, (dict, list, tuple)):
        safe = result
        if isinstance(result, dict):
            safe = {str(k): v for k, v in result.items() if not isinstance(v, pd.DataFrame)}
        try:
            st.json(safe, expanded=False)
        except Exception:
            st.write(str(result))
    else:
        st.write(result)


def page_home() -> None:
    workspace_header()
    st.markdown("<div class='workspace-home-heading'>", unsafe_allow_html=True)
    left, right = st.columns([1.28, .72], vertical_alignment="center")
    with left:
        workspace_page_title("Upload your", "Detect errors, recover missing values and evaluate ML performance.", "dataset")
    with right:
        cube_scene(height=270, small=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("<div class='upload-card'><div class='upload-cloud'>⇧</div><div class='upload-title'>Drag and drop your CSV here</div><div class='upload-meta'>CSV only <span>·</span> Up to 200 MB</div></div>", unsafe_allow_html=True)
    upload_widget("workspace_csv")
    st.button("Explore sample →", key="workspace_sample", on_click=load_sample)
    if current_frame() is not None:
        frame = current_frame()
        st.success(f"{st.session_state.dataset_name} loaded · {len(frame):,} rows × {len(frame.columns):,} columns")
        st.markdown("#### Data preview")
        st.dataframe(frame.head(12), use_container_width=True, hide_index=True)
    else:
        st.markdown("<div class='feature-strip'><span>⌕ &nbsp; Error detection</span><i></i><span>✳ &nbsp; Smart cleaning</span><i></i><span>⌁ &nbsp; ML optimization</span></div>", unsafe_allow_html=True)
        st.caption("Upload a CSV to enable dataset-aware workspace tools. No analytics are generated until a connected backend returns results.")


def page_overview() -> None:
    workspace_header()
    workspace_page_title("Dataset", "A clear view of the structure and context in your uploaded file.", "overview")
    df = current_frame()
    if df is None:
        unavailable("Upload a CSV from Home to inspect its schema, preview, and backend-generated understanding.", "No dataset loaded")
        return
    name, rows, cols = st.columns([2, 1, 1])
    name.markdown(f"<div class='stat-glass'><small>FILE</small><strong>{escape_html(st.session_state.dataset_name)}</strong></div>", unsafe_allow_html=True)
    rows.markdown(f"<div class='stat-glass'><small>ROWS</small><strong>{len(df):,}</strong></div>", unsafe_allow_html=True)
    cols.markdown(f"<div class='stat-glass'><small>COLUMNS</small><strong>{len(df.columns):,}</strong></div>", unsafe_allow_html=True)
    st.markdown("### Interactive preview")
    st.dataframe(df.head(200), use_container_width=True, hide_index=True, height=320)
    st.markdown("### Schema", unsafe_allow_html=True)
    types = pd.DataFrame({"Column": df.columns.astype(str), "Data type": df.dtypes.astype(str).values})
    st.dataframe(types, use_container_width=True, hide_index=True)
    st.markdown("### Statistical profile")
    profile, err = call_backend("cleaning", "profile_dataset", df.copy(deep=True))
    if err:
        st.warning(err)
    else:
        if isinstance(profile, dict):
            missing = profile.get("missing_values", {})
            unique = profile.get("unique_values", {})
            numeric = profile.get("numeric_columns", [])
            statistics = profile.get("numeric_statistics", {})

            total_missing = sum(missing.values())
            total_cells = df.shape[0] * df.shape[1]

            c1, c2, c3, c4 = st.columns(4)

            c1.metric("Numerical Columns", len(numeric))
            c2.metric("Non-Numerical Columns", len(df.columns) - len(numeric))
            c3.metric("Missing Values", total_missing)
            c4.metric("Duplicate Rows", profile.get("duplicate_rows", 0))

            missing_pct = (
                total_missing / total_cells * 100
                if total_cells else 0
            )

            st.caption(f"Overall missing values: {missing_pct:.2f}%")

            st.markdown("#### Column-wise Analysis")

            column_summary = pd.DataFrame([
                {
                    "Column": str(col),
                    "Data Type": str(df[col].dtype),
                    "Missing Values": missing.get(str(col), 0),
                    "Missing (%)": round(
                        missing.get(str(col), 0) / max(len(df), 1) * 100, 2
                    ),
                    "Unique Values": unique.get(str(col), 0)
                }
                for col in df.columns
            ])

            st.dataframe(
                column_summary,
                width="stretch",
                hide_index=True
            )

            st.markdown("#### Numerical Statistics")

            if statistics:
                stats_df = pd.DataFrame.from_dict(
                    statistics, orient="index"
                ).reset_index()

                stats_df = stats_df.rename(columns={
                    "index": "Column",
                    "mean": "Mean",
                    "median": "Median",
                    "min": "Minimum",
                    "max": "Maximum",
                    "std": "Standard Deviation"
                })

                st.dataframe(
                    stats_df.round(3),
                    width="stretch",
                    hide_index=True
                )

                st.markdown("#### Data Distribution")

                import plotly.express as px

                selected_column = st.selectbox(
                    "Select a numerical column",
                    options=list(statistics.keys()),
                    key="profile_distribution_column"
                )

                values = pd.to_numeric(
                    df[selected_column], errors="coerce"
                ).dropna()

                values = values[
                    ~values.isin([float("inf"), float("-inf")])
                ]

                fig = px.histogram(
                    x=values,
                    nbins=30,
                    labels={"x": selected_column},
                    title=f"Distribution of {selected_column}"
                )

                fig.update_traces(
                    marker_color="#38bdf8",
                    marker_line_width=1,
                    marker_line_color="#0f172a"
                )

                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    bargap=0.08,
                    height=350,
                    yaxis_title="Frequency"
                )

                st.plotly_chart(
                    fig,
                    width="stretch"
                )

            else:
                st.info("No numerical statistics available.")

        else:
            show_backend_result(profile, "profile")
    st.markdown("### Dataset understanding", unsafe_allow_html=True)
    st.caption("Domain, purpose, ML task and logical validation suggestions are provided only by the connected AI recommendation backend.")
    if st.button("Understand dataset", key="understand_dataset", type="primary"):
        with st.spinner("Analyzing dataset with Gemini AI..."):
            result, err = call_backend("ai_recommendation", "understand_dataset", metadata())
        print("DATASET UNDERSTANDING RESULT:", result, flush=True)
        print("DATASET UNDERSTANDING ERROR:", err, flush=True)
        st.session_state.understanding_result = result
        st.session_state.ai_context = result if isinstance(result, dict) and not result.get("error") else None
        # Earlier context-dependent results no longer describe the current rules.
        for key in ("detect_result","clean_result","cleaned_df","ml_cleaning_strategy","ml_result","ml_trained","ml_config","recommendation_result"):
            st.session_state.pop(key, None)
        init_state()
        st.session_state.ml_cleaning_strategy = st.session_state.active_clean_strategy
        st.session_state.last_backend_error = err
    if st.session_state.last_backend_error and st.session_state.understanding_result is None:
        unavailable(st.session_state.last_backend_error)
    elif st.session_state.understanding_result is not None:
        result = st.session_state.understanding_result

        if isinstance(result, dict):
            if result.get("error"):
                st.warning(result["error"])
            else:
                st.success("Dataset analysis completed successfully!")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Dataset Domain")
                st.write(result.get("domain") or "Not identified")

            with col2:
                st.markdown("#### Possible ML Task")
                st.write(result.get("possible_task") or "Not identified")

            st.markdown("#### Dataset Purpose")
            st.write(result.get("purpose") or "Not identified")

            st.markdown("#### Identified Attributes")
            attributes = result.get("attributes") or []
            for attribute in attributes:
                st.write("•", attribute)

            st.markdown("#### AI-Generated Logical Rules")
            rules = result.get("logical_rules") or []

            if rules:
                for index, rule in enumerate(rules, 1):
                    st.write(f"{index}. {rule}")
                st.caption("Suggested rules require validation before correction.")
            else:
                st.info("No logical rules identified.")

        else:
            show_backend_result(result, "dataset understanding")


def page_quality() -> None:
    workspace_header()
    workspace_page_title("Data", "Inspect returned validation findings and cell-level errors.", "quality")
    df = current_frame()
    if df is None:
        unavailable("Upload a CSV before requesting data-quality analysis.", "No dataset loaded")
        return
    st.markdown(f"<div class='subtle-note'>Current dataset · <b>{escape_html(st.session_state.dataset_name)}</b> · {len(df):,} rows × {len(df.columns):,} columns</div>", unsafe_allow_html=True)
    if st.button("Run error detection", key="run_detection", type="primary"):
        result, err = call_backend("cleaning", "detect_errors", df.copy(deep=True), context=st.session_state.get("ai_context"))
        st.session_state.detect_result = result
        st.session_state.last_backend_error = err
    result = st.session_state.detect_result
    if result is None:
        if st.session_state.last_backend_error:
            unavailable(st.session_state.last_backend_error)
        else:
            unavailable("The error-detection backend has not returned findings. Connect cleaning.detect_errors(df, context=None) to populate this section.", "No quality results yet")
        return
    score = metric_value(result, ["quality_score", "score", "data_quality_score"])
    if isinstance(score, (int, float)) and 0 <= float(score) <= 100:
        st.markdown(f"<div class='quality-ring' style='--score:{float(score)}'><div><b>{float(score):g}</b><small>QUALITY</small></div></div>", unsafe_allow_html=True)
    else:
        st.markdown("<div class='subtle-note'>A quality score will appear only if returned by the connected backend.</div>", unsafe_allow_html=True)
    if isinstance(result, dict):
        conformity = result.get("statistical_conformity")
        if conformity is not None:
            st.metric("Statistical conformity (all cells)", f"{conformity:.2f}%")
        counts = [("Missing", "missing_count"), ("Duplicates", "duplicate_count"), ("Corrupted", "corrupted_count"), ("Inconsistent", "inconsistent_count"), ("Logical flags", "logical_error_count"), ("Potential outliers", "outlier_count")]
        for start in (0, 3):
            for col, (label, key) in zip(st.columns(3), counts[start:start+3]):
                col.metric(label, result.get(key, 0))
        if result.get("outlier_count"):
            st.warning("Potential outliers require review even when structural quality is 100%. Unusual values are not necessarily errors.")
        st.caption("Quality measures completeness, uniqueness, consistency and validity under available rules; Gemini flags may require confirmation.")
    st.markdown("### Error findings")
    findings = findings_frame(result)
    if findings is not None:
        filterable = [column for column in findings.columns if findings[column].nunique(dropna=False) > 1 and findings[column].nunique(dropna=False) <= 40]
        filtered = findings
        if filterable:
            filter_column = st.selectbox("Filter findings by", ["All findings", *map(str, filterable)], key="quality_filter_column")
            if filter_column != "All findings":
                values = sorted(findings[filter_column].fillna("(missing)").astype(str).unique().tolist())
                selected = st.multiselect("Values", values, default=values, key="quality_filter_values")
                filtered = findings[findings[filter_column].fillna("(missing)").astype(str).isin(selected)]
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        # Only annotate cells when the backend explicitly supplies zero-based row_index/column pairs.
        row_key = next((c for c in findings.columns if str(c).lower() == "row_index"), None)
        column_key = next((c for c in findings.columns if str(c).lower() == "column"), None)
        if row_key and column_key:
            preview = df.head(100)
            marked: set[tuple[int, str]] = set()
            for _, finding in findings.iterrows():
                try:
                    row_index = int(finding[row_key])
                    column_name = str(finding[column_key])
                    if 0 <= row_index < len(preview) and column_name in preview.columns:
                        marked.add((row_index, column_name))
                except (TypeError, ValueError):
                    continue
            if marked:
                styles = pd.DataFrame("", index=preview.index, columns=preview.columns)
                for row_index, column_name in marked:
                    styles.iloc[row_index, styles.columns.get_loc(column_name)] = "background-color: rgba(251,113,133,.2); color: #fff"
                st.markdown("#### Cells identified by backend findings")
                st.dataframe(preview.style.apply(lambda _: styles, axis=None), use_container_width=True, hide_index=True)
    else:
        show_backend_result(result, "quality analysis")
    st.caption("No quality score or error count is inferred by the frontend.")


def page_cleaning() -> None:
    workspace_header()
    workspace_page_title("Smart", "Review backend-generated corrections before exporting.", "cleaning")
    df = current_frame()
    if df is None:
        unavailable("Upload a CSV before cleaning.", "No dataset loaded")
        return
    st.markdown("#### Cleaning configuration")
    a, b = st.columns([1, 1], vertical_alignment="bottom")
    with a:
        strategy = st.selectbox("Missing-value strategy", ["median", "mean", "knn"], format_func=lambda x: {"median":"Median", "mean":"Mean", "knn":"KNN"}[x], key="clean_strategy")
    with b:
        pending_target = st.session_state.pop("ml_requested_clean_target", None)
        if pending_target in df.columns:
            st.session_state["clean_target"] = pending_target
        target = st.selectbox("Target column (optional)", ["— None —", *df.columns.astype(str).tolist()], key="clean_target")
    if st.button("Apply cleaning strategy", key="apply_cleaning", type="primary"):
        target_col = None if target == "— None —" else target
        result, err = call_backend("cleaning", "clean_dataset", df.copy(deep=True), strategy=strategy, target_column=target_col, context=st.session_state.get("ai_context"))
        st.session_state.clean_result = result
        st.session_state["review_clean_target"] = target_col
        st.session_state["review_revision"] = st.session_state.get("review_revision", 0) + 1
        st.session_state.cleaned_df = None
        st.session_state.ml_cleaning_strategy = st.session_state.active_clean_strategy
        for key in ("ml_result","ml_trained","ml_config","ml_validation_hash","recommendation_result"):
            st.session_state.pop(key, None)
        init_state()
        st.session_state.last_backend_error = err
        cleaned = dataframe_from_result(result) if result is not None else None
        if cleaned is not None:
            st.session_state.cleaned_df = cleaned
            st.session_state.ml_cleaning_strategy = strategy
    if st.button("Return to ML Optimization", key="return_ml"):
        st.session_state.navigation_request = "ML Optimization"
        st.rerun()
    if st.session_state.clean_result is None:
        if st.session_state.last_backend_error:
            unavailable(st.session_state.last_backend_error)
        else:
            unavailable("Cleaning is not run automatically. Connect cleaning.clean_dataset(df, strategy='median', target_column=None, context=None) to return a cleaned dataset.", "Cleaning backend not connected")
        st.markdown("#### Original dataset preview")
        st.dataframe(df.head(12), use_container_width=True, hide_index=True)
        return
    if isinstance(st.session_state.cleaned_df, pd.DataFrame):
        st.markdown("#### Optional outlier recovery")
        protected = {st.session_state.get("review_clean_target"), (st.session_state.get("ml_selection") or {}).get("target"), None if target == "— None —" else target}
        protected.discard(None)
        if not protected:
            st.info("Select a target column to protect it before reviewing outlier replacements (or confirm this dataset has no target).")
        confirmed = bool(protected) or st.checkbox("This dataset has no target column", key="review_no_target")
        if confirmed:
            suggestions, err = call_backend("cleaning", "outlier_suggestions", st.session_state.cleaned_df, protected_columns=protected, context=st.session_state.get("ai_context"))
            if err:
                st.warning(err)
            elif suggestions:
                st.caption("These are estimates, not verified values. Approved edits affect the active CSV after activation, not the independent ML evaluation.")
                labels = [f"Row {e['row_id']} · {e['column']}: {e['original_value']} → {e['corrected_value']:.6g}" for e in suggestions]
                chosen = st.multiselect("Approve individual replacements", range(len(labels)), format_func=lambda i: labels[i], key=f"review_choices_{st.session_state.get('review_revision',0)}")
                if st.button("Apply approved replacements", disabled=not chosen, key="apply_review"):
                    updated, err = call_backend("cleaning", "apply_outlier_review", st.session_state.clean_result, [(suggestions[i]['row_id'], suggestions[i]['column']) for i in chosen], protected_columns=protected, context=st.session_state.get("ai_context"))
                    if err:
                        st.error(err)
                    else:
                        st.session_state.clean_result = updated
                        st.session_state.cleaned_df = updated['cleaned_df']
                        st.session_state.review_revision += 1
                        st.rerun()
            else:
                st.caption("No eligible outlier replacements found.")
    if isinstance(st.session_state.cleaned_df, pd.DataFrame):
        st.caption("Apply the cleaned copy to all workspace tools. The original upload remains available. ML evaluation uses train-only preprocessing on original data.")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Use Cleaned Dataset", key="activate_cleaned", type="primary"):
                activate_dataset()
        with c2:
            if st.button("Use Cleaned Dataset & Continue to ML", key="activate_cleaned_ml", type="primary"):
                activate_dataset(go_ml=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Active dataset before cleaning")
        st.dataframe(df.head(12), use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### Cleaned dataset")
        cleaned = st.session_state.cleaned_df
        if cleaned is None:
            st.info("The backend returned a result, but no DataFrame was found in the return value. The result is shown below without assuming a cleaned preview format.")
            show_backend_result(st.session_state.clean_result, "cleaning")
        else:
            st.dataframe(cleaned.head(12), use_container_width=True, hide_index=True)
    st.markdown("#### Correction history and explanations")
    result = st.session_state.clean_result
    a,b = st.columns(2)
    a.metric("Quality before", f"{result['quality_before']:.2f}%")
    b.metric("Quality after", f"{result['quality_after']:.2f}%")
    st.dataframe(pd.DataFrame(result.get("corrections", [])), use_container_width=True)
    st.markdown("#### Uncertain values requiring review")
    st.dataframe(pd.DataFrame(result.get("uncertain_errors", [])), use_container_width=True)


def page_ml() -> None:
    workspace_header()
    workspace_page_title("ML", "Train, validate, and confirm on independent data.", "optimization")
    from ml_page import render_ml_page
    render_ml_page()


def page_recommendations() -> None:
    workspace_header()
    workspace_page_title("Dataset", "Discover relevant datasets returned by the recommendation backend.", "recommendations")
    df = current_frame()
    if df is None:
        unavailable("Upload a CSV before requesting dataset recommendations.", "No dataset loaded")
        return
    limitations: Any = None
    if st.session_state.ml_result is not None:
        limitations = metric_value(st.session_state.ml_result, ["limitations", "warnings", "dataset_limitations"])
    purpose = st.text_input("Dataset purpose (optional, non-sensitive)", value=str((st.session_state.get("ai_context") or {}).get("purpose", "")), key="discovery_purpose")
    if st.button("Find dataset recommendations", key="find_recommendations", type="primary"):
        search_meta = metadata((st.session_state.get("ml_selection") or {}).get("target"))
        search_meta["purpose"] = purpose or search_meta["purpose"]
        result, err = call_backend("ai_recommendation", "recommend_datasets", search_meta, limitations or [])
        st.session_state.recommendation_result = result
        st.session_state.last_backend_error = err
    result = st.session_state.recommendation_result
    if result is None:
        unavailable(st.session_state.last_backend_error or "Connect ai_recommendation.recommend_datasets(metadata, limitations) to show genuine suggestions. No recommendation cards are fabricated.", "Recommendation backend unavailable" if st.session_state.last_backend_error else "No recommendations returned")
        return
    entries = result if isinstance(result, list) else result.get("recommendations", []) if isinstance(result, dict) else []
    if not entries:
        show_backend_result(result, "recommendations")
        st.info("The backend returned no recommendation entries in a recognized list format.")
        return
    for start in range(0, len(entries), 3):
        cols = st.columns(3)
        for col, entry in zip(cols, entries[start:start+3]):
            if not isinstance(entry, dict):
                continue
            title = entry.get("title") or entry.get("name") or "Dataset recommendation"
            description = entry.get("description", "")
            reason = entry.get("reason") or entry.get("recommendation_reason", "")
            relevance = entry.get("relevance") or entry.get("relevance_score")
            url = entry.get("url") or entry.get("link")
            with col:
                st.markdown(f"<div class='recommend-card'><div class='kaggle-mark'>KAGGLE <span>DATASET</span></div><h3>{escape_html(title)}</h3><p>{escape_html(description)}</p><div class='recommend-reason'>{escape_html(reason)}</div>{f'<div class=\"relevance\">RELEVANCE <b>{float(relevance):g}%</b></div>' if isinstance(relevance,(int,float)) and 0<=float(relevance)<=100 else ''}</div>", unsafe_allow_html=True)
                if isinstance(url, str) and url.startswith(("https://", "http://")):
                    st.link_button("Open dataset ↗", url, use_container_width=True)
    st.caption("Recommendation titles, relevance and external links are sourced from the backend response.")


def page_export() -> None:
    workspace_header()
    workspace_page_title("Export", "Download only source data and results that actually exist.", "results")
    df = current_frame()
    if df is None:
        unavailable("Upload a CSV to enable source-data export.", "No dataset loaded")
        return
    st.markdown("### Dataset exports")
    a, b = st.columns(2)
    with a:
        original_bytes = st.session_state.dataset_source_bytes
        if original_bytes is None:
            original_bytes = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download original CSV", original_bytes, file_name=Path(st.session_state.dataset_name or "dataset.csv").name.replace(" · synthetic sample", ""), mime="text/csv", key="download_original")
    with b:
        cleaned = st.session_state.cleaned_df
        if cleaned is None and st.session_state.active_version:
            cleaned = df
        if isinstance(cleaned, pd.DataFrame):
            st.download_button("Download cleaned CSV", cleaned.to_csv(index=False).encode("utf-8"), file_name="cleaned_" + Path(st.session_state.dataset_name or "dataset.csv").name.replace(" · synthetic sample", ""), mime="text/csv", key="download_cleaned")
        else:
            st.button("Cleaned CSV unavailable", disabled=True, key="cleaned_unavailable")
            st.caption("A cleaned file appears here only after a backend returns a cleaned DataFrame.")
    st.download_button("Download active dataset CSV", df.to_csv(index=False).encode("utf-8"), file_name="active_dataset.csv", mime="text/csv", key="download_active")
    st.markdown("### Correction report")
    report = st.session_state.clean_result or st.session_state.applied_clean_report
    if report is None:
        st.info("No cleaning result is available to export as a correction report.")
    elif isinstance(report, pd.DataFrame):
        st.download_button("Download correction report", report.to_csv(index=False).encode("utf-8"), file_name="correction_report.csv", mime="text/csv", key="download_report")
    else:
        report_json = json.dumps({k:v for k,v in report.items() if k!="cleaned_df"}, default=str, indent=2).encode("utf-8")
        st.download_button("Download correction report (JSON)", report_json, file_name="correction_report.json", mime="application/json", key="download_report_json")
    if isinstance(report, dict):
        for key, label, filename in [
            ("corrections","Download correction history CSV","correction_report.csv"),
            ("uncertain_errors","Download manual review CSV","manual_review.csv")]:
            if report.get(key):
                st.download_button(label, pd.DataFrame(report[key]).to_csv(index=False), filename, "text/csv", key="export_"+key)
    if isinstance(st.session_state.detect_result, dict) and st.session_state.detect_result.get("errors"):
        st.download_button("Download error detection CSV", pd.DataFrame(st.session_state.detect_result["errors"]).to_csv(index=False), "error_detection_report.csv", "text/csv", key="export_detect")
    st.markdown("### Quality comparison")
    quality = st.session_state.detect_result
    cleaning = st.session_state.clean_result or st.session_state.applied_clean_report
    if isinstance(cleaning, dict):
        a,b=st.columns(2)
        a.metric("Quality before", f"{cleaning['quality_before']:.2f}%")
        b.metric("Quality after", f"{cleaning['quality_after']:.2f}%")
    if quality is not None and cleaning is not None:
        st.markdown("<div class='subtle-note'>Before-and-after data returned by the connected backends:</div>", unsafe_allow_html=True)
        st.markdown("**Detection result**")
        show_backend_result(quality, "quality results")
        st.markdown("**Cleaning result**")
        show_backend_result(cleaning, "cleaning results")
    else:
        st.info("Before-and-after quality results are not yet available; this comparison is not inferred by the frontend.")
    st.markdown("### ML results")
    if st.session_state.ml_result is not None:
        result = {k:v for k,v in st.session_state.ml_result.items() if k != "_finalize"}
        show_backend_result(result, "ML results")
        payload = json.dumps(result, default=lambda x: x.to_dict(orient="records") if isinstance(x,pd.DataFrame) else str(x), indent=2).encode("utf-8")
        st.download_button("Download ML results JSON", payload, file_name="ml_results.json", mime="application/json", key="download_ml")
    else:
        st.info("No actual ML results have been returned.")


def render_workspace() -> None:
    install_theme(workspace=True)
    workspace_sidebar()
    page = st.session_state.workspace_page
    dispatch = {
        "Home": page_home,
        "Dataset Overview": page_overview,
        "Data Quality": page_quality,
        "Smart Cleaning": page_cleaning,
        "ML Optimization": page_ml,
        "Dataset Recommendations": page_recommendations,
        "Export Results": page_export,
    }
    dispatch.get(page, page_home)()


if st.session_state.route == "landing":
    render_landing()
elif st.session_state.route == "login":
    render_auth()
elif st.session_state.get("authenticated") and st.session_state.route == "workspace":
    render_workspace()
else:
    st.session_state.route = "login"
    render_auth()
