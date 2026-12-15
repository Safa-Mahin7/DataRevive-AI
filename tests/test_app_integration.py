"""Offline Streamlit interaction tests; no real accounts or external AI calls."""
from pathlib import Path
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest
import auth

ROOT=Path(__file__).resolve().parents[1]

def app(monkeypatch, signed_in=False):
    monkeypatch.setenv("DATAREVIVE_EXTERNAL","0")
    monkeypatch.setattr(auth,"is_authenticated",lambda: bool(st.session_state.get("authenticated")))
    monkeypatch.setattr(auth,"google_login_url",lambda:"http://localhost:8765/start")
    monkeypatch.setattr(auth,"auth_browser_ready",lambda:True)
    at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30)
    if signed_in:
        at.session_state["authenticated"]=True
        at.session_state["user_id"]="test-user"
        at.session_state["user_email"]="test@example.invalid"
    return at

def check(at):
    assert not at.exception, [x.message for x in at.exception]

def test_public_landing_and_gate(monkeypatch):
    at=app(monkeypatch).run()
    check(at)
    assert any(b.label=="Upload CSV" for b in at.button)
    at.button(key="landing_upload_auth").click().run()
    check(at)
    assert any(b.label=="Log in →" for b in at.button)
    at.session_state["route"]="workspace"
    at.run()
    check(at)
    assert not any(b.key=="side_Home" for b in at.button)

def test_workspace_cleaning_and_navigation(monkeypatch):
    at=app(monkeypatch,True).run()
    check(at)
    at.button(key="workspace_sample").click().run()
    check(at)
    assert isinstance(at.session_state["original_df"],pd.DataFrame)
    at.button(key="side_Data Quality").click().run()
    check(at)
    at.button(key="run_detection").click().run()
    check(at)
    assert at.session_state["detect_result"]["errors"]
    at.button(key="side_Smart Cleaning").click().run()
    check(at)
    at.button(key="apply_cleaning").click().run()
    check(at)
    assert at.session_state["ml_cleaning_strategy"]=="median"
    assert isinstance(at.session_state["cleaned_df"],pd.DataFrame)
    at.button(key="return_ml").click().run()
    check(at)
    assert at.session_state["main_navigation"]=="ML Optimization"
    assert any(s.label=="Target column (what to predict)" for s in at.selectbox)
    at.button(key="side_Home").click().run()
    check(at)
    at.button(key="workspace_sample").click().run()
    check(at)
    assert "ml_cleaning_strategy" not in at.session_state
    assert at.session_state["cleaned_df"] is None
    at.button(key="logout").click().run()
    check(at)
    assert "authenticated" not in at.session_state
    assert at.session_state["original_df"] is None

def test_ml_training_validation_and_export(monkeypatch):
    at=app(monkeypatch,True).run()
    check(at)
    df=pd.read_csv(ROOT/"ml_test_dataset.csv")
    at.session_state["original_df"]=df.copy()
    at.session_state["current_df"]=df.copy()
    at.session_state["dataset_name"]="ml_test_dataset.csv"
    at.session_state["ml_cleaning_strategy"]="median"
    at.session_state["navigation_request"]="ML Optimization"
    at.run()
    check(at)
    next(s for s in at.selectbox if s.label=="Target column (what to predict)").select("target").run()
    check(at)
    next(b for b in at.button if b.label=="1. Train model").click().run()
    check(at)
    assert at.session_state["ml_trained"]["target"]=="target"
    next(b for b in at.button if b.label=="2. Validate trained model").click().run()
    check(at)
    result=at.session_state["ml_result"]
    assert result["reports"]["validation"]["accuracy"]>=0
    assert result["strategy_results"]==[]
    assert result["test_accuracy"] is None
    if result["status"]=="satisfied":
        next(b for b in at.button if b.label=="Finalize and evaluate unseen test data").click().run()
        check(at)
        assert at.session_state["ml_result"]["test_accuracy"] is not None
        assert next(b for b in at.button if b.label=="1. Train model").disabled
    at.button(key="side_Export Results").click().run()
    check(at)
    at.button(key="side_Dataset Recommendations").click().run()
    check(at)
    at.button(key="find_recommendations").click().run()
    check(at)
    assert at.session_state["recommendation_result"]["error"]=="External discovery disabled."

def test_auth_forms_connect_to_tested_backend(monkeypatch):
    at=app(monkeypatch)
    calls=[]
    def login(email,password):
        calls.append(("login",email))
        st.session_state.clear()
        st.session_state.update(authenticated=True,user_id="test-user",user_email=email)
        return {"success":True,"message":"ok"}
    monkeypatch.setattr(auth,"login_user",login)
    monkeypatch.setattr(auth,"register_user",lambda email,password: calls.append(("register",email)) or {"success":True,"message":"sent"})
    monkeypatch.setattr(auth,"verify_email",lambda email,code: login(email,code))
    monkeypatch.setattr(auth,"reset_password",lambda email: calls.append(("reset",email)) or {"success":True,"message":"sent"})
    monkeypatch.setattr(auth,"complete_password_reset",lambda email,code,password: calls.append(("complete_reset",email)) or {"success":True,"message":"updated"})
    at.run()
    at.button(key="header_demo").click().run()
    check(at)
    at.button(key="switch_signup").click().run()
    check(at)
    at.text_input(key="auth_email").set_value("test@example.invalid")
    at.text_input(key="auth_password").set_value("TestPass123")
    next(i for i in at.text_input if i.label=="Confirm password").set_value("TestPass123")
    next(b for b in at.button if b.label=="Create account →").click().run()
    check(at)
    assert calls[-1][0]=="register"
    at.button(key="switch_verify").click().run()
    check(at)
    next(i for i in at.text_input if i.label=="Email address").set_value("test@example.invalid")
    next(i for i in at.text_input if i.label=="Verification code").set_value("123456")
    next(b for b in at.button if b.label=="Verify and sign in →").click().run()
    check(at)
    assert at.session_state["authenticated"]
    at.button(key="logout").click().run()
    at.button(key="header_demo").click().run()
    at.button(key="forgot").click().run()
    check(at)
    at.text_input(key="reset_email").set_value("test@example.invalid")
    next(b for b in at.button if b.label=="Send recovery code →").click().run()
    check(at)
    assert calls[-1][0]=="reset"
    for label,value in [("Registered email address","test@example.invalid"),("Recovery code","123456"),("New password","NewPass123"),("Confirm new password","NewPass123")]:
        next(i for i in at.text_input if i.label==label).set_value(value)
    next(b for b in at.button if b.label=="Update password →").click().run()
    check(at)
    assert calls[-1][0]=="complete_reset"
    at.button(key="reset_back").click().run()
    at.text_input(key="auth_email").set_value("test@example.invalid")
    at.text_input(key="auth_password").set_value("NewPass123")
    next(b for b in at.button if b.label=="Log in →").click().run()
    check(at)
    assert at.session_state["authenticated"]

def test_ml_to_cleaning_preserves_target(monkeypatch):
    at=app(monkeypatch,True).run()
    df=pd.read_csv(ROOT/"ml_test_dataset.csv")
    at.session_state["original_df"]=df.copy()
    at.session_state["current_df"]=df.copy()
    at.session_state["navigation_request"]="ML Optimization"
    at.run()
    next(s for s in at.selectbox if s.label=="Target column (what to predict)").select("target").run()
    at.button(key="ml_clean_pre").click().run()
    check(at)
    assert at.selectbox(key="clean_target").value=="target"
    at.selectbox(key="clean_strategy").select("mean").run()
    at.button(key="apply_cleaning").click().run()
    check(at)
    at.button(key="return_ml").click().run()
    check(at)
    assert next(s for s in at.selectbox if s.label=="Target column (what to predict)").value=="target"
    assert at.session_state["ml_cleaning_strategy"]=="mean"
    pd.testing.assert_frame_equal(at.session_state["original_df"],df)
