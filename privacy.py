"""DataRevive privacy helpers. UI-free. Keep raw frames local and session-scoped.

Detection suggests columns, not a guarantee of anonymity. Review the selection.
Use the two guarded calls below instead of calling external providers directly.
"""
import os
import re

import pandas as pd

__all__ = ["detect_sensitive_columns", "mask_sensitive_data", "infer_dataset_context",
           "is_external_access_allowed", "get_privacy_status", "mask_report",
           "get_dataset_context", "get_recommendations"]

_HEADERS = re.compile(
    r"\b(?:name|surname|firstname|lastname|fullname|username|address|email|e mail|"
    r"phone|mobile|telephone|contact|whatsapp|aadhaa?r|adhar|uidai|pan|passport|"
    r"usn|ssn|dob|date of birth|birth date|roll no|roll number|registration no|"
    r"account|bank acc|ifsc|iban|upi|card|cvv|password|passcode|pin|secret|token|"
    r"api key|salary|income|balance|id|identifier|ip address|patient number)\b"
)
_PATTERNS = re.compile(
    r"[\w.+-]+@[\w.-]+|\b[A-Z]{5}\d{4}[A-Z]\b|\b\d[A-Z]{2}\d{2}[A-Z]{2}\d{3}\b|"
    r"(?<!\d)(?:\d[ .()\-]?){10,19}(?!\d)|\b[A-Z]\d{7}\b", re.I)
_DOMAINS = {
    "Agriculture": {"crop", "rainfall", "soil", "yield", "fertilizer", "irrigation"},
    "Healthcare": {"glucose", "bmi", "insulin", "patient", "diagnosis", "blood", "diabetes"},
    "Education": {"cgpa", "marks", "usn", "attendance", "student", "semester", "grade"},
    "Telecommunications": {"tenure", "churn", "charges", "telecom", "contract"},
    "Banking": {"bank", "account", "transaction", "loan", "balance", "credit"},
    "Employment": {"employee", "salary", "department", "experience", "designation"},
    "Retail": {"order", "product", "price", "quantity", "discount", "sales"},
}


def _norm(label):
    text = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(label))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def detect_sensitive_columns(df):
    """Return suggested labels in source order. Scan all rows for common formats."""
    detected = []
    for i, col in enumerate(df.columns):
        header = _norm(col)
        if (_HEADERS.search(header) or _PATTERNS.search(str(col)) or
                df.iloc[:, i].astype("string").str.contains(_PATTERNS, na=False).any()):
            detected.append(col)
    return list(dict.fromkeys(detected))


def _selection(columns):
    if columns is None:
        return set()
    return {columns} if isinstance(columns, str) else set(columns)


def mask_sensitive_data(df, sensitive_columns):
    """Mask selected columns entirely. Preserve original frame, nulls and row index.
    Never use the masked preview as input to cleaning, ML, or integrity checks.
    """
    selected = _selection(sensitive_columns)
    if selected.difference(df.columns):
        raise ValueError("Unknown protected column. Review selection before displaying.")
    out = df.copy(deep=True)
    for i, col in enumerate(df.columns):
        if col in selected:
            series = df.iloc[:, i].astype("string")
            out.isetitem(i, series.where(series.isna(), "[MASKED]"))
    return out


def mask_report(entries, sensitive_columns):
    """Safe summary for long-form issue/correction logs. Never include free text or values."""
    sensitive = _selection(sensitive_columns)
    safe = []
    for entry in entries:
        label = entry.get("column")
        known = isinstance(label, str) and label not in sensitive and label != "ALL"
        status = entry.get("status")
        if status not in ("applied", "review_required", "rejected"):
            status = "flagged"
        safe.append({"item": len(safe)+1, "column": label if known else "[MASKED]",
                     "status": status})
    return safe


def infer_dataset_context(df, target_column=None):
    """Local, tentative metadata in the same format as understand_dataset()."""
    words = {term for col in df.columns for term in _norm(col).split()}
    scores = {domain: len(terms & words) for domain, terms in _DOMAINS.items()}
    top = max(scores.values())
    winners = [d for d, score in scores.items() if score == top]
    domain = winners[0] if top >= 2 and len(winners) == 1 else "Unknown"
    task = "Data cleaning"
    purpose = "Inspect data quality"
    if target_column is not None:
        task = "Unknown"
        purpose = "Assess the selected target"
        if target_column in df.columns and df.columns.is_unique:
            y = df[target_column].dropna()
            n = y.nunique()
            if n == 2:
                task = "Binary classification"
            elif n > 2 and pd.api.types.is_numeric_dtype(y):
                if pd.api.types.is_float_dtype(y) and (y % 1 != 0).any():
                    task = "Regression"
                elif n <= 20 and n * 2 <= len(y):
                    task = "Classification"
                elif n > 20:
                    task = "Regression"
            elif n > 2 and n < len(y):
                task = "Classification"
    rules = []
    for col in df.columns:
        label = _norm(col)
        if label in ("age", "rainfall", "quantity", "qty", "rainfall mm"):
            rules.append(f"Check whether {col} must be non-negative.")
        if label in ("percentage", "attendance percentage", "humidity percent"):
            rules.append(f"Verify that {col} uses a 0–100 scale before checking bounds.")
    return {"domain": domain, "purpose": purpose, "attributes": list(df.columns),
            "possible_task": task, "logical_rules": rules, "error": None}


def is_external_access_allowed(private_mode):
    """Fail closed. A caller must explicitly select Standard and enable the server flag."""
    return private_mode is False and os.getenv("DATAREVIVE_EXTERNAL", "0") == "1"


def get_privacy_status(private_mode, sensitive_columns):
    allowed = is_external_access_allowed(private_mode)
    return {"mode": "Standard" if private_mode is False else "Private",
            "external_access_allowed": allowed,
            "sensitive_column_count": len(_selection(sensitive_columns)),
            "gemini_allowed": allowed, "kaggle_allowed": allowed}


def get_dataset_context(df, target_column=None, *, private_mode=True, approved_metadata=None):
    """Only pass reviewed non-sensitive metadata. Never pass df to a remote module."""
    if is_external_access_allowed(private_mode) and approved_metadata:
        from ai_recommendation import understand_dataset
        return understand_dataset(approved_metadata)
    return infer_dataset_context(df, target_column)


def get_recommendations(approved_metadata, limitations, *, private_mode=True):
    if not is_external_access_allowed(private_mode) or not approved_metadata:
        return {"recommendations": [], "error": "External discovery disabled or metadata not approved."}
    from ai_recommendation import recommend_datasets
    return recommend_datasets(approved_metadata, limitations)
