"""
DataRevive AI — Data Integrity & Column Protection
Owner: Sindhu

Protects selected DataFrame columns by taking a SHA-256 snapshot before
cleaning and verifying the protected data before export.

Important:
- This module detects changes; it does not make pandas columns read-only.
- Keep the snapshot private and unchanged until verification is complete.
- Call validate_export() immediately before writing/exporting the cleaned data.
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List

import pandas as pd


class IntegrityError(Exception):
    """Raised when an integrity operation cannot be completed."""


def protect_columns(df: pd.DataFrame, protected_columns: Iterable[str]) -> List[str]:
    """Validate and return the requested protected column names."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")

    if isinstance(protected_columns, str):
        raise TypeError("protected_columns must be a collection of column names, not a string")

    columns = list(protected_columns)

    if not columns:
        raise ValueError("Select at least one column to protect")

    if len(columns) != len(set(columns)):
        raise ValueError("Duplicate protected columns are not allowed")

    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Columns not found: {missing}")

    return columns


def _series_hash(series: pd.Series) -> str:
    """Hash a Series' dtype, index, order, and values using SHA-256."""
    try:
        hashed_values = pd.util.hash_pandas_object(
            series, index=True, categorize=True
        ).to_numpy().tobytes()
    except (TypeError, ValueError) as exc:
        raise IntegrityError(
            f"Unable to fingerprint column {series.name!r}: {exc}"
        ) from exc

    payload = (
        str(series.dtype).encode("utf-8")
        + b"\0"
        + hashed_values
    )
    return hashlib.sha256(payload).hexdigest()


def _index_hash(index: pd.Index) -> str:
    """Hash the DataFrame index, including its order."""
    try:
        payload = pd.util.hash_pandas_object(index, index=False).to_numpy().tobytes()
    except (TypeError, ValueError) as exc:
        raise IntegrityError(f"Unable to fingerprint DataFrame index: {exc}") from exc
    return hashlib.sha256(payload).hexdigest()


def create_integrity_snapshot(
    df: pd.DataFrame, protected_columns: Iterable[str]
) -> Dict[str, Any]:
    """
    Capture fingerprints for protected columns and the row index.

    The returned dictionary is the baseline. Do not regenerate it after
    cleaning, or changes made during cleaning would become the new baseline.
    """
    columns = protect_columns(df, protected_columns)

    return {
        "version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protected_columns": columns.copy(),
        "row_count": len(df),
        "index_hash": _index_hash(df.index),
        "column_hashes": {
            column: _series_hash(df[column]) for column in columns
        },
        "column_dtypes": {
            column: str(df[column].dtype) for column in columns
        },
    }


def verify_integrity(
    original_snapshot: Dict[str, Any], cleaned_df: pd.DataFrame
) -> Dict[str, Any]:
    """Compare a DataFrame with its original protected-data snapshot."""
    if not isinstance(cleaned_df, pd.DataFrame):
        raise TypeError("cleaned_df must be a pandas DataFrame")

    required = {"protected_columns", "column_hashes", "column_dtypes",
                "row_count", "index_hash"}
    missing_snapshot_fields = required.difference(original_snapshot)
    if missing_snapshot_fields:
        raise IntegrityError(
            f"Snapshot is missing fields: {sorted(missing_snapshot_fields)}"
        )

    protected = list(original_snapshot["protected_columns"])
    changed_columns: List[str] = []
    missing_columns: List[str] = []

    for column in protected:
        if column not in cleaned_df.columns:
            missing_columns.append(column)
            continue

        current_hash = _series_hash(cleaned_df[column])
        original_hash = original_snapshot["column_hashes"][column]
        current_dtype = str(cleaned_df[column].dtype)
        original_dtype = original_snapshot["column_dtypes"][column]

        if current_hash != original_hash or current_dtype != original_dtype:
            changed_columns.append(column)

    row_count_changed = len(cleaned_df) != original_snapshot["row_count"]
    index_changed = _index_hash(cleaned_df.index) != original_snapshot["index_hash"]

    passed = not (
        changed_columns or missing_columns or row_count_changed or index_changed
    )

    return {
        "integrity_passed": passed,
        "protected_columns": protected,
        "changed_columns": changed_columns,
        "missing_columns": missing_columns,
        "row_count_changed": row_count_changed,
        "index_changed": index_changed,
    }


def detect_unauthorized_changes(
    original_snapshot: Dict[str, Any], cleaned_df: pd.DataFrame
) -> Dict[str, Any]:
    """Return a focused summary of changes to protected data."""
    result = verify_integrity(original_snapshot, cleaned_df)
    return {
        "unauthorized_changes_detected": not result["integrity_passed"],
        "changed_columns": result["changed_columns"],
        "missing_columns": result["missing_columns"],
        "row_count_changed": result["row_count_changed"],
        "index_changed": result["index_changed"],
    }


def validate_export(
    original_snapshot: Dict[str, Any], cleaned_df: pd.DataFrame
) -> Dict[str, Any]:
    """
    Return whether export is allowed.

    The calling application must enforce this result and must not export
    when export_allowed is False.
    """
    verification = verify_integrity(original_snapshot, cleaned_df)
    allowed = verification["integrity_passed"]
    return {
        "export_allowed": allowed,
        "message": (
            "Integrity verified. Export permitted."
            if allowed
            else "Integrity verification failed. Export blocked."
        ),
        "verification": verification,
    }


def generate_security_report(verification_result: Dict[str, Any]) -> Dict[str, Any]:
    """Create an audit report containing metadata, not dataset cell values."""
    passed = bool(verification_result.get("integrity_passed", False))
    return {
        "report_generated_at": datetime.now(timezone.utc).isoformat(),
        "module": "DataRevive AI — Data Integrity",
        "status": "PASSED" if passed else "FAILED",
        "protected_columns": list(verification_result.get("protected_columns", [])),
        "changed_columns": list(verification_result.get("changed_columns", [])),
        "missing_columns": list(verification_result.get("missing_columns", [])),
        "row_count_changed": bool(verification_result.get("row_count_changed", False)),
        "index_changed": bool(verification_result.get("index_changed", False)),
        "export_allowed": passed,
    }
