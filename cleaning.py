import pandas as pd
import numpy as np

from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline


def detect_errors(df, context=None):
    errors = []
    missing_count = 0
    duplicate_count = 0
    outlier_count = 0

    # Missing values
    for col in df.columns:
        for idx in df.index[df[col].isna()]:
            missing_count += 1
            errors.append({
                "row_id": idx,
                "column": col,
                "value": None,
                "error_type": "missing",
                "reason": "Missing value detected"
            })

    # Duplicate records
    for idx in df.index[df.duplicated()]:
        duplicate_count += 1
        errors.append({
            "row_id": idx,
            "column": "ALL",
            "value": None,
            "error_type": "duplicate",
            "reason": "Duplicate record detected"
        })

    # Outlier detection using IQR
    for col in df.select_dtypes(include=np.number).columns:
        values = df[col].dropna()

        if len(values) < 4:
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if iqr == 0:
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        mask = (df[col] < lower) | (df[col] > upper)

        for idx in df.index[mask]:
            outlier_count += 1
            errors.append({
                "row_id": idx,
                "column": col,
                "value": df.loc[idx, col],
                "error_type": "outlier",
                "reason": "Potential outlier detected using IQR"
            })

    return {
        "missing_count": missing_count,
        "duplicate_count": duplicate_count,
        "outlier_count": outlier_count,
        "corrupted_count": 0,
        "inconsistent_count": 0,
        "logical_error_count": 0,
        "quality_score": None,
        "errors": errors
    }

# Advanced error detection

_basic_detect_errors = detect_errors


def _normalize(name):
    return "".join(
        c for c in str(name).lower() if c.isalnum()
    )


def _numeric_columns(df):
    result = []

    for col in df.columns:
        s = df[col].dropna()

        if pd.api.types.is_bool_dtype(df[col]):
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            result.append(col)
        elif len(s):
            converted = pd.to_numeric(s, errors="coerce")
            if converted.notna().mean() >= 0.8:
                result.append(col)

    return result


def detect_errors(df, context=None):
    report = _basic_detect_errors(df)
    errors = report["errors"]

    def add_error(idx, col, value, kind, reason):
        errors.append({
            "row_id": idx,
            "column": col,
            "value": value,
            "error_type": kind,
            "reason": reason
        })

    columns = {
        _normalize(c): c for c in df.columns
    }

    # Detect corrupted numerical values
    for col in _numeric_columns(df):
        converted = pd.to_numeric(
            df[col], errors="coerce"
        )

        mask = df[col].notna() & (
            converted.isna() |
            converted.isin([np.inf, -np.inf])
        )

        for idx in df.index[mask]:
            add_error(
                idx, col, df.at[idx, col],
                "corrupted",
                "Invalid numerical value"
            )

    # Detect inconsistent text and blank strings
    for col in df.columns:
        groups = {}

        for idx, value in df[col].items():
            if not isinstance(value, str):
                continue

            if not value.strip():
                add_error(
                    idx, col, value,
                    "missing",
                    "Blank value"
                )
                continue

            if value != value.strip():
                add_error(
                    idx, col, value,
                    "inconsistent",
                    "Extra whitespace"
                )

            key = value.strip().casefold()
            groups.setdefault(key, []).append(
                (idx, value)
            )

        for items in groups.values():
            variants = {v.strip() for _, v in items}

            if len(variants) > 1:
                for idx, value in items:
                    add_error(
                        idx, col, value,
                        "inconsistent",
                        "Inconsistent text capitalization"
                    )

    # Age and percentage validation
    for key, col in columns.items():
        values = pd.to_numeric(
            df[col], errors="coerce"
        )

        if key in ["age", "patientage", "studentage"]:
            mask = (values < 0) | (values > 120)

            for idx in df.index[mask]:
                add_error(
                    idx, col, df.at[idx, col],
                    "logical",
                    "Age outside expected range"
                )

        if key in [
            "percentage", "attendancepercentage",
            "discountpercentage", "markspercentage"
        ]:
            mask = (values < 0) | (values > 100)

            for idx in df.index[mask]:
                add_error(
                    idx, col, df.at[idx, col],
                    "logical",
                    "Percentage outside 0 to 100"
                )

    # Quantity x Unit Price = Total
    qty = columns.get("quantity", columns.get("qty"))
    price = columns.get(
        "unitprice", columns.get("price")
    )
    total = columns.get(
        "total", columns.get("totalamount")
    )

    if all(c is not None for c in [qty, price, total]):
        q = pd.to_numeric(df[qty], errors="coerce")
        p = pd.to_numeric(df[price], errors="coerce")
        t = pd.to_numeric(df[total], errors="coerce")

        expected = q * p

        valid = (
            q.notna() & p.notna() & t.notna()
        )

        mask = valid & ~np.isclose(
            expected, t, rtol=0.00001, atol=0.01
        )

        for idx in df.index[mask]:
            add_error(
                idx, total, df.at[idx, total],
                "logical",
                f"Expected quantity x price = {expected.loc[idx]}"
            )

    # Date relationship validation
    start = columns.get("startdate")
    end = columns.get("enddate")

    if start is not None and end is not None:
        s = pd.to_datetime(
            df[start], errors="coerce", utc=True
        )
        e = pd.to_datetime(
            df[end], errors="coerce", utc=True
        )

        for idx in df.index[e < s]:
            add_error(
                idx, end, df.at[idx, end],
                "logical",
                "End date occurs before start date"
            )

    # Contradictory identity records
    identity_pairs = [
        ("studentid", "studentname"),
        ("employeeid", "employeename"),
        ("customerid", "customername"),
        ("patientid", "patientname")
    ]

    for id_key, name_key in identity_pairs:
        id_col = columns.get(id_key)
        name_col = columns.get(
            name_key, columns.get("name")
        )

        if id_col is None or name_col is None:
            continue

        for _, group in df.groupby(id_col):
            names = (
                group[name_col].dropna()
                .astype(str).str.strip().str.lower()
            )

            if names.nunique() > 1:
                for idx in group.index:
                    add_error(
                        idx, name_col,
                        df.at[idx, name_col],
                        "logical",
                        "Conflicting names for the same ID"
                    )

    # Remove repeated reports of the same issue
    unique = {}

    for error in errors:
        key = (
            error["row_id"],
            error["column"],
            error["error_type"]
        )
        unique.setdefault(key, error)

    errors = list(unique.values())
    report["errors"] = errors

    for kind in [
        "missing", "duplicate", "outlier",
        "corrupted", "inconsistent", "logical"
    ]:
        key = (
            "logical_error_count"
            if kind == "logical"
            else kind + "_count"
        )

        report[key] = sum(
            e["error_type"] == kind
            for e in errors
        )

    report["quality_score"] = _quality(df, errors)

    return report


def _quality(df, errors):
    rows = len(df)
    cells = df.size

    if rows == 0 or cells == 0:
        return 0.0

    def count(kinds):
        return len({
            (e["row_id"], e["column"])
            for e in errors
            if e["error_type"] in kinds
        })

    completeness = 100 * (
        1 - min(count(["missing"]) / cells, 1)
    )

    uniqueness = 100 * (
        1 - min(count(["duplicate"]) / rows, 1)
    )

    consistency = 100 * (
        1 - min(count(["inconsistent"]) / cells, 1)
    )

    validity = 100 * (
        1 - min(
            count(["corrupted", "logical"]) / cells,
            1
        )
    )

    return round(
        (completeness + uniqueness +
         consistency + validity) / 4,
        2
    )


def calculate_quality_score(df, context=None):
    return detect_errors(
        df, context
    )["quality_score"]


# Data cleaning and recovery engine

def _is_missing(value):
    return pd.isna(value) or (
        isinstance(value, str) and not value.strip()
    )


def _safe_value(value):
    if _is_missing(value):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


def _invalid_range_mask(col, values):
    name = _normalize(col)
    if name in ("age", "patientage", "studentage"):
        return (values < 0) | (values > 120)
    if name in ("percentage", "attendancepercentage", "discountpercentage", "markspercentage"):
        return (values < 0) | (values > 100)
    return pd.Series(False, index=values.index)


def clean_dataset(df, strategy="median",
                  target_column=None, context=None):

    strategy = strategy.lower()

    if strategy not in ["mean", "median", "knn"]:
        raise ValueError("Invalid cleaning strategy")

    original = df.copy(deep=True)
    cleaned = df.copy(deep=True)

    before = detect_errors(original, context)

    corrections = []
    uncertain_errors = []

    def log_change(idx, col, old, new, reason,
                   status="applied"):

        corrections.append({
            "row_id": idx,
            "column": col,
            "original_value": _safe_value(old),
            "corrected_value": _safe_value(new),
            "reason": reason,
            "status": status
        })

    # Remove exact duplicate records
    duplicate_mask = cleaned.duplicated()

    for idx in cleaned.index[duplicate_mask]:
        log_change(
            idx, "ALL", "Duplicate record",
            None, "Removed exact duplicate row"
        )

    cleaned = cleaned.loc[~duplicate_mask].copy()

    # Identify numerical columns
    numeric_cols = [
        c for c in _numeric_columns(cleaned)
        if c != target_column
        and not _normalize(c).endswith("id")
    ]

    # Standardize numerical values
    for col in numeric_cols:

        old_values = cleaned[col].copy()

        converted = pd.to_numeric(
            cleaned[col], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        cleaned[col] = converted.astype(float)

        for idx in cleaned.index:
            old = old_values.loc[idx]
            new = cleaned.at[idx, col]

            if not _is_missing(old) and pd.isna(new):
                log_change(
                    idx, col, old, None,
                    "Invalid numeric value marked for recovery"
                )

    # Standardize text and whitespace
    for col in cleaned.columns:

        if col == target_column or col in numeric_cols:
            continue

        if _normalize(col).endswith("id"):
            continue

        cleaned[col] = cleaned[col].astype(object)

        for idx, value in cleaned[col].items():

            if not isinstance(value, str):
                continue

            new = value.strip()

            if not new:
                new = np.nan

            if _is_missing(new) or new != value:
                cleaned.at[idx, col] = new

                log_change(
                    idx, col, value, new,
                    "Removed unnecessary whitespace"
                )

    # Exclude known range violations before estimating replacements.
    invalid_originals = {}
    for col in numeric_cols:
        mask = _invalid_range_mask(col, cleaned[col])
        # No valid donor: retain the original for manual review.
        if not cleaned.loc[~mask, col].notna().any():
            continue
        for idx in cleaned.index[mask]:
            invalid_originals[(idx, col)] = cleaned.at[idx, col]
        cleaned.loc[mask, col] = np.nan

    # Numeric missing value recovery
    usable_numeric = [
        c for c in numeric_cols
        if cleaned[c].notna().any()
    ]

    if strategy == "knn" and usable_numeric:

        old_numeric = cleaned[usable_numeric].copy()

        # Scale columns for fair distance calculation
        center = old_numeric.mean()
        scale = old_numeric.std(ddof=0).replace(0, 1)

        scaled = (old_numeric - center) / scale

        imputer = KNNImputer(
            n_neighbors=min(5, max(1, len(cleaned)))
        )

        recovered = pd.DataFrame(
            imputer.fit_transform(scaled),
            index=cleaned.index,
            columns=usable_numeric
        )

        recovered = recovered * scale + center

        for col in usable_numeric:
            for idx in cleaned.index[
                old_numeric[col].isna()
            ]:

                new = recovered.at[idx, col]

                cleaned.at[idx, col] = new

                log_change(
                    idx, col, invalid_originals.get((idx, col)), new,
                    "Invalid range; estimated using KNN imputation" if (idx, col) in invalid_originals else "Estimated using KNN imputation"
                )

    else:

        for col in usable_numeric:

            fill = (
                cleaned[col].mean()
                if strategy == "mean"
                else cleaned[col].median()
            )

            for idx in cleaned.index[
                cleaned[col].isna()
            ]:

                cleaned.at[idx, col] = fill

                log_change(
                    idx, col, invalid_originals.get((idx, col)), fill,
                    f"Invalid range; estimated using {strategy} imputation" if (idx, col) in invalid_originals else f"Estimated using {strategy} imputation"
                )

    # Categorical missing value recovery
    for col in cleaned.columns:

        if col == target_column or col in numeric_cols:
            continue

        if _normalize(col).endswith("id"):
            continue

        if pd.api.types.is_numeric_dtype(cleaned[col]):
            continue

        modes = cleaned[col].dropna().mode()

        if modes.empty:
            continue

        fill = modes.iloc[0]

        for idx in cleaned.index[
            cleaned[col].isna()
        ]:

            cleaned.at[idx, col] = fill

            log_change(
                idx, col, None, fill,
                "Estimated using most frequent value"
            )

    # Recheck remaining issues
    after = detect_errors(cleaned, context)

    for error in after["errors"]:

        idx = error["row_id"]
        col = error["column"]

        reason = error["reason"]

        if col == target_column:
            reason += "; target column protected"

        suggested = None

        # Suggest mathematical correction
        prefix = "Expected quantity x price = "

        if reason.startswith(prefix):
            try:
                suggested = float(
                    error["reason"].split(" = ")[-1]
                )
            except ValueError:
                pass

        review = {
            "row_id": idx,
            "column": col,
            "original_value": _safe_value(
                error["value"]
            ),
            "corrected_value": suggested,
            "reason": reason,
            "status": "review_required"
        }

        uncertain_errors.append(review)

    return {
        "cleaned_df": cleaned,
        "quality_before": before["quality_score"],
        "quality_after": after["quality_score"],
        "corrections": corrections,
        "uncertain_errors": uncertain_errors,
        "strategy": strategy,
        "errors_before": before,
        "errors_after": after
    }


# Reusable ML preprocessing for Member 3

def build_preprocessor(X_train, strategy="median"):

    from sklearn.preprocessing import StandardScaler

    if strategy not in ["mean", "median", "knn"]:
        raise ValueError("Invalid cleaning strategy")

    numeric_cols = list(
        X_train.select_dtypes(
            include=np.number
        ).columns
    )

    categorical_cols = [
        c for c in X_train.columns
        if c not in numeric_cols
    ]

    if strategy == "knn":

        numeric_pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("imputer", KNNImputer(
                n_neighbors=5,
                keep_empty_features=True
            ))
        ])

    else:

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy=strategy,
                keep_empty_features=True
            )),
            ("scale", StandardScaler())
        ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent",
            keep_empty_features=True
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline,
         categorical_cols)
    ])


def profile_dataset(df):

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "data_types": {
            str(c): str(df[c].dtype)
            for c in df.columns
        },
        "missing_values": {
            str(c): int(df[c].isna().sum())
            for c in df.columns
        },
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": _numeric_columns(df)
    }


# Additional profiling and date validation

_previous_profile = profile_dataset


def profile_dataset(df):

    result = _previous_profile(df)

    result["unique_values"] = {
        str(c): int(df[c].nunique())
        for c in df.columns
    }

    result["numeric_statistics"] = {}

    for col in _numeric_columns(df):

        values = pd.to_numeric(
            df[col], errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)

        values = values.dropna()

        if values.empty:
            continue

        result["numeric_statistics"][str(col)] = {
            "mean": float(values.mean()),
            "median": float(values.median()),
            "min": float(values.min()),
            "max": float(values.max()),
            "std": float(values.std(ddof=0))
        }

    return result


_previous_detect = detect_errors


def detect_errors(df, context=None):

    report = _previous_detect(df, context)

    errors = report["errors"]

    for col in df.columns:

        name = _normalize(col)

        if not (
            name.endswith("date")
            or name in ["dob", "timestamp"]
        ):
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            continue

        parsed = pd.to_datetime(
            df[col],
            errors="coerce",
            format="mixed",
            utc=True
        )

        mask = (
            df[col].notna()
            & parsed.isna()
            & df[col].astype(str).str.strip().ne("")
        )

        for idx in df.index[mask]:

            errors.append({
                "row_id": idx,
                "column": col,
                "value": df.at[idx, col],
                "error_type": "corrupted",
                "reason": "Invalid date format"
            })

    unique = {}

    for error in errors:

        key = (
            error["row_id"],
            error["column"],
            error["error_type"]
        )

        unique.setdefault(key, error)

    report["errors"] = list(unique.values())

    report["corrupted_count"] = sum(
        e["error_type"] == "corrupted"
        for e in report["errors"]
    )

    report["quality_score"] = _quality(
        df, report["errors"]
    )

    return report


from sklearn.preprocessing import FunctionTransformer
from sklearn.preprocessing import StandardScaler


def _prepare_numeric(X):

    frame = pd.DataFrame(X).copy()

    for col in frame.columns:

        frame[col] = pd.to_numeric(
            frame[col], errors="coerce"
        )

    frame = frame.replace([np.inf, -np.inf], np.nan).astype(float)
    for col in frame.columns:
        frame.loc[_invalid_range_mask(col, frame[col]), col] = np.nan
    return frame


def _prepare_categorical(X):

    frame = pd.DataFrame(X).copy()

    for col in frame.columns:

        frame[col] = frame[col].map(
            lambda v: np.nan
            if _is_missing(v)
            else str(v).strip()
        ).astype(object)

    return frame


def build_preprocessor(X_train, strategy="median"):

    if strategy not in ["mean", "median", "knn"]:
        raise ValueError("Invalid cleaning strategy")

    numeric_cols = _numeric_columns(X_train)

    categorical_cols = [
        c for c in X_train.columns
        if c not in numeric_cols
    ]

    numeric_steps = [
        ("sanitize", FunctionTransformer(
            _prepare_numeric, validate=False
        ))
    ]

    if strategy == "knn":

        numeric_steps.extend([
            ("scale", StandardScaler()),
            ("imputer", KNNImputer(
                n_neighbors=5,
                keep_empty_features=True
            ))
        ])

    else:

        numeric_steps.extend([
            ("imputer", SimpleImputer(
                strategy=strategy,
                keep_empty_features=True
            )),
            ("scale", StandardScaler())
        ])

    categorical_pipeline = Pipeline([
        ("sanitize", FunctionTransformer(
            _prepare_categorical, validate=False
        )),
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="__MISSING__"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps),
         numeric_cols),
        ("categorical", categorical_pipeline,
         categorical_cols)
    ])


# Gemini context-aware logical rule verification

import re


def _verify_context_rules(df, context):

    errors = []

    if not isinstance(context, dict):
        return errors

    if context.get("error"):
        return errors

    rules = context.get("logical_rules", [])

    if not isinstance(rules, list):
        return errors

    for rule in rules[:6]:

        if not isinstance(rule, str):
            continue

        rule = rule.strip().rstrip(".")

        for col in df.columns:

            pattern = (
                r"^" + re.escape(str(col))
                + r"\s+(?:must|should)\s+be\s+(.+)$"
            )

            match = re.fullmatch(
                pattern, rule, re.IGNORECASE
            )

            if not match:
                continue

            condition = match.group(1).lower().strip()

            values = pd.to_numeric(
                df[col], errors="coerce"
            )

            finite = values.notna() & np.isfinite(values)

            if condition in [
                "a positive integer",
                "positive integer"
            ]:

                invalid = (
                    ~finite
                    | (values <= 0)
                    | (values % 1 != 0)
                )

            elif condition in [
                "a positive numerical value",
                "a positive number",
                "positive",
                "a positive numeric value"
            ]:

                invalid = ~finite | (values <= 0)

            elif condition in [
                "non-negative",
                "a non-negative number"
            ]:

                invalid = ~finite | (values < 0)

            elif condition in [
                "either 0 or 1",
                "0 or 1"
            ]:

                invalid = ~values.isin([0, 1])

            else:

                bounds = re.fullmatch(
                    r"between\s+(-?\d+(?:\.\d+)?)"
                    r"\s+and\s+(-?\d+(?:\.\d+)?)",
                    condition
                )

                if not bounds:
                    continue

                low, high = map(float, bounds.groups())

                if low > high:
                    continue

                invalid = (
                    ~finite
                    | (values < low)
                    | (values > high)
                )

            invalid = invalid & df[col].notna()

            for idx in df.index[invalid]:

                errors.append({
                    "row_id": idx,
                    "column": col,
                    "value": df.at[idx, col],
                    "error_type": "logical",
                    "reason": (
                        "Suggested Gemini rule violation "
                        "(requires review): " + rule
                    )
                })

    return errors


_detect_without_context_rules = detect_errors


def detect_errors(df, context=None):

    report = _detect_without_context_rules(
        df, context
    )

    errors = report["errors"] + _verify_context_rules(
        df, context
    )

    unique = {}

    for error in errors:

        key = (
            error["row_id"],
            error["column"],
            error["error_type"]
        )

        unique.setdefault(key, error)

    report["errors"] = list(unique.values())

    report["logical_error_count"] = sum(
        e["error_type"] == "logical"
        for e in report["errors"]
    )

    report["quality_score"] = _quality(df, report["errors"])
    outliers = {(e["row_id"], e["column"]) for e in report["errors"] if e["error_type"] == "outlier"}
    report["statistical_conformity"] = round(100 * (1 - len(outliers) / df.size), 2) if df.size else None
    return report




def outlier_suggestions(df, protected_columns=(), context=None):
    report = detect_errors(df, context)
    errors = report['errors']
    excluded = {(e['row_id'], e['column']) for e in errors if e['error_type'] in ('outlier','logical','corrupted')}
    suggestions = []
    for col in df.columns:
        if col in protected_columns or _normalize(col).endswith('id'):
            continue
        candidates = [e for e in errors if e['column'] == col and e['error_type'] == 'outlier']
        if not candidates:
            continue
        values = pd.to_numeric(df[col], errors='coerce').replace([np.inf,-np.inf],np.nan)
        donors = values.loc[[i for i in df.index if (i,col) not in excluded]].dropna()
        if donors.empty:
            continue
        replacement = float(donors.median())
        for e in candidates:
            suggestions.append(dict(row_id=e['row_id'], column=col, original_value=_safe_value(e['value']), corrected_value=replacement, reason='Estimated median of non-flagged values', status='review_required'))
    return suggestions


def apply_outlier_review(result, selected, protected_columns=(), context=None):
    frame = result['cleaned_df'].copy(deep=True)
    allowed = {(e['row_id'],e['column']):e for e in outlier_suggestions(frame, protected_columns, context)}
    changes = []
    for key in selected:
        if key not in allowed:
            raise ValueError('Suggestion is stale or protected')
        e = allowed[key]
        frame[e['column']] = frame[e['column']].astype(float)
        frame.at[e['row_id'],e['column']] = e['corrected_value']
        changes.append(dict(e,status='applied'))
    after = detect_errors(frame, context)
    review = [dict(row_id=e['row_id'],column=e['column'],original_value=_safe_value(e['value']),corrected_value=None,reason=e['reason'],status='review_required') for e in after['errors']]
    return dict(result,cleaned_df=frame,quality_after=after['quality_score'],errors_after=after,corrections=result['corrections']+changes,uncertain_errors=review)
