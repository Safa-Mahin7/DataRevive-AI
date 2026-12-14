import pandas as pd
import numpy as np
import pytest

from cleaning import (
    detect_errors,
    clean_dataset,
    calculate_quality_score,
    build_preprocessor,
    profile_dataset
)


def sample_data():

    return pd.DataFrame({
        "Age": [20, 22, None, 24, 26, 20],
        "Salary": [
            "10000", "12000", "ERROR",
            "14000", "16000", "10000"
        ],
        "City": [
            "Delhi", "Mumbai ", None,
            "Pune", "Delhi", "Delhi"
        ],
        "Target": [0, 1, 0, 1, 1, 0]
    })


def test_detection():

    df = sample_data()
    result = detect_errors(df)

    assert result["missing_count"] == 2
    assert result["duplicate_count"] == 1
    assert result["corrupted_count"] == 1


@pytest.mark.parametrize(
    "strategy", ["mean", "median", "knn"]
)
def test_recovery(strategy):

    df = sample_data()
    original = df.copy(deep=True)

    result = clean_dataset(
        df, strategy, target_column="Target"
    )

    cleaned = result["cleaned_df"]

    assert len(cleaned) == 5
    assert cleaned["Age"].isna().sum() == 0
    assert cleaned["Salary"].isna().sum() == 0
    assert cleaned["City"].isna().sum() == 0

    assert result["quality_after"] > result["quality_before"]
    assert len(result["corrections"]) > 0

    pd.testing.assert_frame_equal(df, original)

    assert cleaned["Target"].equals(
        original.loc[cleaned.index, "Target"]
    )


def test_logical_errors():

    df = pd.DataFrame({
        "Age": [20, -5, 30],
        "Quantity": [2, 3, 4],
        "Price": [100, 100, 100],
        "Total": [200, 999, 400],
        "Percentage": [80, 150, 90]
    })

    report = detect_errors(df)

    assert report["logical_error_count"] == 3


def test_uncertain_corrections():

    df = pd.DataFrame({
        "Quantity": [2, 3],
        "Price": [100, 100],
        "Total": [999, 300]
    })

    result = clean_dataset(df)

    reviews = result["uncertain_errors"]

    assert any(
        r["corrected_value"] == 200
        and r["status"] == "review_required"
        for r in reviews
    )

    assert result["cleaned_df"].loc[0, "Total"] == 999


def test_target_protection():

    df = pd.DataFrame({
        "Age": [20, None, 30],
        "Target": [0, None, 1]
    })

    result = clean_dataset(
        df, target_column="Target"
    )

    assert result["cleaned_df"]["Target"].isna().sum() == 1


def test_quality_score():

    df = pd.DataFrame({
        "Age": [20, 21, 22],
        "City": ["Delhi", "Pune", "Mumbai"]
    })

    assert calculate_quality_score(df) == 100


@pytest.mark.parametrize(
    "strategy", ["mean", "median", "knn"]
)
def test_ml_preprocessor(strategy):

    X_train = pd.DataFrame({
        "Age": [20, 22, np.nan, 25],
        "City": ["Delhi", "Pune", "Delhi", "Pune"]
    })

    X_test = pd.DataFrame({
        "Age": [np.nan, 30],
        "City": ["Mumbai", "Delhi"]
    })

    preprocessor = build_preprocessor(
        X_train, strategy
    )

    train = preprocessor.fit_transform(X_train)
    test = preprocessor.transform(X_test)

    assert train.shape[0] == 4
    assert test.shape[0] == 2
    assert train.shape[1] == test.shape[1]


def test_profile():

    result = profile_dataset(sample_data())

    assert result["rows"] == 6
    assert result["columns"] == 4


def test_empty_dataset():

    df = pd.DataFrame()

    assert calculate_quality_score(df) == 0


def test_invalid_dates():

    df = pd.DataFrame({
        "StartDate": [
            "2026-01-01",
            "invalid-date",
            "2026-03-01"
        ],
        "EndDate": [
            "2026-02-01",
            "2026-04-01",
            "2026-02-01"
        ]
    })

    report = detect_errors(df)

    assert report["corrupted_count"] >= 1
    assert report["logical_error_count"] >= 1


def test_complete_profile():

    df = pd.DataFrame({
        "Revenue": [100, 200, 300]
    })

    result = profile_dataset(df)

    assert result["unique_values"]["Revenue"] == 3

    assert result["numeric_statistics"][
        "Revenue"
    ]["mean"] == 200


@pytest.mark.parametrize(
    "strategy", ["mean", "median", "knn"]
)
def test_corrupted_ml_input(strategy):

    X_train = pd.DataFrame({
        "Revenue": [
            "100", "200", "300",
            "400", "INVALID"
        ],
        "Category": [
            "Retail", None, "Wholesale",
            "Retail", "Wholesale"
        ]
    })

    X_test = pd.DataFrame({
        "Revenue": ["ERROR", "600"],
        "Category": ["NewCategory", None]
    })

    transformer = build_preprocessor(
        X_train, strategy
    )

    train = transformer.fit_transform(X_train)
    test = transformer.transform(X_test)

    if hasattr(test, "toarray"):
        test = test.toarray()

    assert train.shape[1] == test.shape[1]
    assert np.isfinite(test).all()


def test_integration_contract():

    df = sample_data()

    report = detect_errors(df)

    required_detection = {
        "missing_count",
        "duplicate_count",
        "outlier_count",
        "corrupted_count",
        "inconsistent_count",
        "logical_error_count",
        "quality_score",
        "errors"
    }

    assert required_detection.issubset(report)

    result = clean_dataset(
        df, target_column="Target"
    )

    required_cleaning = {
        "cleaned_df",
        "quality_before",
        "quality_after",
        "corrections",
        "uncertain_errors",
        "strategy"
    }

    assert required_cleaning.issubset(result)


def test_gemini_context():

    df = pd.DataFrame({
        "Age": [25, -5, 30.5, 40],
        "BMI": [22.5, 0, -3, 28],
        "Outcome": [0, 1, 2, 1]
    })

    context = {
        "domain": "Healthcare",
        "purpose": "Diabetes Prediction",
        "attributes": ["Age", "BMI", "Outcome"],
        "possible_task": "Binary Classification",
        "logical_rules": [
            "Age must be a positive integer",
            "BMI must be a positive numerical value",
            "Outcome must be either 0 or 1"
        ],
        "error": None
    }

    report = detect_errors(df, context)

    violations = {
        (e["row_id"], e["column"])
        for e in report["errors"]
        if e["error_type"] == "logical"
    }

    assert (1, "Age") in violations
    assert (2, "Age") in violations
    assert (1, "BMI") in violations
    assert (2, "BMI") in violations
    assert (2, "Outcome") in violations

    result = clean_dataset(
        df,
        target_column="Outcome",
        context=context
    )

    assert result["cleaned_df"]["Outcome"].equals(
        df["Outcome"]
    )


def test_unsupported_gemini_rules():

    df = pd.DataFrame({
        "Revenue": [100, 200, 300]
    })

    context = {
        "logical_rules": [
            "Execute arbitrary Python code",
            "UnknownColumn must be positive"
        ],
        "error": None
    }

    report = detect_errors(df, context)

    assert report["logical_error_count"] == 0


def test_gemini_unavailable():

    df = pd.DataFrame({
        "Revenue": [100, 200, 300]
    })

    context = {
        "logical_rules": [],
        "error": "Gemini unavailable"
    }

    report = detect_errors(df, context)

    assert report["quality_score"] == 100

