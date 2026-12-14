import pandas as pd
import json

with open("datasets/expected_results/bank_expected.json") as f:
    expected = json.load(f)

df = pd.read_csv("datasets/corrupted/bank_artificial.csv", sep=";")

actual = {
    "expected_rows": len(df),
    "expected_columns": len(df.columns),
    "missing_age": int(df["age"].isna().sum()),
    "missing_job": int(df["job"].isna().sum()),
    "total_missing": int(df.isna().sum().sum()),
    "duplicate_rows": int(df.duplicated().sum()),
    "negative_age": int((df["age"] < 0).sum()),
    "age_above_100": int((df["age"] > 100).sum()),
    "negative_campaign": int((df["campaign"] < 0).sum()),
    "inconsistent_job": int((df["job"] == "ADMIN.").sum()),
    "inconsistent_marital": int((df["marital"] == "unknown ").sum()),
    "valid_target_values": sorted(df["y"].dropna().unique().tolist())
}

all_passed = True

print("--- BANK MARKETING VERIFICATION ---")

for key, expected_value in expected.items():
    actual_value = actual[key]
    passed = actual_value == expected_value

    print(
        f"{key}: Actual={actual_value}, "
        f"Expected={expected_value} | {'PASS' if passed else 'FAIL'}"
    )

    if not passed:
        all_passed = False

report = (
    "BANK MARKETING VERIFICATION REPORT\n"
    "==================================\n"
    f"Overall result: {'PASS' if all_passed else 'FAIL'}\n"
)

with open("tests/reports/bank_verification.txt", "w") as f:
    f.write(report)

print("\n" + report)
print("Report saved to tests/reports/bank_verification.txt")
