import pandas as pd
import json

with open("datasets/expected_results/wine_expected.json") as f:
    expected = json.load(f)

all_passed = True

for name in ["red", "white"]:
    path = f"datasets/corrupted/wine_{name}_artificial.csv"
    df = pd.read_csv(path)

    actual = {
        "expected_rows": len(df),
        "expected_columns": len(df.columns),
        "missing_fixed_acidity": int(df["fixed acidity"].isna().sum()),
        "missing_residual_sugar": int(df["residual sugar"].isna().sum()),
        "total_missing": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "negative_alcohol": int((df["alcohol"] < 0).sum()),
        "invalid_ph": int((df["pH"] > 14).sum()),
        "invalid_quality": int((~df["quality"].between(0, 10)).sum())
    }

    print(f"\n--- {name.upper()} WINE VERIFICATION ---")

    for key, expected_value in expected[name].items():
        actual_value = actual[key]
        passed = actual_value == expected_value

        print(
            f"{key}: Actual={actual_value}, "
            f"Expected={expected_value} | {'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            all_passed = False

report = (
    "WINE DATASET VERIFICATION REPORT\n"
    "================================\n"
    f"Overall result: {'PASS' if all_passed else 'FAIL'}\n"
)

with open("tests/reports/wine_verification.txt", "w") as f:
    f.write(report)

print("\n" + report)
print("Report saved to tests/reports/wine_verification.txt")
