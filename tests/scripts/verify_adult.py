import json
import pandas as pd

df = pd.read_csv("datasets/corrupted/adult_artificial.csv")

with open("datasets/expected_results/adult_expected.json", encoding="utf-8-sig") as f:
    expected = json.load(f)

results = []

def check(name, actual, expected_value):
    results.append((name, actual, expected_value, actual == expected_value))

# Dataset dimensions
check("Total rows", len(df), expected["expected_shape"]["rows"])
check("Total columns", len(df.columns), expected["expected_shape"]["columns"])

# Missing values
for column, count in expected["expected_issues"]["missing_values"].items():
    check(
        f"Missing values - {column}",
        int(df[column].isna().sum()),
        count
    )

# Duplicate rows
check(
    "Duplicate rows",
    int(df.duplicated().sum()),
    expected["expected_issues"]["duplicate_rows"]
)

# Invalid values
invalid = expected["expected_issues"]["invalid_values"]

check("Negative ages", int((df["age"] < 0).sum()), invalid["age_negative"])
check("Age above 100", int((df["age"] > 100).sum()), invalid["age_above_100"])
check(
    "Negative working hours",
    int((df["hours-per-week"] < 0).sum()),
    invalid["hours_per_week_negative"]
)

# Inconsistent values
for value in expected["expected_issues"]["inconsistent_values"]["sex"]:
    check(
        f"Sex value - {repr(value)}",
        int((df["sex"] == value).sum()),
        1
    )

print("\n--- ADULT DATASET VERIFICATION REPORT ---\n")

for name, actual, expected_value, status in results:
    print(
        f"{name}: Actual={actual}, Expected={expected_value} | "
        f"{'PASS' if status else 'FAIL'}"
    )

passed = sum(result[3] for result in results)

print(f"\nRESULT: {passed}/{len(results)} checks passed")

if passed == len(results):
    print("All Adult dataset verification checks passed!")
else:
    print("Some checks failed. Review the results.")
