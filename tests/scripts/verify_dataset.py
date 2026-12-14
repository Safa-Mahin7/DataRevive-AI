import json
import pandas as pd

# Load dataset and expected results
df = pd.read_csv("datasets/corrupted/titanic_artificial.csv")

with open("datasets/expected_results/titanic_expected.json", encoding="utf-8-sig") as f:
    expected = json.load(f)

results = []

def check(name, actual, expected_value):
    status = actual == expected_value
    results.append((name, actual, expected_value, status))

# Dataset dimensions
check("Total rows", len(df), expected["expected_shape"]["rows"])
check("Total columns", len(df.columns), expected["expected_shape"]["columns"])

# Missing values
for column, count in expected["expected_issues"]["missing_values"].items():
    check(f"Missing values - {column}", int(df[column].isna().sum()), count)

# Duplicate records
check(
    "Duplicate rows",
    int(df.duplicated().sum()),
    expected["expected_issues"]["duplicate_rows"]
)

# Invalid ages
check(
    "Negative ages",
    int((df["Age"] < 0).sum()),
    expected["expected_issues"]["invalid_values"]["Age_negative"]
)

check(
    "Age above 100",
    int((df["Age"] > 100).sum()),
    expected["expected_issues"]["invalid_values"]["Age_above_100"]
)

# Inconsistent text values
for value in expected["expected_issues"]["inconsistent_values"]["Sex"]:
    check(f"Sex value - {repr(value)}", int((df["Sex"] == value).sum()), 1)

# Display results
print("\n--- DATASET VERIFICATION REPORT ---\n")

for name, actual, expected_value, status in results:
    print(f"{name}: Actual={actual}, Expected={expected_value} | {'PASS' if status else 'FAIL'}")

passed = sum(result[3] for result in results)

print(f"\nRESULT: {passed}/{len(results)} checks passed")

if passed == len(results):
    print("All dataset verification checks passed!")
else:
    print("Some checks failed. Review the results.")
