import pandas as pd
import json

df = pd.read_csv("datasets/corrupted/bank_artificial.csv", sep=";")

results = {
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

with open("datasets/expected_results/bank_expected.json", "w") as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))
print("\nExpected results saved successfully.")
