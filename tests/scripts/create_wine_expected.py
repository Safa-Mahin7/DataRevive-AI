import pandas as pd
import json

results = {}

for name in ["red", "white"]:
    path = f"datasets/corrupted/wine_{name}_artificial.csv"
    df = pd.read_csv(path)

    results[name] = {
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

with open("datasets/expected_results/wine_expected.json", "w") as f:
    json.dump(results, f, indent=4)

print(json.dumps(results, indent=4))
print("\nExpected results saved successfully.")
