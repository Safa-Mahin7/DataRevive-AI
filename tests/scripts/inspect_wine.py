import pandas as pd
from pathlib import Path

files = {
    "RED WINE": "datasets/original/winequality-red.csv",
    "WHITE WINE": "datasets/original/winequality-white.csv"
}

report = []

for name, path in files.items():
    df = pd.read_csv(path, sep=";")

    report.extend([
        f"\n--- {name} ---",
        f"Shape: {df.shape}",
        f"Columns: {list(df.columns)}",
        f"Missing values:\n{df.isnull().sum().to_string()}",
        f"Total missing: {df.isnull().sum().sum()}",
        f"Duplicate rows: {df.duplicated().sum()}",
        f"Quality distribution:\n{df['quality'].value_counts().sort_index().to_string()}",
        f"Data types:\n{df.dtypes.to_string()}",
    ])

output = "\n".join(report)
print(output)

Path("tests/reports").mkdir(parents=True, exist_ok=True)
Path("tests/reports/wine_baseline.txt").write_text(output, encoding="utf-8")
print("\nBaseline report saved successfully.")
