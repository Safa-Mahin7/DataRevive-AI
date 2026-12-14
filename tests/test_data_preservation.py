import pandas as pd

original = pd.read_csv("datasets/original/train.csv")

checks = {
    "Original row count": len(original) == 891,
    "PassengerId uniqueness": original["PassengerId"].is_unique,
    "Survived contains only 0 and 1": set(original["Survived"].unique()).issubset({0, 1}),
    "Pclass contains only 1, 2 and 3": set(original["Pclass"].unique()).issubset({1, 2, 3}),
    "No negative fares": (original["Fare"] >= 0).all(),
    "Original dataset has no duplicate rows": original.duplicated().sum() == 0
}

print("\n--- DATA PRESERVATION BASELINE ---")

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print(f"\nRESULT: {sum(checks.values())}/{len(checks)} checks passed")
