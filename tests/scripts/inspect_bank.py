import pandas as pd

path = "datasets/original/bank-full.csv"
df = pd.read_csv(path, sep=";")

print("--- BANK MARKETING BASELINE ---")
print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum())
print("\nTotal missing:", df.isnull().sum().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("\nTarget distribution:")
print(df["y"].value_counts())
print("\nData types:")
print(df.dtypes)
print("\nNumerical summary:")
print(df.describe())
