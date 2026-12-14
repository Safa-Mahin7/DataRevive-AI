import pandas as pd

columns = [
    "age", "workclass", "fnlwgt", "education",
    "education-num", "marital-status", "occupation",
    "relationship", "race", "sex", "capital-gain",
    "capital-loss", "hours-per-week", "native-country",
    "income"
]

df = pd.read_csv(
    "datasets/original/adult.data",
    header=None,
    names=columns,
    skipinitialspace=True,
    na_values="?"
)

print("\n--- ADULT CENSUS DATASET BASELINE ---")
print("Shape:", df.shape)

print("\n--- FIRST 5 ROWS ---")
print(df.head())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE ROWS ---")
print(df.duplicated().sum())

print("\n--- TARGET DISTRIBUTION ---")
print(df["income"].value_counts())
