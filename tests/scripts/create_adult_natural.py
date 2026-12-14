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

output = "datasets/corrupted/adult_natural.csv"
df.to_csv(output, index=False)

print("Natural testing copy created!")
print("Shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
