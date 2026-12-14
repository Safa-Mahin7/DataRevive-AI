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

corrupted = df.copy()

# 1. Introduce 10 additional missing age values
age_rows = corrupted.index[corrupted["age"].notna()][:10]
corrupted.loc[age_rows, "age"] = None

# 2. Introduce 5 additional missing education values
education_rows = corrupted.index[corrupted["education"].notna()][:5]
corrupted.loc[education_rows, "education"] = None

# 3. Add 3 duplicate records
corrupted = pd.concat(
    [corrupted, corrupted.iloc[[10, 20, 30]]],
    ignore_index=True
)

# 4. Introduce invalid ages
corrupted.loc[100, "age"] = -5
corrupted.loc[101, "age"] = 150

# 5. Introduce inconsistent formatting
corrupted.loc[110, "sex"] = "MALE"
corrupted.loc[111, "sex"] = "female "

# 6. Introduce invalid working hours
corrupted.loc[120, "hours-per-week"] = -10

output = "datasets/corrupted/adult_artificial.csv"
corrupted.to_csv(output, index=False)

print("Artificially corrupted Adult dataset created!")
print("Shape:", corrupted.shape)
print("Missing values:")
print(corrupted.isnull().sum())
print("Duplicate rows:", corrupted.duplicated().sum())
print("Invalid ages:", corrupted[corrupted["age"] < 0]["age"].tolist())
print("Age above 100:", corrupted[corrupted["age"] > 100]["age"].tolist())
print("Invalid working hours:", corrupted[corrupted["hours-per-week"] < 0]["hours-per-week"].tolist())
print("Modified sex values:", corrupted.loc[[110, 111], "sex"].tolist())
