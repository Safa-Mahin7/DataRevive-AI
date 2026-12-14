import pandas as pd

# Load original dataset
df = pd.read_csv("datasets/original/train.csv")

# Create a separate copy
corrupted = df.copy()

# 1. Introduce 5 additional missing Age values
age_rows = corrupted.index[corrupted["Age"].notna()][:5]
corrupted.loc[age_rows, "Age"] = None

# 2. Introduce 3 additional missing Embarked values
embarked_rows = corrupted.index[corrupted["Embarked"].notna()][:3]
corrupted.loc[embarked_rows, "Embarked"] = None

# 3. Introduce 2 duplicate records
corrupted = pd.concat(
    [corrupted, corrupted.iloc[[5, 10]]],
    ignore_index=True
)

# 4. Introduce invalid ages
corrupted.loc[100, "Age"] = -10
corrupted.loc[101, "Age"] = 200

# 5. Introduce inconsistent formatting
corrupted.loc[110, "Sex"] = "MALE"
corrupted.loc[111, "Sex"] = "female "

# Save corrupted dataset
output_path = "datasets/corrupted/titanic_artificial.csv"
corrupted.to_csv(output_path, index=False)

# Display verification results
print("Artificially corrupted dataset created!")
print("Saved at:", output_path)
print("Dataset shape:", corrupted.shape)
print("\nMissing values:")
print(corrupted.isnull().sum())
print("\nDuplicate rows:", corrupted.duplicated().sum())
print("\nInvalid ages:")
print(corrupted[corrupted["Age"] < 0]["Age"])
print("\nInconsistent Sex values:")
print(corrupted.loc[[110, 111], "Sex"])
