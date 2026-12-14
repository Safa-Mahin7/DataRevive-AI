import pandas as pd

df = pd.read_csv("datasets/original/bank-full.csv", sep=";")

# Introduce missing values
df.loc[0:9, "age"] = None
df.loc[10:14, "job"] = None

# Introduce invalid numerical values
df.loc[15, "age"] = -5
df.loc[16, "age"] = 150
df.loc[17, "campaign"] = -3

# Introduce inconsistent categorical values
df.loc[18, "job"] = "ADMIN."
df.loc[19, "marital"] = "unknown "

# Append three duplicate records
df = pd.concat([df, df.iloc[[30, 31, 32]]], ignore_index=True)

output = "datasets/corrupted/bank_artificial.csv"
df.to_csv(output, sep=";", index=False)

print("Saved:", output)
print("Shape:", df.shape)
print("Total missing:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Negative age:", (df["age"] < 0).sum())
print("Age above 100:", (df["age"] > 100).sum())
print("Negative campaign:", (df["campaign"] < 0).sum())
print("Modified job:", (df["job"] == "ADMIN.").sum())
print("Modified marital:", (df["marital"] == "unknown ").sum())
