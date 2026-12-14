import pandas as pd

datasets = {
    "red": "datasets/original/winequality-red.csv",
    "white": "datasets/original/winequality-white.csv"
}

for name, path in datasets.items():
    df = pd.read_csv(path, sep=";")

    # Introduce missing values
    df.loc[0:4, "fixed acidity"] = None
    df.loc[5:7, "residual sugar"] = None

    # Introduce invalid numerical values
    df.loc[8, "alcohol"] = -1
    df.loc[9, "pH"] = 20
    df.loc[10, "quality"] = 15

    # Append two duplicate records
    df = pd.concat([df, df.iloc[[20, 21]]], ignore_index=True)

    output = f"datasets/corrupted/wine_{name}_artificial.csv"
    df.to_csv(output, index=False)

    print(f"\n{name.upper()} WINE")
    print("Saved:", output)
    print("Shape:", df.shape)
    print("Total missing:", df.isnull().sum().sum())
    print("Duplicate rows:", df.duplicated().sum())

print("\nArtificial corruption completed.")
