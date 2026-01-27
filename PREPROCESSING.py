import pandas as pd
csv_path = "data/UdupiCrimeData.csv"
df = pd.read_csv(csv_path)


print("Number of records:", len(df))
print("\nColumn names:")
print(df.columns)

print("\nFirst 3 rows:")
print(df.head(3))
