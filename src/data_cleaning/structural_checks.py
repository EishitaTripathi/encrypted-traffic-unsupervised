import pandas as pd

path = "data/final_all_flows.csv"
df = pd.read_csv(path, low_memory=False)

print("\n1.1 Dataset shape verification")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\n1.2 Column data types")
print(df.dtypes.value_counts())
non_numeric = df.select_dtypes(exclude="number").columns.tolist()
print("Non-numeric columns:", non_numeric)

print("\n1.3 Duplicate rows or flow keys")
print("Duplicate rows:", df.duplicated().sum())
if "flow_key" in df.columns:
    print("Duplicate flow_key entries:", df["flow_key"].duplicated().sum())
else:
    print("Column 'flow_key' not found")

print("\n1.4 Column naming consistency")
inconsistent_names = [c for c in df.columns if c != c.strip()]
if inconsistent_names:
    print("Columns with inconsistent spacing:", inconsistent_names)
else:
    print("All column names are consistent")
