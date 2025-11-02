# src/data_cleaning/protocol_distribution.py
import pandas as pd

path = "data/final_all_flows.csv"

print("5.1 Protocol Distribution Check")

# Load dataset
df = pd.read_csv(path)

# Check if the protocol column exists
if "protocol" not in df.columns:
    raise KeyError("Column 'protocol' not found in dataset")

# Display unique values and counts
print("\nUnique protocol values and counts:")
print(df["protocol"].value_counts(dropna=False))

# Check for unexpected values
expected = {"tcp", "udp", "TCP", "UDP"}
actual = set(df["protocol"].dropna().unique())
unexpected = [v for v in actual if v not in expected]

if unexpected:
    print("\nUnexpected protocol values found:")
    print(unexpected)
else:
    print("\nAll protocols are valid (TCP or UDP only).")

# Check for missing protocol entries
missing = df["protocol"].isna().sum()
print(f"\nMissing protocol entries: {missing}")
