import pandas as pd

path = "data/final_all_flows.csv"
df = pd.read_csv(path, low_memory=False)

print("\n2.1 Column-level missingness")
na_percent = df.isna().mean().sort_values(ascending=False) * 100
print(na_percent.round(2).head(15))
print(f"\nColumns with any missing values: {(na_percent > 0).sum()} of {df.shape[1]}")

print("\n2.2 Row-level missingness")
row_missing = df.isna().sum(axis=1)
print("Average missing columns per row:", row_missing.mean().round(2))
print("Rows with no missing values:", (row_missing == 0).sum())
print("Rows missing more than half the columns:", (row_missing > df.shape[1] / 2).sum())

print("\n2.3 Protocol-correlated missingness")
if "protocol" in df.columns:
    protocol_groups = df.groupby("protocol")[df.columns].apply(lambda x: x.isna().mean().mean() * 100)
    print(protocol_groups)
else:
    print("Column 'protocol' not found, skipping protocol-based analysis")

print("\n2.4 Documentation of not-applicable features")
if "protocol" in df.columns:
    tcp_subset = df[df["protocol"].str.lower().str.contains("tcp", na=False)]
    udp_subset = df[df["protocol"].str.lower().str.contains("udp", na=False)]
    tcp_na = tcp_subset.isna().mean() * 100
    udp_na = udp_subset.isna().mean() * 100
    protocol_diff = (udp_na - tcp_na).sort_values(ascending=False)
    print("Top 10 features with higher missingness in UDP flows:")
    print(protocol_diff.head(10).round(2))
else:
    print("Skipping feature applicability mapping (no protocol column)")
