import pandas as pd
from pathlib import Path

path = "data/final_all_flows.csv"
out_dir = Path("results")
out_dir.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(path, low_memory=False)

# Exclude non-numeric columns
non_numeric = {"flow_key", "direction_confidence", "anomalies", "protocol", "source_pcap"}
num_cols = df.select_dtypes(include="number").columns
num_cols = [c for c in num_cols if c not in non_numeric]

tcp = df[df["protocol"].str.lower() == "tcp"]
udp = df[df["protocol"].str.lower() == "udp"]

def pct_missing(s):
    return float(s.isna().mean() * 100.0)

rows = []
for col in num_cols:
    tcp_na = pct_missing(tcp[col]) if not tcp.empty else 100.0
    udp_na = pct_missing(udp[col]) if not udp.empty else 100.0

    if tcp_na < 5 and udp_na < 5:
        valid_for = "both"
    elif tcp_na < 5 and udp_na >= 95:
        valid_for = "tcp_only"
    elif udp_na < 5 and tcp_na >= 95:
        valid_for = "udp_only"
    else:
        valid_for = "mixed_or_sparse"

    rows.append({
        "feature": col,
        "pct_missing_tcp": round(tcp_na, 2),
        "pct_missing_udp": round(udp_na, 2),
        "valid_for": valid_for,
    })

out = pd.DataFrame(rows).sort_values(
    by=["valid_for", "pct_missing_tcp", "pct_missing_udp", "feature"]
)
out_path = out_dir / "feature_applicability.csv"
out.to_csv(out_path, index=False)

print("Saved:", out_path)
print("\nSummary by validity label:")
print(out["valid_for"].value_counts())

print("\nExamples:")
for label in ["both", "tcp_only", "udp_only", "mixed_or_sparse"]:
    subset = out[out["valid_for"] == label].head(5)
    if not subset.empty:
        print(f"\n{label}:")
        print(subset.to_string(index=False))
