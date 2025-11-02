import pandas as pd
import numpy as np

path = "data/final_all_flows.csv"
corr_threshold = 0.95

df = pd.read_csv(path, low_memory=False)

def corr_pairs(name, frame, save_suffix):
    num = frame.select_dtypes(include=["number"]).copy()
    num = num.loc[:, num.notna().any(axis=0)]
    if num.shape[1] < 2:
        print(f"\n4.x {name}: not enough numeric features after filtering")
        return

    corr = num.corr(method="pearson")
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            r = corr.iat[i, j]
            if np.isfinite(r) and abs(r) >= corr_threshold:
                pairs.append((cols[i], cols[j], float(r)))
    pairs_df = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"]) \
                  .sort_values(by="pearson_r", key=lambda s: s.abs(), ascending=False)

    print(f"\n4.1 Pairwise correlation analysis [{name}]")
    print(f"Numeric features analyzed: {num.shape[1]}")
    print(f"Correlation threshold: {corr_threshold}")
    print("Top highly correlated pairs:")
    print(pairs_df.head(15))

    out_path = f"results/highly_correlated_pairs_{save_suffix}.csv"
    pairs_df.to_csv(out_path, index=False)
    print(f"Saved {out_path}")

    counts = {}
    for a, b, _ in pairs:
        counts[a] = counts.get(a, 0) + 1
        counts[b] = counts.get(b, 0) + 1
    counts_df = pd.DataFrame(sorted(counts.items(), key=lambda x: x[1], reverse=True),
                             columns=["feature", "strong_corr_count"])
    print("\n4.2 Feature connectivity summary")
    print(counts_df.head(15))

# overall
corr_pairs("all", df, "all")

# protocol splits
if "protocol" in df.columns:
    tcp = df[df["protocol"].str.lower().str.contains("tcp", na=False)]
    udp = df[df["protocol"].str.lower().str.contains("udp", na=False)]
    corr_pairs("tcp", tcp, "tcp")
    corr_pairs("udp", udp, "udp")
else:
    print("\nProtocol column not found. Skipping per protocol correlations.")
