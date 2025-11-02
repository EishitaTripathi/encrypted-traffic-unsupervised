import pandas as pd
import numpy as np

path = "data/final_all_flows.csv"
df = pd.read_csv(path, low_memory=False)

def run_stats(name, frame, save_prefix):
    num = frame.select_dtypes(include=["number"]).copy()

    print(f"\n3.1 Zero variance features [{name}]")
    zero_var = [c for c in num.columns if num[c].nunique() <= 1]
    print("Zero or near zero:", zero_var if zero_var else "None")

    print(f"\n3.2 Outlier detection IQR [{name}]")
    outlier_counts = {}
    for col in num.columns:
        q1, q3 = num[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            outlier_counts[col] = 0
            continue
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_counts[col] = ((num[col] < lower) | (num[col] > upper)).sum()
    outliers = pd.Series(outlier_counts).sort_values(ascending=False)
    print(outliers.head(10))

    print(f"\n3.3 Range validation [{name}]")
    neg = {c: int((num[c] < 0).sum()) for c in num.columns if (num[c] < 0).any()}
    print("Negative values:", neg if neg else "None")

    print(f"\n3.4 Statistical summary export [{name}]")
    summary = num.describe().T[["mean", "std", "min", "max"]]
    out_path = f"results/statistical_summary_{save_prefix}.csv"
    summary.to_csv(out_path)
    print(f"Saved {out_path} for {len(summary)} features")

# overall
run_stats("all", df, "all")

# protocol splits
if "protocol" in df.columns:
    tcp = df[df["protocol"].str.lower().str.contains("tcp", na=False)]
    udp = df[df["protocol"].str.lower().str.contains("udp", na=False)]
    run_stats("tcp", tcp, "tcp")
    run_stats("udp", udp, "udp")
else:
    print("\nProtocol column not found. Skipping per protocol summaries.")
