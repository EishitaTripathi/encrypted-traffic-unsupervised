import pandas as pd
import numpy as np

data_path = "data/final_all_flows.csv"
map_path = "results/feature_applicability.csv"

print("6.1 PCA Readiness Integrity Check – 'both' features only")

# Load dataset and feature map
df = pd.read_csv(data_path, low_memory=False)
feat_map = pd.read_csv(map_path)

# Select only features valid for both
both_feats = feat_map.loc[feat_map["valid_for"] == "both", "feature"].tolist()
subset = df[both_feats].copy()

print(f"Selected {len(both_feats)} features for combined PCA subset.")

# Check numeric validity
non_numeric = [c for c in both_feats if not np.issubdtype(subset[c].dtype, np.number)]
if non_numeric:
    print("Non-numeric columns detected:", non_numeric)
else:
    print("All columns are numeric.")

# Count NaN and infinite values
na_counts = subset.isna().sum()
inf_counts = np.isinf(subset).sum()
print("\nNaN counts (top 10):")
print(na_counts.sort_values(ascending=False).head(10))
print("\nInfinite value counts (top 10):")
print(inf_counts[inf_counts > 0].head(10))

# Drop rows with NaN or inf to inspect remaining shape
clean_subset = subset.replace([np.inf, -np.inf], np.nan).dropna()
print(f"\nClean subset shape after dropping NaNs/infs: {clean_subset.shape}")

# Check for zero-variance columns
zero_var = clean_subset.columns[clean_subset.std() == 0].tolist()
if zero_var:
    print("Zero-variance columns:", zero_var)
else:
    print("No zero-variance columns.")

# Simple summary stats
summary = clean_subset.describe().T[["mean", "std", "min", "max"]]
summary.to_csv("results/pca_integrity_summary_both.csv")
print("\nSaved numeric summary to results/pca_integrity_summary_both.csv")

