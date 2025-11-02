import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import os

# Load the dataset
df = pd.read_csv("data/final_all_flows.csv")

# Load the list of features valid for both protocols
applicability = pd.read_csv("results/feature_applicability.csv")
both_features = applicability[applicability["valid_for"] == "both"]["feature"].tolist()

# Subset to those columns
subset = df[both_features]

# Drop rows with NaN or inf just to be safe
subset = subset.replace([float("inf"), float("-inf")], pd.NA).dropna()

# Standardize
scaler = StandardScaler()
X_scaled = scaler.fit_transform(subset)

# Perform PCA
pca = PCA()
pca.fit(X_scaled)

# Explained variance ratios
explained = pca.explained_variance_ratio_
cumulative = explained.cumsum()

# Save explained variance data
os.makedirs("results", exist_ok=True)
pd.DataFrame({
    "component": range(1, len(explained) + 1),
    "explained_variance_ratio": explained,
    "cumulative_explained_variance": cumulative
}).to_csv("results/pca_variance_protocol_agnostic.csv", index=False)

# Plot cumulative variance
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA - Protocol-Agnostic Subset")
plt.grid(True)
plt.tight_layout()
plt.savefig("results/pca_elbow_protocol_agnostic.png")
plt.close()

print("Saved explained variance to results/pca_variance_protocol_agnostic.csv")
print("Saved elbow plot to results/pca_elbow_protocol_agnostic.png")
