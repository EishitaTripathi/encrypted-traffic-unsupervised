import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import os

df = pd.read_csv("data/final_all_flows.csv")
applicability = pd.read_csv("results/feature_applicability.csv")
tcp_features = applicability[applicability["valid_for"].isin(["both", "tcp_only"])]["feature"].tolist()

# subset only tcp rows
df_tcp = df[df["protocol"] == "tcp"]

subset = df_tcp[tcp_features]
subset = subset.replace([float("inf"), float("-inf")], pd.NA).dropna()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(subset)

pca = PCA()
pca.fit(X_scaled)

explained = pca.explained_variance_ratio_
cumulative = explained.cumsum()

os.makedirs("results", exist_ok=True)
pd.DataFrame({
    "component": range(1, len(explained) + 1),
    "explained_variance_ratio": explained,
    "cumulative_explained_variance": cumulative
}).to_csv("results/pca_variance_tcp_specific.csv", index=False)

plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative) + 1), cumulative, marker="o")
plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA - TCP-Specific Subset")
plt.grid(True)
plt.tight_layout()
plt.savefig("results/pca_elbow_tcp_specific.png")
plt.close()

print("Saved explained variance to results/pca_variance_tcp_specific.csv")
print("Saved elbow plot to results/pca_elbow_tcp_specific.png")
