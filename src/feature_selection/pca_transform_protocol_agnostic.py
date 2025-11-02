# src/feature_selection/pca_transform_protocol_agnostic.py
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

DATA = Path("data/final_all_flows.csv")
APPMAP = Path("results/feature_applicability.csv")
OUT_DIR = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1) load data and select "both" features
df = pd.read_csv(DATA)
app = pd.read_csv(APPMAP)
both_feats = app.loc[app["valid_for"] == "both", "feature"].tolist()

use_cols = ["flow_key", "protocol"] + both_feats
df = df[use_cols].copy()

# 2) clean numeric subset
X = df[both_feats].replace([np.inf, -np.inf], np.nan)
X = X.dropna(axis=0)  # protocol-agnostic set had no NaNs after earlier checks
df = df.loc[X.index]  # keep aligned meta columns

# 3) scale and PCA to 12 components (flattening point you chose)
scaler = StandardScaler()
Xs = scaler.fit_transform(X)

pca = PCA(n_components=12, random_state=42)
Z = pca.fit_transform(Xs)

# 4) write embeddings and loadings
emb = pd.DataFrame(Z, columns=[f"pc{i}" for i in range(1, 13)], index=df.index)
emb.insert(0, "protocol", df["protocol"].values)
emb.insert(0, "flow_key", df["flow_key"].values)
emb.to_csv(OUT_DIR / "pca_embeddings_protocol_agnostic.csv", index=False)

loadings = pd.DataFrame(pca.components_.T, index=both_feats, columns=[f"pc{i}" for i in range(1, 13)])
loadings.to_csv(OUT_DIR / "pca_loadings_protocol_agnostic.csv")

# 5) small stdout summary
cumvar = np.cumsum(pca.explained_variance_ratio_)
print("Saved:")
print("  results/pca_embeddings_protocol_agnostic.csv  shape:", emb.shape)
print("  results/pca_loadings_protocol_agnostic.csv     shape:", loadings.shape)
print("Cumulative variance (@12):", round(float(cumvar[-1]), 4))
