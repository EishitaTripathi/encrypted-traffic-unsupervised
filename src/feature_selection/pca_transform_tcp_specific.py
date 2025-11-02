import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

DATA = Path("data/final_all_flows.csv")
APPMAP = Path("results/feature_applicability.csv")
OUT_DIR = Path("results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 1) load and select TCP-only + both features
df = pd.read_csv(DATA)
app = pd.read_csv(APPMAP)
tcp_feats = app.loc[app["valid_for"].isin(["tcp_only", "both"]), "feature"].tolist()

df = df[df["protocol"] == "tcp"].copy()
use_cols = ["flow_key", "protocol"] + tcp_feats
df = df[use_cols]

# 2) clean
X = df[tcp_feats].replace([np.inf, -np.inf], np.nan).dropna(axis=0)
df = df.loc[X.index]

# 3) PCA (22 components from flattening)
Xs = StandardScaler().fit_transform(X)
pca = PCA(n_components=22, random_state=42)
Z = pca.fit_transform(Xs)

# 4) save
emb = pd.DataFrame(Z, columns=[f"pc{i}" for i in range(1, 23)], index=df.index)
emb.insert(0, "protocol", df["protocol"].values)
emb.insert(0, "flow_key", df["flow_key"].values)
emb.to_csv(OUT_DIR / "pca_embeddings_tcp_specific.csv", index=False)

loadings = pd.DataFrame(pca.components_.T, index=tcp_feats, columns=[f"pc{i}" for i in range(1, 23)])
loadings.to_csv(OUT_DIR / "pca_loadings_tcp_specific.csv")

cumvar = np.cumsum(pca.explained_variance_ratio_)
print("Saved:")
print("  results/pca_embeddings_tcp_specific.csv  shape:", emb.shape)
print("  results/pca_loadings_tcp_specific.csv     shape:", loadings.shape)
print("Cumulative variance (@22):", round(float(cumvar[-1]), 4))
