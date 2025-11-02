# src/clustering/hdbscan_protocol_agnostic.py

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import hdbscan

UMAP_CSV = "results/umap_protocol_agnostic.csv"
OUT_CSV  = "results/hdbscan_protocol_agnostic.csv"

# reasonable default for your UMAP ranges
CLUSTER_SELECTION_EPS = 0.18 #0.32

def pick_umap_cols(df: pd.DataFrame):
    candidates = [("umap1", "umap2"), ("UMAP_1", "UMAP_2"), ("umap_x", "umap_y"), ("x", "y")]
    for a, b in candidates:
        if a in df.columns and b in df.columns:
            return a, b
    if df.shape[1] >= 2:
        cols = list(df.columns[:2])
        return cols[0], cols[1]
    raise ValueError("UMAP coordinates not found")

df = pd.read_csv(UMAP_CSV)
xcol, ycol = pick_umap_cols(df)
X = df[[xcol, ycol]].values
n = len(df)

# dynamic scaling, like your snippet
min_cluster_size = max(240, int(0.010 * n))
min_samples = max(8, min_cluster_size // 5)

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=min_cluster_size,
    min_samples=min_samples,
    metric="euclidean",
    cluster_selection_method="leaf",
    cluster_selection_epsilon=CLUSTER_SELECTION_EPS,
    prediction_data=True
)

labels = clusterer.fit_predict(X)

out = df.copy()
out["cluster"] = labels
# keep probabilities and outlier scores for QA or filtering
out["probability"] = getattr(clusterer, "probabilities_", np.ones_like(labels, dtype=float))
out["outlier_score"] = getattr(clusterer, "outlier_scores_", np.zeros_like(labels, dtype=float))
out.to_csv(OUT_CSV, index=False)

sizes = out["cluster"].value_counts().sort_index()
print(f"Saved {OUT_CSV}  shape: {out.shape}")
print(sizes.to_string())
