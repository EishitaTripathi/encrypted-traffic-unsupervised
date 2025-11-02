import pandas as pd
import hdbscan

UMAP_CSV = "results/umap_tcp_specific.csv"
OUT_CSV  = "results/hdbscan_tcp_specific.csv"

df = pd.read_csv(UMAP_CSV)
n  = len(df)

min_cluster_size = max(60, int(0.018 * n))   # ~1.8% of points
min_samples      = max(8,  min_cluster_size // 4)

clusterer = hdbscan.HDBSCAN(
    min_cluster_size=min_cluster_size,
    min_samples=min_samples,
    metric="euclidean",
    cluster_selection_method="leaf",
    cluster_selection_epsilon=0.25,
    prediction_data=True
)

labels = clusterer.fit_predict(df[["umap_x","umap_y"]].values)

out = df.copy()
out["cluster"] = labels
out.to_csv(OUT_CSV, index=False)

sizes = out["cluster"].value_counts().sort_index()
print(f"Saved {OUT_CSV}  shape: {out.shape}")
print(sizes)
