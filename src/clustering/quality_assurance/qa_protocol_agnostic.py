import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.metrics import pairwise_distances

IN_CSV  = Path("results/hdbscan_protocol_agnostic.csv")
OUT_TXT = Path("results/qa_metrics_protocol_agnostic.txt")
OUT_TXT.parent.mkdir(exist_ok=True)

# Optional and expensive. Set True to compute Dunn on a sample if large.
COMPUTE_DUNN = False
DUNN_SAMPLE_LIMIT = 3000
RANDOM_STATE = 42

def dunn_index(X, labels, sample_limit=3000, random_state=42):
    rng = np.random.default_rng(random_state)
    if len(X) > sample_limit:
        idx = rng.choice(len(X), size=sample_limit, replace=False)
        X = X[idx]
        labels = labels[idx]

    # pairwise distances
    D = pairwise_distances(X, metric="euclidean")
    # intra-cluster diameters
    diameters = []
    mins_between = []
    unique = np.unique(labels)
    for c in unique:
        mask_c = labels == c
        Dc = D[np.ix_(mask_c, mask_c)]
        if Dc.size == 0:
            continue
        # max distance within c
        if Dc.shape[0] == 1:
            diameters.append(0.0)
        else:
            diameters.append(np.max(Dc))
    max_diameter = max(diameters) if diameters else np.nan

    # min distance between clusters
    min_inter = np.inf
    for i, ci in enumerate(unique):
        for cj in unique[i+1:]:
            mask_i = labels == ci
            mask_j = labels == cj
            Dij = D[np.ix_(mask_i, mask_j)]
            if Dij.size:
                m = np.min(Dij)
                if m < min_inter:
                    min_inter = m

    if np.isfinite(min_inter) and max_diameter > 0:
        return float(min_inter / max_diameter)
    return np.nan

# load
df = pd.read_csv(IN_CSV)
assert {"umap_x","umap_y","cluster"}.issubset(df.columns)

# drop noise
df_nz = df[df["cluster"] != -1].copy()
X = df_nz[["umap_x","umap_y"]].to_numpy()
y = df_nz["cluster"].to_numpy()
n_clusters = df_nz["cluster"].nunique()
n_points = len(df_nz)

lines = []
lines.append("Protocol-agnostic clustering QA")
lines.append(f"points_used (excl. noise): {n_points}")
lines.append(f"clusters: {n_clusters}")
lines.append("")

if n_clusters >= 2 and n_points > n_clusters:
    sil = silhouette_score(X, y, metric="euclidean")
    dbi = davies_bouldin_score(X, y)
    ch = calinski_harabasz_score(X, y)
    lines.append(f"silhouette: {sil:.4f}  (higher is better, max 1)")
    lines.append(f"davies_bouldin: {dbi:.4f}  (lower is better)")
    lines.append(f"calinski_harabasz: {ch:.2f}  (higher is better)")
else:
    lines.append("silhouette: N/A (need at least 2 clusters and more points than clusters)")
    lines.append("davies_bouldin: N/A")
    lines.append("calinski_harabasz: N/A")

if COMPUTE_DUNN and n_clusters >= 2:
    dunn = dunn_index(X, y, sample_limit=DUNN_SAMPLE_LIMIT, random_state=RANDOM_STATE)
    lines.append(f"dunn_index (sampled): {dunn:.4f}" if not np.isnan(dunn) else "dunn_index: N/A")

# per-cluster sizes
sizes = df_nz["cluster"].value_counts().sort_index()
lines.append("")
lines.append("cluster sizes (excl. noise):")
for k, v in sizes.items():
    lines.append(f"{k}: {v}")

OUT_TXT.write_text("\n".join(lines))
print("\n".join(lines))
print(f"\nSaved {OUT_TXT}")
