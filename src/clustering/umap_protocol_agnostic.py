import pandas as pd
import umap

EMBED_CSV = "results/pca_embeddings_protocol_agnostic.csv"
OUT_CSV   = "results/umap_protocol_agnostic.csv"

# Keep only numeric PCA columns. Many pipelines also include an id column.
df = pd.read_csv(EMBED_CSV)
X = df.select_dtypes(include=["number"])
if "PC1" in X.columns:
    X = X[[c for c in X.columns if c.startswith("PC")]]

print(f"UMAP input columns ({len(X.columns)}): {list(X.columns)[:8]}...")

reducer = umap.UMAP(
    n_neighbors=40,      # was 30
    min_dist=0.05,       # was 0.10
    n_components=2,
    metric="cosine",     # was "euclidean"
    random_state=42
)

emb = reducer.fit_transform(X.values)
pd.DataFrame({"umap_x": emb[:, 0], "umap_y": emb[:, 1]}).to_csv(OUT_CSV, index=False)
print(f"Saved {OUT_CSV}")
