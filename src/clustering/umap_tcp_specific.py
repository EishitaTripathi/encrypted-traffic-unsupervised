import pandas as pd
import umap

EMBED_CSV = "results/pca_embeddings_tcp_specific.csv"
OUT_CSV   = "results/umap_tcp_specific.csv"

df = pd.read_csv(EMBED_CSV)
X = df.select_dtypes(include=["number"])
if "PC1" in X.columns:
    X = X[[c for c in X.columns if c.startswith("PC")]]

print(f"UMAP input columns ({len(X.columns)}): {list(X.columns)[:8]}...")

reducer = umap.UMAP(
    n_neighbors=35,
    min_dist=0.06,
    n_components=2,
    metric="cosine",
    random_state=42,
)

emb = reducer.fit_transform(X.values)
pd.DataFrame({"umap_x": emb[:, 0], "umap_y": emb[:, 1]}).to_csv(OUT_CSV, index=False)
print(f"Saved {OUT_CSV}")
