import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

IN_FILE = Path("results/hdbscan_protocol_agnostic.csv")
OUT_PNG = Path("results/clusters_protocol_agnostic.png")
OUT_CSV = Path("results/cluster_sizes_protocol_agnostic.csv")
OUT_PNG.parent.mkdir(exist_ok=True)

df = pd.read_csv(IN_FILE)
assert {"umap_x","umap_y","cluster"}.issubset(df.columns)

# draw noise first
df = df.sort_values("cluster")
clusters = df["cluster"].unique()

plt.figure(figsize=(9, 8))
ax = plt.gca()
cmap = plt.cm.get_cmap("tab20", 20)

def color_for(k):
    if k == -1:
        return (0.6, 0.6, 0.6, 0.5)
    return cmap(int(k) % 20)

for k in clusters:
    sub = df[df["cluster"] == k]
    ax.scatter(sub["umap_x"], sub["umap_y"], s=4, c=[color_for(k)], label=f"{k} ({len(sub)})")

ax.set_xlabel("UMAP 1")
ax.set_ylabel("UMAP 2")
ax.set_title("Protocol-agnostic HDBSCAN clusters")
handles, labels = ax.get_legend_handles_labels()
if len(handles) > 25:
    handles, labels = handles[:25], labels[:25] + [f"... +{len(clusters)-25} more"]
ax.legend(handles, labels, fontsize=7, loc="best", frameon=True)

plt.tight_layout()
plt.savefig(OUT_PNG, dpi=200)
plt.close()
print("Saved", OUT_PNG)

df["cluster"].value_counts(dropna=False).sort_index().to_csv(OUT_CSV, header=["count"])
print("Saved", OUT_CSV)
