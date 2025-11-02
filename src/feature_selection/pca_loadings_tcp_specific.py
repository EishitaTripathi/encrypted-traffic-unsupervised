import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# load full dataset and filter only tcp flows
df = pd.read_csv("data/final_all_flows.csv")
tcp_df = df[df["protocol"] == "tcp"]

# select all numeric columns used earlier (39 features)
X = tcp_df.select_dtypes(include="number").dropna()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA()
pca.fit(X_scaled)

loadings = pd.DataFrame(
    pca.components_.T,
    index=X.columns,
    columns=[f"PC{i+1}" for i in range(pca.n_components_)]
)
loadings.to_csv("results/pca_loadings_tcp_specific.csv")
print("Saved results/pca_loadings_tcp_specific.csv")
