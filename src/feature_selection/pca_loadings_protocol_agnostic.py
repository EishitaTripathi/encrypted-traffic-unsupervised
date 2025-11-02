import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# load the combined subset of features valid for both protocols
df = pd.read_csv("data/final_all_flows.csv")
feature_list = [
    "anomaly_count", "avg_client_packet_size", "avg_server_packet_size",
    "bytes_ratio_client_server", "client_throughput_bytes_per_sec",
    "flow_duration_ms", "flow_end_ts", "flow_start_ts",
    "packet_rate_per_sec", "packets_ratio_client_server",
    "server_throughput_bytes_per_sec", "total_bytes", "total_client_bytes",
    "total_client_packets", "total_packets", "total_server_bytes",
    "total_server_packets", "total_throughput_bytes_per_sec",
    "transaction_count"
]

X = df[feature_list].select_dtypes(include="number").dropna()
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

pca = PCA()
pca.fit(X_scaled)

# store loadings: features × components
loadings = pd.DataFrame(
    pca.components_.T,
    index=feature_list,
    columns=[f"PC{i+1}" for i in range(pca.n_components_)]
)
loadings.to_csv("results/pca_loadings_protocol_agnostic.csv")
print("Saved results/pca_loadings_protocol_agnostic.csv")
