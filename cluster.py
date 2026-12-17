"""Step 4: compare K-Means, hierarchical and DBSCAN clustering with internal metrics and subsample stability."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score
from .features import CORE

def prepare(F, cols=None, scaler=None):
    """Scale, then impute (KNN, k=5). Returns the matrix as a DataFrame with the same index and columns."""
    cols = cols or CORE; scaler = scaler or StandardScaler()
    Z = scaler.fit_transform(F[cols]); Z = KNNImputer(n_neighbors=5).fit_transform(Z)
    return pd.DataFrame(Z, index=F.index, columns=cols)

def fit_labels(name, params, Z, seed=42):
    if name == "kmeans": return KMeans(params["k"], n_init=25, random_state=seed).fit_predict(Z)
    if name == "hierarchical": return AgglomerativeClustering(params["k"], linkage=params["linkage"]).fit_predict(Z)
    if name == "dbscan": return DBSCAN(eps=params["eps"], min_samples=params["min_samples"]).fit_predict(Z)
    raise ValueError(name)

def internal_scores(Z, labels):
    m = labels != -1; k = len(set(labels[m]))
    out = {"n_clusters": k, "n_noise": int((~m).sum()), "min_cluster_size": int(pd.Series(labels[m]).value_counts().min()) if m.any() else 0}
    if k >= 2 and m.sum() > k:
        X = Z[m]; l = labels[m]
        out.update(silhouette=silhouette_score(X, l), davies_bouldin=davies_bouldin_score(X, l), calinski_harabasz=calinski_harabasz_score(X, l))
    else: out.update(silhouette=np.nan, davies_bouldin=np.nan, calinski_harabasz=np.nan)
    return out

def stability(name, params, Z, full_labels, n=100, frac=0.8, seed=0):
    """Mean Adjusted Rand Index between clusterings of random 80% subsamples and the full-data solution."""
    rng = np.random.default_rng(seed); aris = []
    for _ in range(n):
        idx = np.sort(rng.choice(len(Z), int(frac * len(Z)), replace=False))
        sub = fit_labels(name, params, Z[idx], seed=int(rng.integers(1e6)))
        aris.append(adjusted_rand_score(full_labels[idx], sub))
    return float(np.mean(aris)), float(np.std(aris))

def grid():
    g = [("kmeans", {"k": k}) for k in range(2, 9)]
    g += [("hierarchical", {"k": k, "linkage": l}) for l in ("ward", "average", "complete") for k in range(2, 9)]
    g += [("dbscan", {"eps": round(e, 2), "min_samples": s}) for e in np.arange(0.9, 3.01, 0.15) for s in (2, 3, 4)]
    return g

def run_grid(Z, with_stability=True):
    X = Z.values; rows = []
    for name, p in grid():
        lab = fit_labels(name, p, X); r = {"model": name, **p, **internal_scores(X, lab)}
        if with_stability and r["n_clusters"] >= 2:
            r["stability_ari"], r["stability_sd"] = stability(name, p, X, lab, n=60)
        rows.append(r)
    return pd.DataFrame(rows)

def choose(res, min_size=3, min_k=2, max_k=6):
    ok = res[(res.min_cluster_size >= min_size) & (res.n_clusters >= min_k) & (res.n_clusters <= max_k) & (res.n_noise <= 3)].copy()
    return ok.sort_values(["silhouette", "stability_ari"], ascending=False)
