"""Final segmentation model (scaler + KNN imputer + K-Means) with save/load and a scoring helper."""
import joblib, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from .data import ROOT
from .features import CORE

SELECTED = [c for c in CORE if c != "dsl_share"]   # |r| > 0.7 correlation filter removed dsl_share (r = -0.71 with fibre_share)

def build(k=2, seed=42):
    return Pipeline([("scale", StandardScaler()), ("impute", KNNImputer(n_neighbors=5)), ("km", KMeans(k, n_init=25, random_state=seed))])

def fit(F, k=2, cols=None, seed=42):
    cols = cols or SELECTED; pipe = build(k, seed).fit(F[cols]); return pipe, cols

def relabel(labels, F, cols=None):
    """Order cluster ids so 0 = lower overall connectivity, 1 = higher (by mean fixed + wireless subs per 100)."""
    score = F.assign(l=labels).groupby("l")[["fixed_per100", "wireless_per100"]].mean().sum(axis=1).sort_values()
    return np.array([list(score.index).index(l) for l in labels]), list(score.index)

def save(pipe, cols, order, path=ROOT / "models/segmenter.joblib"):
    joblib.dump({"pipeline": pipe, "columns": cols, "order": order}, path)

def load(path=ROOT / "models/segmenter.joblib"):
    return joblib.load(path)

def assign(record: dict, bundle=None):
    """Assign a market (dict of feature values, NaN allowed) to a segment and report the distance to each centroid."""
    b = bundle or load(); X = pd.DataFrame([record])[b["columns"]]
    scaled = b["pipeline"][:-1].transform(X); km = b["pipeline"].named_steps["km"]
    raw = int(km.predict(scaled)[0]); d = km.transform(scaled)[0]
    return {"segment": b["order"].index(raw), "distance_to_centroids": {b["order"].index(i): round(float(v), 3) for i, v in enumerate(d)}}
