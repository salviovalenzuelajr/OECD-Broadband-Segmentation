import numpy as np, pandas as pd
from src.data import load_long, audit_raw, to_wide
from src.features import build, CORE
from src import model as md, cluster as cl

def test_loader_handles_messy_file():
    L = load_long(); a = audit_raw(L)
    assert a["countries"] == 37 and a["variables"] == 23 and a["duplicate_keys"] == 0 and L.value.dtype.kind == "f"

def test_features_shape_and_ranges():
    F, C = build(); assert F.shape == (37, len(CORE))
    assert F[["dsl_share", "cable_share", "fibre_share"]].dropna().le(1.001).all().all()
    assert C.population_m.between(0.3, 400).all()

def test_correlation_filter_removed_dsl():
    assert "dsl_share" not in md.SELECTED and len(md.SELECTED) == 7

def test_segmenter_assigns_known_profiles():
    b = md.load(); hi = dict(fixed_per100=38, cable_share=0.1, fibre_share=0.7, wireless_per100=125, d_fixed_per100=1.0, d_fibre_per100=5.0, d_wireless_per100=8)
    lo = dict(fixed_per100=30, cable_share=0.35, fibre_share=0.1, wireless_per100=95, d_fixed_per100=2.0, d_fibre_per100=1.0, d_wireless_per100=8)
    assert md.assign(hi, b)["segment"] == 1 and md.assign(lo, b)["segment"] == 0

def test_grid_metrics_present():
    F, _ = build(); Z = cl.prepare(F, md.SELECTED); lab = cl.fit_labels("kmeans", {"k": 2}, Z.values); s = cl.internal_scores(Z.values, lab)
    assert s["n_clusters"] == 2 and -1 <= s["silhouette"] <= 1
