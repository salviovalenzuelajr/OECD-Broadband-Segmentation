"""Step 5b: fairness and bias audit of the segmentation across region, income group and country size."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler
from .data import ROOT
from .features import build
from . import cluster as cl, model as md
FIG, TAB = ROOT / "reports/figures", ROOT / "reports/tables"
FAV = 1   # segment 1 = fibre-led, higher-connectivity markets (the more favourable position)

def rates(seg, groups, w=None):
    df = pd.DataFrame({"g": groups, "fav": (seg == FAV).astype(int)}); r = df.groupby("g").fav.agg(n="size", favourable="sum", selection_rate="mean")
    if w is not None: r["pop_weighted_rate"] = df.assign(w=w).groupby("g").apply(lambda x: (x.fav * x.w).sum() / x.w.sum(), include_groups=False)
    return r

def parity(r):
    s = r.selection_rate; return {"demographic_parity_diff": float(s.max() - s.min()), "disparate_impact_ratio": float(s.min() / s.max()) if s.max() > 0 else np.nan}

def perm_p(seg, groups, n=5000, seed=0):
    rng = np.random.default_rng(seed); obs = parity(rates(seg, groups))["demographic_parity_diff"]; g = np.asarray(groups); cnt = 0
    for _ in range(n):
        cnt += parity(rates(seg, rng.permutation(g)))["demographic_parity_diff"] >= obs - 1e-12
    return float((cnt + 1) / (n + 1))

def main():
    F, C = build(); d = pd.read_csv(TAB / "country_segments.csv", index_col=0); seg = d.segment.values; out = {}; rows = []
    pop = C.population_m.values
    for attr in ["region", "income_group", "pop_tier"]:
        r = rates(seg, C[attr].values, pop); r.to_csv(TAB / f"fairness_{attr}.csv"); p = parity(r); p.update(attribute=attr, perm_p_value=perm_p(seg, C[attr].values), min_group_n=int(r.n.min())); rows.append(p)
    fs = pd.DataFrame(rows); fs.to_csv(TAB / "fairness_summary.csv", index=False)
    cover = C.assign(any_imputed=((C.missing_core_features > 0) | (C.tech_imputed > 0)).astype(int)).groupby("region").any_imputed.mean(); cover.to_csv(TAB / "coverage_by_region.csv")
    tot_pop = pop.sum(); popshare = {"countries_in_segment1": float((seg == FAV).mean()), "population_in_segment1": float(pop[seg == FAV].sum() / tot_pop)}
    # mitigation / sensitivity: does the disparity depend on modelling choices?
    variants = {}
    def add(name, labels):
        s, _ = md.relabel(labels, F); rr = {a: parity(rates(s, C[a].values)) for a in ["region", "income_group", "pop_tier"]}
        variants[name] = {"n_seg1": int((s == FAV).sum()), **{f"{a}_DP": rr[a]["demographic_parity_diff"] for a in rr}, **{f"{a}_DI": rr[a]["disparate_impact_ratio"] for a in rr}}
    add("final (7 features, standard scaling)", d.segment.values * 0 + KMeans(2, n_init=25, random_state=42).fit_predict(cl.prepare(F, md.SELECTED).values))
    add("robust scaling", KMeans(2, n_init=25, random_state=42).fit_predict(cl.prepare(F, md.SELECTED, RobustScaler()).values))
    add("adoption only (drop technology mix)", KMeans(2, n_init=25, random_state=42).fit_predict(cl.prepare(F, ["fixed_per100", "wireless_per100", "d_fixed_per100", "d_wireless_per100"]).values))
    add("technology mix only", KMeans(2, n_init=25, random_state=42).fit_predict(cl.prepare(F, ["cable_share", "fibre_share", "d_fibre_per100"]).values))
    pd.DataFrame(variants).T.to_csv(TAB / "fairness_sensitivity.csv")
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, attr in zip(ax, ["region", "income_group", "pop_tier"]):
        r = pd.read_csv(TAB / f"fairness_{attr}.csv", index_col=0); r[["selection_rate", "pop_weighted_rate"]].plot.bar(ax=a, rot=15, color=["#4C72B0", "#DD8452"]); a.set_ylim(0, 1.05)
        a.set_title(f"Share in fibre-led segment by {attr}"); a.set_ylabel("share"); a.set_xlabel("")
        for i, n in enumerate(r.n): a.annotate(f"n={n}", (i - 0.25, 0.02), fontsize=8)
    plt.tight_layout(); plt.savefig(FIG / "fairness_groups.png", dpi=140); plt.close()
    res = {"summary": fs.to_dict("records"), "coverage_missing_by_region": cover.to_dict(), **popshare}
    (ROOT / "reports/fairness_summary.json").write_text(json.dumps(res, indent=2, default=float)); return fs, variants, popshare

if __name__ == "__main__":
    fs, v, p = main(); pd.set_option("display.width", 220); print(fs.round(3)); print(pd.DataFrame(v).T.round(2)); print(p)
    for a in ["region", "income_group", "pop_tier"]: print(pd.read_csv(TAB / f"fairness_{a}.csv", index_col=0).round(2))
