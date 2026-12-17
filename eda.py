"""Steps 2-3: data overview, dictionary, EDA figures, feature filter and dimensionality reduction."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from sklearn.impute import KNNImputer
from .data import ROOT, load_long, audit_raw
from .features import build, CORE, LABELS
FIG, TAB = ROOT / "reports/figures", ROOT / "reports/tables"
sns.set_theme(style="whitegrid")

def data_dictionary(L):
    d = L.groupby("VAR").agg(description=("variable", "first"), unit=("unit", lambda s: s.dropna().iloc[0] if s.notna().any() else "GB per month / count"),
                             n_obs=("value", "count"), min=("value", "min"), max=("value", "max")).reset_index()
    cov = L[L.location != "OECD"].pivot_table(index="location", columns="VAR", values="value", aggfunc="count")
    d["country_coverage_pct"] = d.VAR.map((cov.gt(0).mean() * 100).round(0))
    d["description"] = d.description.str.strip()
    cols = pd.DataFrame({"column": ["location", "country", "VAR", "variable", "time", "Time", "Unit_Code", "unit", "PowerCode", "value"],
        "meaning": ["ISO-3 country code (OECD = aggregate)", "Country name", "Indicator code", "Indicator description",
                    "Period (YYYY-Qn)", "Period (Qn-YYYY)", "Unit code (blank for some rows)", "Unit text", "Power code (all Units)", "Observed value"]})
    return d, cols

def main():
    L = load_long(); F, C = build(L); info = audit_raw(L)
    d, cols = data_dictionary(L); d.to_csv(TAB / "data_dictionary_variables.csv", index=False); cols.to_csv(TAB / "data_dictionary_columns.csv", index=False)
    cov = L[L.location != "OECD"].pivot_table(index="location", columns="VAR", values="value", aggfunc="count") / 5
    plt.figure(figsize=(11, 8)); sns.heatmap(cov, cmap="viridis", cbar_kws={"label": "share of 5 periods reported"}); plt.title("Data coverage by country and indicator")
    plt.tight_layout(); plt.savefig(FIG / "coverage_heatmap.png", dpi=140); plt.close()
    # trends for the OECD aggregate
    o = L[(L.location == "OECD") & L.VAR.isin(["BB-P100-TOT", "BB-P100-FIB", "BB-P100-DSL", "BB-P100-CAB", "BBW-P100-TOT"])].pivot(index="time", columns="VAR", values="value")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4)); o[["BB-P100-TOT", "BB-P100-FIB", "BB-P100-DSL", "BB-P100-CAB"]].plot(ax=ax[0], marker="o"); ax[0].set_title("OECD fixed broadband per 100 inhabitants")
    o[["BBW-P100-TOT"]].plot(ax=ax[1], marker="o", color="tab:red"); ax[1].set_title("OECD wireless broadband per 100 inhabitants"); plt.tight_layout(); plt.savefig(FIG / "oecd_trends.png", dpi=140); plt.close()
    o.round(2).to_csv(TAB / "oecd_trends.csv")
    # distributions, correlation, outliers
    fig, ax = plt.subplots(2, 4, figsize=(15, 6))
    for a, c in zip(ax.ravel(), CORE): sns.histplot(F[c], bins=12, ax=a, color="#4C72B0"); a.set_title(LABELS[c], fontsize=8); a.set_xlabel("")
    plt.tight_layout(); plt.savefig(FIG / "feature_distributions.png", dpi=140); plt.close()
    corr = F[CORE].corr(); plt.figure(figsize=(7.5, 6)); sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, annot_kws={"size": 7}); plt.title("Correlation of candidate features"); plt.tight_layout(); plt.savefig(FIG / "feature_correlation.png", dpi=140); plt.close()
    rows = []
    for c in CORE:
        q1, q3 = F[c].quantile([.25, .75]); i = q3 - q1; m = (F[c] < q1 - 1.5 * i) | (F[c] > q3 + 1.5 * i)
        rows.append({"feature": c, "skew": F[c].skew(), "iqr_outlier_countries": ", ".join(F.index[m])})
    pd.DataFrame(rows).to_csv(TAB / "outliers_skew.csv", index=False)
    F.join(C).to_csv(TAB / "country_features.csv")
    high = [(a, b, round(corr.loc[a, b], 2)) for i, a in enumerate(CORE) for b in CORE[i + 1:] if abs(corr.loc[a, b]) > 0.7]
    # PCA + t-SNE on the selected features
    from .model import SELECTED
    Z = StandardScaler().fit_transform(F[SELECTED]); Z = KNNImputer(n_neighbors=5).fit_transform(Z)
    pca = PCA().fit(Z); ev = np.cumsum(pca.explained_variance_ratio_)
    P = pca.transform(Z)[:, :2]; T = TSNE(2, perplexity=8, random_state=42, init="pca").fit_transform(Z)
    pd.DataFrame({"pc1": P[:, 0], "pc2": P[:, 1], "tsne1": T[:, 0], "tsne2": T[:, 1]}, index=F.index).to_csv(TAB / "embeddings.csv")
    pd.DataFrame(pca.components_[:2].T, index=SELECTED, columns=["PC1", "PC2"]).round(3).to_csv(TAB / "pca_loadings.csv")
    plt.figure(figsize=(5.5, 4)); plt.plot(range(1, len(ev) + 1), ev, marker="o"); plt.axhline(.9, ls="--", c="grey"); plt.xlabel("Components"); plt.ylabel("Cumulative variance"); plt.title("PCA explained variance")
    plt.tight_layout(); plt.savefig(FIG / "pca_variance.png", dpi=140); plt.close()
    out = {**info, "n_features_candidate": len(CORE), "high_corr_pairs": high, "features_selected": SELECTED,
           "pca_var_pc1_pc2": float(ev[1]), "pca_components_90pct": int(np.argmax(ev >= .9) + 1),
           "tech_imputed_countries": C.index[C.tech_imputed > 0].tolist(), "core_missing_countries": C.index[C.missing_core_features > 0].tolist(),
           "clustering_tendency_hopkins": None}
    # Hopkins statistic (clustering tendency): values near 0.5 = random, near 1 = clusterable
    rng = np.random.default_rng(0); n = len(Z); m = max(5, int(0.2 * n)); from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2).fit(Z); hs = []
    for _ in range(200):
        idx = rng.choice(n, m, replace=False); w = nn.kneighbors(Z[idx], 2)[0][:, 1]
        u = rng.uniform(Z.min(0), Z.max(0), (m, Z.shape[1])); ud = nn.kneighbors(u, 1)[0][:, 0]; hs.append(ud.sum() / (ud.sum() + w.sum()))
    out["clustering_tendency_hopkins"] = float(np.mean(hs))
    (ROOT / "reports/eda_summary.json").write_text(json.dumps(out, indent=2, default=str)); return out

if __name__ == "__main__":
    print(json.dumps(main(), indent=1, default=str))
