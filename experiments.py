"""Step 4: model grid, selection, final fit, robustness checks and saved artefacts."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from scipy.cluster.hierarchy import linkage, dendrogram
from sklearn.metrics import adjusted_rand_score, silhouette_samples
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from .data import ROOT
from .features import build, CORE, LABELS
from . import cluster as cl, model as md
FIG, TAB = ROOT / "reports/figures", ROOT / "reports/tables"
sns.set_theme(style="whitegrid")

def main():
    F, C = build(); cols = md.SELECTED; Z = cl.prepare(F, cols); X = Z.values
    res = cl.run_grid(Z); res.to_csv(TAB / "model_grid_results.csv", index=False)
    ok = cl.choose(res); ok.to_csv(TAB / "model_candidates_ranked.csv", index=False)
    best = ok.iloc[0]
    # elbow / silhouette for k-means, dendrogram
    km = res[res.model == "kmeans"].sort_values("k")
    from sklearn.cluster import KMeans
    inertia = [KMeans(int(k), n_init=25, random_state=42).fit(X).inertia_ for k in km.k]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(km.k, inertia, marker="o"); ax[0].set(title="Elbow (K-Means inertia)", xlabel="k")
    ax[1].plot(km.k, km.silhouette, marker="o", label="silhouette"); ax[1].plot(km.k, km.stability_ari, marker="s", label="stability (ARI)"); ax[1].legend(); ax[1].set(title="K-Means quality by k", xlabel="k")
    dendrogram(linkage(X, "ward"), labels=list(Z.index), ax=ax[2], leaf_font_size=7, color_threshold=0); ax[2].set_title("Ward dendrogram")
    plt.tight_layout(); plt.savefig(FIG / "model_selection.png", dpi=140); plt.close()
    # final model
    pipe, cols = md.fit(F, int(best.k)); lab = pipe.predict(F[cols]); seg, order = md.relabel(lab, F); md.save(pipe, cols, order)
    out = F.join(C).assign(segment=seg); out["silhouette_sample"] = silhouette_samples(X, seg)
    # assignment confidence from 200 random 80% subsamples
    rng = np.random.default_rng(7); hit = np.zeros((len(F), int(best.k))); n_rep = 200
    for _ in range(n_rep):
        idx = np.sort(rng.choice(len(F), int(.8 * len(F)), replace=False)); p, _ = md.fit(F.iloc[idx], int(best.k), seed=int(rng.integers(1e6)))
        l = p.predict(F[cols]); s, _ = md.relabel(l, F.assign(**{}).iloc[:]); hit[np.arange(len(F)), s] += 1
    out["p_segment1"] = hit[:, 1] / n_rep; out["assignment_confidence"] = np.maximum(out.p_segment1, 1 - out.p_segment1)
    out.to_csv(TAB / "country_segments.csv")
    # robustness: alternative pre-processing and feature sets
    base = seg; alt = {}
    def run(name, Zalt):
        l = KMeans(int(best.k), n_init=25, random_state=42).fit_predict(Zalt); s, _ = md.relabel(l, F); alt[name] = {"ari_vs_final": float(adjusted_rand_score(base, s)), "n_changed": int(min((base != s).sum(), (base == s).sum()))}
    run("all 8 features (incl. dsl_share)", cl.prepare(F, CORE).values)
    run("robust scaling (median/IQR)", cl.prepare(F, cols, RobustScaler()).values)
    run("quantile-rank transform", cl.prepare(F, cols, QuantileTransformer(n_quantiles=37, output_distribution="normal")).values)
    run("levels only (no growth features)", cl.prepare(F, ["fixed_per100", "cable_share", "fibre_share", "wireless_per100"]).values)
    Fp = F.drop("POL"); lp = KMeans(int(best.k), n_init=25, random_state=42).fit_predict(cl.prepare(Fp, cols).values); sp, _ = md.relabel(lp, Fp)
    alt["excluding Poland (imputed row)"] = {"ari_vs_final": float(adjusted_rand_score(base[F.index != "POL"], sp)), "n_changed": int(min((base[F.index != "POL"] != sp).sum(), (base[F.index != "POL"] == sp).sum()))}
    ward = cl.fit_labels("hierarchical", {"k": int(best.k), "linkage": "ward"}, X); sw, _ = md.relabel(ward, F)
    alt["Ward hierarchical, same k"] = {"ari_vs_final": float(adjusted_rand_score(base, sw)), "n_changed": int(min((base != sw).sum(), (base == sw).sum()))}
    pd.DataFrame(alt).T.to_csv(TAB / "robustness.csv")
    # profile heatmap + PCA scatter
    prof = out.groupby("segment")[CORE].mean(); z = (prof - F[CORE].mean()) / F[CORE].std()
    plt.figure(figsize=(8, 4.5)); sns.heatmap(z.T.rename(index=LABELS), annot=prof.T.rename(index=LABELS).round(2), fmt="", cmap="RdBu_r", center=0, cbar_kws={"label": "z-score vs all countries"})
    plt.title("Segment profiles (cell values = segment means)"); plt.tight_layout(); plt.savefig(FIG / "segment_profiles.png", dpi=140); plt.close()
    emb = pd.read_csv(TAB / "embeddings.csv", index_col=0); fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    for a, (x, y, t) in zip(ax, [("pc1", "pc2", "PCA"), ("tsne1", "tsne2", "t-SNE")]):
        sns.scatterplot(x=emb[x], y=emb[y], hue=out.segment.map({0: "Segment 0", 1: "Segment 1"}), palette=["#C44E52", "#4C72B0"], s=60, ax=a)
        for c in emb.index: a.annotate(c, (emb.loc[c, x], emb.loc[c, y]), fontsize=7, xytext=(3, 3), textcoords="offset points")
        a.set_title(f"{t} projection of countries"); a.legend(title="")
    plt.tight_layout(); plt.savefig(FIG / "segment_map.png", dpi=140); plt.close()
    summ = {"selected_model": best.model, "k": int(best.k), "silhouette": float(best.silhouette), "davies_bouldin": float(best.davies_bouldin),
            "calinski_harabasz": float(best.calinski_harabasz), "stability_ari": float(best.stability_ari), "segment_sizes": out.segment.value_counts().sort_index().to_dict(),
            "features": cols, "robustness": alt, "low_confidence_countries": out.index[out.assignment_confidence < 0.8].tolist(),
            "mean_assignment_confidence": float(out.assignment_confidence.mean())}
    (ROOT / "reports/clustering_summary.json").write_text(json.dumps(summ, indent=2, default=float)); return summ, res, out

if __name__ == "__main__":
    s, r, o = main(); print(json.dumps(s, indent=1, default=float))
