"""Step 5a: explain the segments -- effect sizes, surrogate models, borderline countries, optional SHAP."""
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
from .data import ROOT
from .features import CORE, LABELS
from .model import SELECTED
FIG, TAB = ROOT / "reports/figures", ROOT / "reports/tables"

def main():
    d = pd.read_csv(TAB / "country_segments.csv", index_col=0); X = d[SELECTED].copy(); X = X.fillna(X.median()); y = d.segment
    # 1. effect sizes (Cohen's d, segment 1 minus segment 0)
    a, b = X[y == 1], X[y == 0]; sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(X) - 2))
    eff = pd.DataFrame({"mean_seg0": b.mean(), "mean_seg1": a.mean(), "cohens_d": (a.mean() - b.mean()) / sp}).sort_values("cohens_d", key=abs, ascending=False)
    eff.to_csv(TAB / "segment_effect_sizes.csv")
    # 2. surrogate models, leave-one-out
    tree = DecisionTreeClassifier(max_depth=2, random_state=0); lr = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    loo = LeaveOneOut(); acc_t = float((cross_val_predict(tree, X, y, cv=loo) == y).mean()); acc_l = float((cross_val_predict(lr, X, y, cv=loo) == y).mean())
    tree.fit(X, y); lr.fit(X, y); rules = export_text(tree, feature_names=SELECTED)
    coef = pd.Series(lr[-1].coef_[0], index=SELECTED).sort_values(); coef.to_csv(TAB / "surrogate_logit_coefficients.csv")
    pi = permutation_importance(lr, X, y, n_repeats=50, random_state=0, scoring="accuracy"); pimp = pd.DataFrame({"mean_acc_drop": pi.importances_mean, "std": pi.importances_std}, index=SELECTED).sort_values("mean_acc_drop", ascending=False)
    pimp.to_csv(TAB / "surrogate_permutation_importance.csv")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    plot_tree(tree, feature_names=[LABELS[c] for c in SELECTED], class_names=["Seg 0", "Seg 1"], filled=True, ax=ax[0], fontsize=7); ax[0].set_title(f"Depth-2 surrogate tree (LOO accuracy {acc_t:.2f})")
    coef.rename(index=LABELS).plot.barh(ax=ax[1], color=np.where(coef.sort_values() > 0, "#4C72B0", "#C44E52")); ax[1].set_title("Surrogate logistic coefficients (standardised)")
    pimp.mean_acc_drop.rename(index=LABELS)[::-1].plot.barh(ax=ax[2], xerr=pimp["std"][::-1].values, color="#4C72B0"); ax[2].set_title("Permutation importance (accuracy drop)")
    plt.tight_layout(); plt.savefig(FIG / "explainability.png", dpi=140); plt.close()
    # 3. per-country explanation: which features pull a country toward its segment / the other
    Zs = (X - X.mean()) / X.std(); cent = Zs.groupby(y).mean(); rows = []
    for c in X.index:
        s = int(y[c]); other = 1 - s; contrib = (Zs.loc[c] - cent.loc[other]) ** 2 - (Zs.loc[c] - cent.loc[s]) ** 2
        top = contrib.sort_values(ascending=False).head(2).index.tolist()
        rows.append({"country": c, "segment": s, "top_drivers": ", ".join(LABELS[t] for t in top), "p_segment1": d.loc[c, "p_segment1"], "silhouette": d.loc[c, "silhouette_sample"]})
    pc = pd.DataFrame(rows).set_index("country"); pc.to_csv(TAB / "country_explanations.csv")
    shap_done = False
    try:
        import shap
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(300, random_state=0).fit(X, y); sv = shap.TreeExplainer(rf).shap_values(X); sv = sv[1] if isinstance(sv, list) else sv[..., 1]
        shap.summary_plot(sv, X, feature_names=[LABELS[c] for c in SELECTED], show=False); plt.tight_layout(); plt.savefig(FIG / "shap_summary.png", dpi=140, bbox_inches="tight"); plt.close(); shap_done = True
    except Exception as e: print("SHAP skipped:", type(e).__name__)
    res = {"loo_accuracy_tree": acc_t, "loo_accuracy_logit": acc_l, "tree_rules": rules, "shap": shap_done}
    (ROOT / "reports/explain_summary.json").write_text(json.dumps(res, indent=2)); return eff, res, pimp, pc

if __name__ == "__main__":
    e, r, p, pc = main(); print(e.round(2)); print(r["loo_accuracy_tree"], r["loo_accuracy_logit"]); print(r["tree_rules"]); print(p.round(3)); print(pc.sort_values("silhouette").head(6).round(2))
