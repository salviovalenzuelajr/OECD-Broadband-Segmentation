# OECD Broadband Market Segmentation (AI/ML Capstone)

**Author:** Salvio L. Valenzuela Jr. | AIM 2026 AI & ML Course

Unsupervised segmentation of 37 OECD countries by fixed and wireless broadband profile (OECD Broadband Portal extract, 2018-Q2 to 2020-Q2).

## Quick start
```bash
pip install -r requirements.txt
bash run_all.sh                      # EDA, clustering, explainability, fairness audit, tests
jupyter notebook notebooks/01_end_to_end_broadband_segmentation.ipynb
uvicorn app.main:app --reload        # optional local API (needs fastapi, uvicorn)
```

## Structure
`src/` code | `notebooks/` end-to-end notebook | `data/raw/` source file | `models/` saved segmenter | `reports/` tables, figures, JSON summaries | `tests/` | `app/` optional API

## Method in brief
Parse messy semicolon file -> country-level features (2020-Q2 levels, technology mix, 2018-Q2 to 2020-Q2 changes) -> correlation filter + KNN imputation -> compare K-Means, hierarchical and DBSCAN (silhouette, Davies-Bouldin, Calinski-Harabasz, subsample stability) -> explain with effect sizes and surrogate models -> bias audit by region, income group and country size.

## Honest limitations
Only 37 countries and one two-year window. Cluster structure is weak (silhouette about 0.22) though the two-segment split is stable. Region and income groups were added by the author and are not in the source file. Business figures are illustrative.
