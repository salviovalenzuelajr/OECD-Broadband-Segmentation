"""Feature engineering: one row per country, built from the 2020-Q2 snapshot plus 2018-Q2 -> 2020-Q2 changes."""
import numpy as np
import pandas as pd
from .data import ROOT, load_long, to_wide, REGION, UPPER_MIDDLE_INCOME

CORE = ["fixed_per100", "dsl_share", "cable_share", "fibre_share", "wireless_per100",
        "d_fixed_per100", "d_fibre_per100", "d_wireless_per100"]
LABELS = {"fixed_per100": "Fixed broadband subs per 100", "dsl_share": "DSL share of fixed", "cable_share": "Cable share of fixed",
          "fibre_share": "Fibre share of fixed", "wireless_per100": "Wireless broadband subs per 100",
          "d_fixed_per100": "Change in fixed per 100 (2018Q2-2020Q2)", "d_fibre_per100": "Change in fibre per 100",
          "d_wireless_per100": "Change in wireless per 100"}

def impute_technology(w):
    """Technology split: if exactly one fixed technology is missing, fill it with the residual of the reported total
    (never below 0). If all are missing (Poland) leave NaN for model-based imputation and flag the row."""
    w = w.copy(); techs = ["BB-P100-DSL", "BB-P100-CAB", "BB-P100-FIB", "BB-P100-OTH"]
    w["tech_imputed"] = 0
    for i, row in w.iterrows():
        miss = [t for t in techs if pd.isna(row[t])]
        if len(miss) == 1 and miss[0] != "BB-P100-OTH":
            w.loc[i, miss[0]] = max(0.0, row["BB-P100-TOT"] - row[[t for t in techs if t != miss[0]]].fillna(0).sum()); w.loc[i, "tech_imputed"] = 1
        elif len(miss) >= 3:
            w.loc[i, "tech_imputed"] = 2
    return w

def build(long=None):
    long = long if long is not None else load_long()
    now = impute_technology(to_wide(long, period="2020-Q2")); then = to_wide(long, period="2018-Q2")
    f = pd.DataFrame(index=now.index)
    tot = now["BB-P100-TOT"]
    f["fixed_per100"] = tot
    f["dsl_share"] = now["BB-P100-DSL"] / tot; f["cable_share"] = now["BB-P100-CAB"] / tot; f["fibre_share"] = now["BB-P100-FIB"] / tot
    f["wireless_per100"] = now["BBW-P100-TOT"]
    f["d_fixed_per100"] = tot - then["BB-P100-TOT"]; f["d_fibre_per100"] = now["BB-P100-FIB"] - then["BB-P100-FIB"]
    f["d_wireless_per100"] = now["BBW-P100-TOT"] - then["BBW-P100-TOT"]
    ctx = pd.DataFrame(index=now.index)                  # context variables: profiled / audited, NOT clustered
    ctx["population_m"] = now["BB-SUBS-TOT"] / now["BB-P100-TOT"] / 1e4
    ctx["m2m_per100"] = now["BB-P100-M2M"]
    ctx["region"] = [REGION.get(c, "Other") for c in now.index]
    ctx["income_group"] = ["Upper-middle" if c in UPPER_MIDDLE_INCOME else "High" for c in now.index]
    ctx["pop_tier"] = pd.qcut(ctx["population_m"], 3, labels=["Small", "Medium", "Large"]).astype(str)
    ctx["tech_imputed"] = now["tech_imputed"]
    ctx["missing_core_features"] = f.isna().sum(axis=1)
    return f, ctx
