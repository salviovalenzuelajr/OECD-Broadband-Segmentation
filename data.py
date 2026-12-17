"""Robust loading and tidying of the OECD Broadband Portal extract."""
import re
import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/Broadband-Dataset.csv"

# Region / income groups were added by the author for the fairness audit; they are NOT in the raw file.
REGION = {**{c: "Europe" for c in "AUT BEL CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ITA LVA LTU LUX NLD NOR POL PRT SVK SVN ESP SWE CHE GBR".split()},
          **{c: "Americas" for c in "CAN MEX USA CHL COL".split()},
          **{c: "Asia-Pacific & Middle East" for c in "AUS JPN KOR NZL ISR TUR".split()}}
UPPER_MIDDLE_INCOME = {"COL", "MEX", "TUR"}   # World Bank classification (approximate, author-added)

def load_long(path=RAW):
    """Read the semicolon file. Handles the BOM, a trailing comma on every row and a padded header name."""
    df = pd.read_csv(path, sep=";", engine="python", encoding="utf-8-sig", dtype=str)
    df.columns = [c.strip().rstrip(",") for c in df.columns]
    for c in df.columns:
        df[c] = df[c].str.strip().str.rstrip(",").str.strip()
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return df

def audit_raw(df):
    return {"rows": len(df), "countries": int(df[df.location != "OECD"].location.nunique()), "variables": int(df.VAR.nunique()),
            "periods": sorted(df.time.unique().tolist()), "missing_values": int(df.value.isna().sum()),
            "duplicate_keys": int(df.duplicated(["location", "VAR", "time"]).sum()),
            "rows_missing_unit": int(df.Unit_Code.isna().sum())}

def to_wide(df, variables=None, period=None):
    d = df[df.location != "OECD"]                     # OECD row is an aggregate, not a country
    if variables is not None: d = d[d.VAR.isin(variables)]
    if period is not None: d = d[d.time == period]
    return d.pivot_table(index="location", columns=["VAR", "time"] if period is None else "VAR", values="value")
