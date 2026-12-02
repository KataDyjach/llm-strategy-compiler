import numpy as np
import pandas as pd

ITEMS = ["at", "ceq", "che", "cogs", "dlc", "dltt", "invt", "lt", "mib",
         "pstk", "pstkl", "pstkrv", "seq", "xt"]


def mnum(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()          # first non-null per item, in sorted order
    out["datadate"] = g["_dd"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear"] + ITEMS
    main_a = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
    d1_a = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d1_a["GVKEY"].unique())
    main_a = main_a[~main_a["GVKEY"].isin(d1_keys)]
    ann = pd.concat([combine(main_a), combine(d1_a)], ignore_index=True)

    pref = ann["pstkrv"].fillna(ann["pstkl"]).fillna(ann["pstk"]).fillna(0.0)
    be_inc = ann["seq"].fillna(ann["ceq"] + pref).fillna(ann["at"] - ann["lt"])
    be_exc = (ann["seq"] - pref).fillna(ann["ceq"]).fillna(ann["at"] - ann["lt"] - pref)
    debt = ann["dlc"].fillna(0) + ann["dltt"].fillna(0)
    debt = debt.where(ann["dlc"].notna() | ann["dltt"].notna())
    num = (be_inc + debt + ann["mib"].fillna(0) - ann["che"] - ann["invt"].fillna(0))
    lev = (num / be_exc).where(be_exc > 0)
    ann["lev"] = lev.replace([np.inf, -np.inf], np.nan)
    ann["_dm"] = mnum(ann["datadate"])
    ann["_dd"] = ann["_dm"]

    # expand each record to its 12 usable months
    parts = []
    base = ann[["GVKEY", "fyear", "_dm", "lev"]]
    for k in range(12):
        t = base.copy()
        t["m"] = t["_dm"] + 6 + k
        parts.append(t)
    ex = pd.concat(parts, ignore_index=True)
    ex = ex.sort_values(["GVKEY", "m", "_dm", "fyear"], kind="mergesort")
    ex = ex.drop_duplicates(["GVKEY", "m"], keep="last")
    ex = ex[["GVKEY", "m", "lev"]].rename(columns={"GVKEY": "gvkey"})
    ex["gvkey"] = ex["gvkey"].astype("int64")

    link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
    d = pd.to_datetime(link["date"])
    link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
    link["date"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
    link = link.drop_duplicates(["cusip", "date"], keep="first")
    has = link["gvkey"].notna()
    link["gvkey"] = link["gvkey"].astype("Int64")
    left = link[has].copy()
    left["gvkey"] = left["gvkey"].astype("int64")
    left = left.merge(ex, on=["gvkey", "m"], how="left")
    res = link[~has][["cusip", "date"]].copy()
    res["value"] = np.nan
    res2 = left[["cusip", "date", "lev"]].rename(columns={"lev": "value"})
    out = pd.concat([res2, res], ignore_index=True)
    out["value"] = out["value"].astype("float64")
    out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
    out = out.drop_duplicates(["cusip", "date"])
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
