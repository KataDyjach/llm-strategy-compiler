import numpy as np
import pandas as pd

ITEMS = ["dlc", "dltt", "ebitda"]


def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df["datadate"] = pd.to_datetime(df["datadate"])
    df = df.sort_values(["GVKEY", "fyear", "_pri", "datadate", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[ITEMS].first()  # first observed (non-null) value per item
    out["datadate"] = g["datadate"].max()
    return out.reset_index()


def main():
    cols = ["GVKEY", "datadate", "fyear", "cogs", "xt"] + ITEMS
    m = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
    d = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)
    d1_keys = set(d["GVKEY"].unique())
    m = m[~m["GVKEY"].isin(d1_keys)]
    ann = pd.concat([combine(m), combine(d)], ignore_index=True)

    dd = ann["datadate"]
    ann["avail"] = dd.dt.year * 12 + dd.dt.month - 1 + 6
    debt = ann["dlc"].fillna(0) + ann["dltt"].fillna(0)
    debt = debt.where(ann["dlc"].notna() | ann["dltt"].notna())
    eb = ann["ebitda"]
    ann["val"] = np.where(eb > 0, debt / eb.where(eb > 0), np.nan)
    ann = ann[["GVKEY", "fyear", "avail", "val"]]

    # expand each fiscal year over its 12 usable months
    rep = pd.concat([ann.assign(m=ann["avail"] + k) for k in range(12)], ignore_index=True)
    rep = rep.sort_values(["GVKEY", "m", "avail", "fyear"], kind="mergesort")
    rep = rep.drop_duplicates(["GVKEY", "m"], keep="last")  # latest availability, then later fiscal year
    rep = rep[["GVKEY", "m", "val"]]

    lk = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
    lk["date"] = pd.to_datetime(lk["date"]).dt.to_period("M").dt.to_timestamp("M")
    lk["m"] = lk["date"].dt.year * 12 + lk["date"].dt.month - 1
    lk["key"] = lk["cusip"].astype(str).str.strip().str.upper()
    lk = lk.drop_duplicates(["key", "date"], keep="first")
    has = lk["gvkey"].notna()
    lk["GVKEY"] = lk["gvkey"].astype("Int64")
    a = lk[has].merge(rep.assign(GVKEY=rep["GVKEY"].astype("Int64")), on=["GVKEY", "m"], how="left")
    b = lk[~has].copy()
    b["val"] = np.nan
    res = pd.concat([a, b], ignore_index=True)
    out = pd.DataFrame({
        "cusip": res["cusip"].astype(str),
        "date": pd.to_datetime(res["date"]),
        "value": res["val"].astype("float64"),
    })
    import os
    os.makedirs("/output", exist_ok=True)
    out.to_parquet("/output/result.parquet", index=False)


main()
