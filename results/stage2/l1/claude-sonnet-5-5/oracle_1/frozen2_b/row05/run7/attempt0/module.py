import numpy as np
import pandas as pd

IN = "/inputs/"

def combine(df):
    df = df.copy()
    df["_ord"] = np.arange(len(df))
    df["_dd"] = pd.to_datetime(df["datadate"])
    df["_pri"] = np.where(df["cogs"].notna(), 0, np.where(df["xt"].notna(), 1, 2))
    df = df.sort_values(["GVKEY", "fyear", "_pri", "_dd", "_ord"], kind="mergesort")
    g = df.groupby(["GVKEY", "fyear"], sort=False)
    out = g[["dlc", "dltt", "ebitda"]].first()  # first non-null per item
    out["_dd"] = g["_dd"].max()
    return out.reset_index()

cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "dlc", "dltt", "ebitda"]
main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols)
main = main[~main["GVKEY"].isin(set(d1["GVKEY"].unique()))]

acc = pd.concat([combine(main), combine(d1)], ignore_index=True)
acc["avail"] = acc["_dd"].dt.year * 12 + acc["_dd"].dt.month - 1 + 6
debt = np.where(acc["dlc"].isna() & acc["dltt"].isna(), np.nan,
                acc["dlc"].fillna(0) + acc["dltt"].fillna(0))
acc["val"] = np.where(acc["ebitda"] > 0, debt / acc["ebitda"].where(acc["ebitda"] > 0), np.nan)
acc = acc.sort_values(["GVKEY", "avail", "fyear"])
acc = acc.drop_duplicates(["GVKEY", "avail"], keep="last")
acc = acc[["GVKEY", "avail", "val"]].sort_values("avail").reset_index(drop=True)

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["date"] = d + pd.offsets.MonthEnd(0)
link["m"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["gvkey"] = link["gvkey"].astype("Int64")

has = link["gvkey"].notna()
left = link[has].copy()
left["GVKEY"] = left["gvkey"].astype("int64")
left = left.sort_values("m")
mg = pd.merge_asof(left, acc, left_on="m", right_on="avail", by="GVKEY", direction="backward")
mg.loc[(mg["m"] - mg["avail"]) > 11, "val"] = np.nan

res = link[["cusip", "date"]].copy()
res["value"] = np.nan
val = pd.Series(mg["val"].values, index=left.index[np.argsort(left["m"].values, kind="stable")]) \
    if False else None
mg_idx = left.index  # sorted order of left
res.loc[mg_idx, "value"] = mg["val"].values
res["value"] = res["value"].astype("float64")
res = res.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
