import os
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
acc["GVKEY"] = acc["GVKEY"].astype("int64")
acc["avail"] = (acc["_dd"].dt.year.astype("int64") * 12
                + acc["_dd"].dt.month.astype("int64") - 1 + 6).astype("int64")
debt = np.where(acc["dlc"].isna() & acc["dltt"].isna(), np.nan,
                acc["dlc"].fillna(0) + acc["dltt"].fillna(0))
eb = acc["ebitda"].where(acc["ebitda"] > 0)
acc["val"] = debt / eb
acc = acc.sort_values(["GVKEY", "avail", "fyear"])
acc = acc.drop_duplicates(["GVKEY", "avail"], keep="last")
acc = acc[["GVKEY", "avail", "val"]].sort_values("avail").reset_index(drop=True)

link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["date"] = d + pd.offsets.MonthEnd(0)
link["m"] = (d.dt.year.astype("int64") * 12 + d.dt.month.astype("int64") - 1).astype("int64")

has = link["gvkey"].notna()
left = link[has].copy()
left["GVKEY"] = left["gvkey"].astype("int64")
left = left[["cusip", "date", "m", "GVKEY"]].sort_values("m", kind="mergesort")
left_index = left.index.copy()
mg = pd.merge_asof(left.reset_index(drop=True), acc, left_on="m", right_on="avail",
                   by="GVKEY", direction="backward")
mg.loc[(mg["m"] - mg["avail"]) > 11, "val"] = np.nan

res = link[["cusip", "date"]].copy()
res["value"] = np.nan
res.loc[left_index, "value"] = mg["val"].values
res["value"] = res["value"].astype("float64")
res = res.drop_duplicates(["cusip", "date"], keep="first")

os.makedirs("/output", exist_ok=True)
res.to_parquet("/output/result.parquet", index=False)
