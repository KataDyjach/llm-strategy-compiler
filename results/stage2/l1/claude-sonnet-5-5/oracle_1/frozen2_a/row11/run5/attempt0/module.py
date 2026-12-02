import numpy as np
import pandas as pd

IN = "/inputs/"

def per(s):
    d = pd.to_datetime(s)
    return (d.dt.year * 12 + d.dt.month - 1).astype("int64")

# ---------- annual accounts ----------
cols_m = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
a_main = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols_m)
a_main["cur"] = "USD"
a_d1 = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols_m + ["curncd"])
a_d1["cur"] = a_d1["curncd"].fillna("CAD")
a_d1 = a_d1.drop(columns="curncd")
a = pd.concat([a_main, a_d1], ignore_index=True)

# priority for duplicate resolution: primary links first
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
a["prio"] = a["LINKPRIM"].map(prio).fillna(4)
a["nn"] = a[["dlc", "dltt"]].notna().sum(axis=1)
a = a.sort_values(["GVKEY", "datadate", "nn", "prio"], ascending=[True, True, False, True], kind="mergesort")
# coalesce per column in priority order within (GVKEY, datadate)
g = a.groupby(["GVKEY", "datadate"], sort=False)
a1 = g.agg(dlc=("dlc", "first"), dltt=("dltt", "first"), cur=("cur", "first")).reset_index()

debt = a1[["dlc", "dltt"]].sum(axis=1, min_count=1)  # missing component treated as 0 if other present
a1["debt"] = debt

# FX conversion to USD
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["p"] = per(fx["datadate"])
fx = fx[fx["tocurm"].isin(["USD", "CAD"])]
fxp = fx.pivot_table(index="p", columns="tocurm", values="exratm", aggfunc="last").sort_index()
fxp["usd_per_cad"] = fxp["USD"] / fxp["CAD"]
fxp = fxp[["usd_per_cad"]].dropna().reset_index()

a1["p"] = per(a1["datadate"])
a1 = a1.sort_values("p")
cad = a1["cur"] == "CAD"
if cad.any():
    sub = a1.loc[cad, ["p"]].copy()
    sub["idx"] = sub.index
    m = pd.merge_asof(sub.sort_values("p"), fxp.sort_values("p"), on="p", direction="backward")
    rate = pd.Series(m["usd_per_cad"].values, index=m["idx"].values)
    a1.loc[cad, "debt"] = a1.loc[cad, "debt"] * rate.reindex(a1.loc[cad].index).values
other = ~cad & (a1["cur"] != "USD")
a1.loc[other, "debt"] = np.nan

a1["start"] = a1["p"] + 6
ann = a1[["GVKEY", "start", "debt"]].rename(columns={"GVKEY": "gvkey"})
ann["gvkey"] = ann["gvkey"].astype("int64")
ann["start"] = ann["start"].astype("int64")
ann = ann.sort_values(["start", "gvkey"]).reset_index(drop=True)
# record the start key for validity check
ann["start_k"] = ann["start"]

# ---------- bond-month panel ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["p"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["mend"] = (d.dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]")
link["rid"] = np.arange(len(link))

has = link["gvkey"].notna()
L = link.loc[has, ["rid", "gvkey", "p"]].copy()
L["gvkey"] = L["gvkey"].astype("int64")
L = L.sort_values("p")
M = pd.merge_asof(L, ann, left_on="p", right_on="start", by="gvkey", direction="backward")
ok = (M["p"] - M["start_k"]) <= 11
M["value"] = np.where(ok, M["debt"], np.nan)

link["value"] = np.nan
link.loc[M["rid"].values, "value"] = M["value"].values

out = link[["cusip", "mend", "value"]].rename(columns={"mend": "date"})
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"], keep="first")
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
