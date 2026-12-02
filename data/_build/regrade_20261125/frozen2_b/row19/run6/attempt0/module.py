import numpy as np
import pandas as pd

cols = ["GVKEY", "datadate", "fyear", "cogs", "xt", "revt", "ebitda"]
main = pd.read_parquet("/inputs/ccm_annual.parquet", columns=cols)
d1 = pd.read_parquet("/inputs/ccm_annual_d1.parquet", columns=cols)

d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
main = main.assign(_ord=np.arange(len(main)))
d1 = d1.assign(_ord=np.arange(len(d1)))
ann = pd.concat([main, d1], ignore_index=True)
ann["datadate"] = pd.to_datetime(ann["datadate"])
ann["_pri"] = np.where(ann["cogs"].notna(), 0, np.where(ann["xt"].notna(), 1, 2))
ann = ann.sort_values(["GVKEY", "fyear", "_pri", "datadate", "_ord"], kind="mergesort")

g = ann.groupby(["GVKEY", "fyear"], sort=False)
comb = g[["revt", "ebitda"]].first()          # first observed value per item
comb["datadate"] = g["datadate"].max()        # latest datadate
comb = comb.reset_index()

comb["avail"] = (comb["datadate"].dt.year * 12 + comb["datadate"].dt.month - 1 + 6).astype("int64")
# on equal availability keep the later fiscal year
comb = comb.sort_values(["GVKEY", "avail", "fyear"])
comb = comb.drop_duplicates(["GVKEY", "avail"], keep="last")
comb["value"] = np.where(
    comb["ebitda"] > 0, (comb["revt"] - comb["ebitda"]) / comb["ebitda"], np.nan
)
comb = comb[["GVKEY", "avail", "value"]].sort_values("avail").reset_index(drop=True)
comb["GVKEY"] = comb["GVKEY"].astype("int64")

link = pd.read_parquet("/inputs/link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"])
link["m"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype("int64")
link["out_date"] = link["date"] + pd.offsets.MonthEnd(0)
link["gk"] = link["gvkey"].astype("Int64")

has = link["gk"].notna()
res = link.loc[has, ["cusip", "out_date", "m", "gk"]].copy()
res["gk"] = res["gk"].astype("int64")
res["_i"] = np.arange(len(res))
res = res.sort_values("m")
mg = pd.merge_asof(
    res, comb.rename(columns={"GVKEY": "gk", "avail": "m"}).assign(avail=comb["avail"].values),
    on="m", by="gk", direction="backward",
)
ok = (mg["m"] >= mg["avail"]) & (mg["m"] <= mg["avail"] + 11)
mg["value"] = np.where(ok, mg["value"], np.nan)

out = link[["cusip", "out_date"]].copy()
out["value"] = np.nan
vals = pd.Series(mg["value"].values, index=mg["_i"].values).sort_index()
idx = np.flatnonzero(has.values)
v = out["value"].values.copy()
v[idx] = vals.values
out["value"] = v.astype("float64")
out = out.rename(columns={"out_date": "date"})
out["date"] = out["date"].astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"], keep="first")

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
