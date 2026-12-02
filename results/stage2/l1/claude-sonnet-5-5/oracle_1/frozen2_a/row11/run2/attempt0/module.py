import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]") + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "date"]).reset_index(drop=True)
link["midx"] = link["date"].dt.year * 12 + link["date"].dt.month

# ---------- annual accounts ----------
cols = ["GVKEY", "LINKPRIM", "datadate", "dlc", "dltt"]
a = pd.read_parquet(IN + "ccm_annual.parquet", columns=cols)
a["cur"] = "USD"
d = pd.read_parquet(IN + "ccm_annual_d1.parquet", columns=cols + ["curncd"])
d["cur"] = d["curncd"].fillna("CAD")
d = d.drop(columns=["curncd"])
ann = pd.concat([a, d], ignore_index=True)
ann["datadate"] = pd.to_datetime(ann["datadate"]) + pd.offsets.MonthEnd(0)

# pick one row per (gvkey, datadate): most complete, then link priority
prio = {"P": 0, "C": 1, "J": 2, "N": 3}
ann["pr"] = ann["LINKPRIM"].map(prio).fillna(9)
ann["nn"] = ann[["dlc", "dltt"]].notna().sum(axis=1)
ann = ann.sort_values(["GVKEY", "datadate", "nn", "pr"], ascending=[True, True, False, True])
ann = ann.drop_duplicates(["GVKEY", "datadate"], keep="first").copy()

# total debt
ann["debt"] = ann[["dlc", "dltt"]].sum(axis=1, min_count=1)

# FX to USD (rate at fiscal year end)
fx = pd.read_parquet(IN + "fx_monthly.parquet", columns=["datadate", "tocurm", "exratm"])
fx["datadate"] = pd.to_datetime(fx["datadate"]) + pd.offsets.MonthEnd(0)
fx = fx.drop_duplicates(["datadate", "tocurm"])
piv = fx.pivot(index="datadate", columns="tocurm", values="exratm").sort_index()
usd_per = {}
for c in ann["cur"].unique():
    if c == "USD":
        continue
    if c in piv.columns and "USD" in piv.columns:
        r = (piv["USD"] / piv[c]).dropna()
        usd_per[c] = r
ann["fxr"] = 1.0
for c, r in usd_per.items():
    m = ann["cur"] == c
    rr = r.reindex(r.index.union(ann.loc[m, "datadate"].unique())).sort_index().ffill()
    ann.loc[m, "fxr"] = rr.reindex(ann.loc[m, "datadate"]).values
ann.loc[(ann["cur"] != "USD") & ~ann["cur"].isin(usd_per.keys()), "fxr"] = np.nan
ann["debt"] = ann["debt"] * ann["fxr"]

ann["start"] = ann["datadate"].dt.year * 12 + ann["datadate"].dt.month + 6
ann = ann[["GVKEY", "start", "debt"]].sort_values("start")

# ---------- as-of match ----------
L = link[link["gvkey"].notna()].copy()
L["gvkey"] = L["gvkey"].astype("int64")
L = L.sort_values("midx")
res = pd.merge_asof(L[["cusip", "date", "gvkey", "midx"]], ann,
                    left_on="midx", right_on="start",
                    left_by="gvkey", right_by="GVKEY", direction="backward")
ok = (res["midx"] - res["start"]) <= 11
res["value"] = np.where(ok, res["debt"], np.nan)

out = link[["cusip", "date"]].merge(res[["cusip", "date", "value"]], on=["cusip", "date"], how="left")
out["value"] = out["value"].astype("float64")
out["cusip"] = out["cusip"].astype(str)
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
