import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
d = pd.to_datetime(link["date"])
link["date"] = d + pd.offsets.MonthEnd(0)
link["mord"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["gvkey"] = link["gvkey"].astype("Int64")

# ---------- quarterly data ----------
cols_main = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
q1 = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols_main)
q2 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols_main)
q = pd.concat([q1, q2], ignore_index=True)
q = q.rename(columns={"GVKEY": "gvkey"})
q["gvkey"] = q["gvkey"].astype("int64")
q["datadate"] = pd.to_datetime(q["datadate"])
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")

# keep only firms present in the link
gv = link["gvkey"].dropna().unique().astype("int64")
q = q[q["gvkey"].isin(gv)].copy()

# one row per (gvkey, datadate): prefer rows with complete data
q["complete"] = q["atq"].notna().astype(int) + q["saleq"].notna().astype(int)
q = q.sort_values(["gvkey", "datadate", "complete", "rdq"],
                  ascending=[True, True, False, True])
q = q.drop_duplicates(["gvkey", "datadate"], keep="first")

q["ratio"] = np.where(q["atq"] > 0, q["saleq"] / q["atq"], np.nan)
q["pos"] = q["fyearq"].astype("int64") * 4 + q["fqtr"].astype("int64")

# one row per fiscal position: keep latest datadate
q = q.sort_values(["gvkey", "pos", "datadate"]).drop_duplicates(["gvkey", "pos"], keep="last")

# rolling std over up to 80 fiscal-quarter positions, min 10 observations
vol = np.full(len(q), np.nan)
gvk = q["gvkey"].values
pos = q["pos"].values
ratio = q["ratio"].values
bounds = np.flatnonzero(np.r_[True, gvk[1:] != gvk[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    p = pos[a:b]
    r = ratio[a:b]
    full = np.full(p[-1] - p[0] + 1, np.nan)
    full[p - p[0]] = r
    s = pd.Series(full).rolling(80, min_periods=10).std().values
    vol[a:b] = s[p - p[0]]
q["vol"] = vol

# usable month
dd = q["datadate"]
dmord = dd.dt.year * 12 + dd.dt.month - 1
rd = q["rdq"]
rok = rd.notna() & (rd >= dd)
rmord = rd.dt.year * 12 + rd.dt.month - 1
q["umord"] = np.where(rok, rmord, dmord + 4).astype("int64")
q["qord"] = dd.map(pd.Timestamp.toordinal).astype("int64")

# for each gvkey, cumulative max of quarter-end among quarters usable by month m
qs = q.sort_values(["gvkey", "umord", "qord"]).copy()
qs["cmax"] = qs.groupby("gvkey")["qord"].cummax()
qs = qs[["gvkey", "umord", "cmax"]]
# keep last row per (gvkey, umord) (largest cmax)
qs = qs.drop_duplicates(["gvkey", "umord"], keep="last")

obs = link.loc[link["gvkey"].notna(), ["cusip", "date", "mord", "gvkey"]].copy()
obs["gvkey"] = obs["gvkey"].astype("int64")
obs["idx"] = np.arange(len(obs))
obs = obs.sort_values("mord")
qs = qs.sort_values("umord")
m = pd.merge_asof(obs, qs, left_on="mord", right_on="umord", by="gvkey",
                  direction="backward")
m = m.merge(q[["gvkey", "qord", "umord", "vol"]].rename(columns={"umord": "q_um"}),
            left_on=["gvkey", "cmax"], right_on=["gvkey", "qord"], how="left")
age = m["mord"] - m["q_um"]
m["value"] = np.where((age >= 0) & (age <= 5), m["vol"], np.nan)

res = m[["idx", "value"]].sort_values("idx")
out = obs.sort_values("idx")[["cusip", "date"]].reset_index(drop=True)
out["value"] = res["value"].values.astype("float64")

# add bonds with no link (missing value)
nolink = link.loc[link["gvkey"].isna(), ["cusip", "date"]].copy()
nolink["value"] = np.nan
out = pd.concat([out, nolink], ignore_index=True)
out = out.drop_duplicates(["cusip", "date"], keep="first")
out["date"] = pd.to_datetime(out["date"]).astype("datetime64[ns]")
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
