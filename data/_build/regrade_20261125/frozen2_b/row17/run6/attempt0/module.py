import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- bond-month link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["date"] = pd.to_datetime(link["date"]).astype("datetime64[ns]")
link["gvkey"] = link["gvkey"].astype("Int64")
link["mdate"] = link["date"] + pd.offsets.MonthEnd(0)
link = link.drop_duplicates(["cusip", "mdate"]).reset_index(drop=True)
gv_needed = set(link["gvkey"].dropna().astype("int64").unique())

# ---------- quarterly records ----------
cols_main = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq", "cogsq"]
main = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols_main)
d1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols_main)
d1_gv = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_gv)]
q = pd.concat([main, d1], ignore_index=True)
q = q[q["GVKEY"].isin(gv_needed)]
q = q.dropna(subset=["datadate", "fyearq", "fqtr"]).copy()
q["order"] = np.arange(len(q))
q["prio"] = np.where(q["cogsq"].notna(), 0, 1)
q = q.sort_values(["GVKEY", "datadate", "prio", "order"], kind="mergesort")
q = q.groupby(["GVKEY", "datadate"], as_index=False, sort=False).first()
q["dd"] = pd.to_datetime(q["datadate"])
q["rd"] = pd.to_datetime(q["rdq"], errors="coerce")
q["idx"] = (4 * q["fyearq"] + q["fqtr"]).astype("int64")
q["ratio"] = np.where((q["atq"].notna()) & (q["atq"] != 0), q["saleq"] / q["atq"].where(q["atq"] != 0), np.nan)
q["ratio"] = q["ratio"].replace([np.inf, -np.inf], np.nan)
q = q.sort_values(["GVKEY", "idx", "dd"], kind="mergesort").reset_index(drop=True)

# usable month
ddm = q["dd"].dt.year * 12 + q["dd"].dt.month - 1
rdm = q["rd"].dt.year * 12 + q["rd"].dt.month - 1
ok = q["rd"].notna() & (q["rd"] >= q["dd"])
q["um"] = np.where(ok, rdm, ddm + 4).astype("int64")

# ---------- volatility per gvkey ----------
vals = np.full(len(q), np.nan)
poss = np.zeros(len(q), dtype="int64")
gv = q["GVKEY"].values
idxv = q["idx"].values
ratv = q["ratio"].values
bounds = np.flatnonzero(np.r_[True, gv[1:] != gv[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    idx = idxv[a:b]
    n = b - a
    ar = np.arange(n)
    pos = np.maximum.accumulate(idx - ar) + ar
    poss[a:b] = pos
    p0 = pos[0]
    dense = np.full(pos[-1] - p0 + 1, np.nan)
    dense[pos - p0] = ratv[a:b]
    s = pd.Series(dense)
    sd = s.rolling(80, min_periods=10).std()
    vol = sd.rolling(4, min_periods=4).mean().shift(1)
    vals[a:b] = vol.values[pos - p0]
q["pos"] = poss
q["val"] = vals

# ---------- newest usable quarter frontier ----------
f = q[["GVKEY", "um", "pos", "val"]].sort_values(["GVKEY", "um", "pos"], kind="mergesort")
f = f.groupby(["GVKEY", "um"], as_index=False).last()
f = f.sort_values(["GVKEY", "um"], kind="mergesort")
cm = f.groupby("GVKEY")["pos"].cummax()
prev = cm.groupby(f["GVKEY"]).shift(1)
f = f[prev.isna() | (f["pos"] > prev)].copy()
f = f.sort_values("um", kind="mergesort").reset_index(drop=True)
f = f.rename(columns={"GVKEY": "gvkey", "val": "value"})

# ---------- map to bond months ----------
link["mon"] = (link["mdate"].dt.year * 12 + link["mdate"].dt.month - 1).astype("int64")
has = link["gvkey"].notna()
left = link.loc[has, ["cusip", "mdate", "mon", "gvkey"]].copy()
left["gvkey"] = left["gvkey"].astype("int64")
left = left.sort_values("mon", kind="mergesort")
m = pd.merge_asof(left, f[["gvkey", "um", "value"]], left_on="mon", right_on="um",
                  by="gvkey", direction="backward")
m.loc[m["mon"] > m["um"] + 5, "value"] = np.nan
m.loc[m["um"].isna(), "value"] = np.nan

out = link[["cusip", "mdate"]].merge(m[["cusip", "mdate", "value"]], on=["cusip", "mdate"], how="left")
out = out.rename(columns={"mdate": "date"})
out["value"] = out["value"].astype("float64")
out["date"] = out["date"].astype("datetime64[ns]")
out = out.drop_duplicates(["cusip", "date"])

import os
os.makedirs("/output", exist_ok=True)
out[["cusip", "date", "value"]].to_parquet("/output/result.parquet", index=False)
