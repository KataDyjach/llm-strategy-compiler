import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["cusip"] = link["cusip"].astype(str).str.strip().str.upper()
link["gvkey"] = link["gvkey"].astype("Int64")
d = pd.to_datetime(link["date"])
link["midx"] = (d.dt.year * 12 + d.dt.month - 1).astype("int64")
link["date_out"] = (d + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
gv_needed = set(link["gvkey"].dropna().astype("int64").unique())

# ---------- quarterly ----------
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "cogsq", "saleq"]
main = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols)
d1_g = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_g)]
q = pd.concat([main, d1], ignore_index=True)
q = q[q["GVKEY"].isin(gv_needed)]
q["ord"] = np.arange(len(q))
q = q[q["datadate"].notna() & q["fyearq"].notna() & q["fqtr"].notna()]
q["nocogs"] = q["cogsq"].isna()
q = q.sort_values(["GVKEY", "datadate", "nocogs", "ord"], kind="mergesort")
keys = ["GVKEY", "datadate"]
g = q.groupby(keys, sort=False)
comb = g[["saleq", "atq", "rdq"]].first()
fy = g[["fyearq", "fqtr"]].nth(0) if False else q.drop_duplicates(keys)[keys + ["fyearq", "fqtr"]].set_index(keys)
comb = comb.join(fy).reset_index()
comb["dd"] = pd.to_datetime(comb["datadate"], errors="coerce")
comb["rd"] = pd.to_datetime(comb["rdq"], errors="coerce")
comb = comb[comb["dd"].notna()]
comb["idx"] = 4 * comb["fyearq"].astype("int64") + comb["fqtr"].astype("int64")
comb = comb.sort_values(["GVKEY", "idx", "dd"], kind="mergesort").reset_index(drop=True)

atq = comb["atq"].where(comb["atq"] != 0)
comb["ratio"] = (comb["saleq"] / atq).replace([np.inf, -np.inf], np.nan)

# position: idx plus cumulative duplicates of fiscal label
same = (comb["GVKEY"].values[1:] == comb["GVKEY"].values[:-1]) & (comb["idx"].values[1:] == comb["idx"].values[:-1])
extra = np.concatenate([[0], same.astype(int)])
comb["extra"] = extra
comb["pos"] = comb["idx"] + comb.groupby("GVKEY")["extra"].cumsum()

# ---------- rolling stats ----------
gv = comb["GVKEY"].values
pos = comb["pos"].values.astype("int64")
ratio = comb["ratio"].values
bounds = np.flatnonzero(np.concatenate([[True], gv[1:] != gv[:-1], [True]]))
val = np.full(len(comb), np.nan)
for a, b in zip(bounds[:-1], bounds[1:]):
    p = pos[a:b]
    pmin = p.min()
    L = p.max() - pmin + 1
    arr = np.full(L, np.nan)
    arr[p - pmin] = ratio[a:b]
    s = pd.Series(arr).rolling(80, min_periods=10).std()
    av = s.shift(1).rolling(4, min_periods=4).mean().values
    val[a:b] = av[p - pmin]
comb["val"] = val

# ---------- usability ----------
dd = comb["dd"]
rd = comb["rd"]
use_rd = rd.notna() & (rd >= dd)
dd_m = dd.dt.year * 12 + dd.dt.month - 1
rd_m = rd.dt.year * 12 + rd.dt.month - 1
comb["first"] = np.where(use_rd, rd_m, dd_m + 4).astype("int64")

# comb is sorted by (GVKEY, idx, dd): blocked_from = min first over later records
rev = comb.iloc[::-1]
cm = rev.groupby("GVKEY")["first"].cummin()
blocked = cm.groupby(rev["GVKEY"]).shift(1).iloc[::-1]
blocked = blocked.reindex(comb.index)
BIG = 10**9
comb["end"] = np.minimum(comb["first"] + 5, blocked.fillna(BIG) - 1).astype("int64")

parts = []
for k in range(6):
    m = comb["first"] + k
    ok = m <= comb["end"]
    parts.append(pd.DataFrame({"gvkey": comb.loc[ok, "GVKEY"].values,
                               "midx": m[ok].values,
                               "value": comb.loc[ok, "val"].values}))
exp = pd.concat(parts, ignore_index=True).drop_duplicates(["gvkey", "midx"])

# ---------- merge to panel ----------
link["gk"] = link["gvkey"].astype("float64")
exp["gk"] = exp["gvkey"].astype("float64")
res = link.merge(exp[["gk", "midx", "value"]], on=["gk", "midx"], how="left")
out = res[["cusip", "date_out", "value"]].rename(columns={"date_out": "date"})
out["value"] = out["value"].astype("float64")
out = out.drop_duplicates(["cusip", "date"])
out["date"] = out["date"].astype("datetime64[ns]")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
