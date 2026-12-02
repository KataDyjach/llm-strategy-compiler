import numpy as np
import pandas as pd

INP = "/inputs/"

# ---------- quarterly data ----------
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq"]
q1 = pd.read_parquet(INP + "ccm_quarterly.parquet", columns=cols)
q2 = pd.read_parquet(INP + "ccm_quarterly_d1.parquet", columns=cols)
q = pd.concat([q1, q2], ignore_index=True)
q = q.rename(columns={"GVKEY": "gvkey"})
q["datadate"] = pd.to_datetime(q["datadate"])
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")

# restrict to linked firms
lk = pd.read_parquet(INP + "link.parquet", columns=["cusip", "date", "gvkey"])
lk = lk.dropna(subset=["gvkey"]).copy()
lk["gvkey"] = lk["gvkey"].astype("int64")
lk["cusip"] = lk["cusip"].astype(str).str.strip().str.upper()
q = q[q["gvkey"].isin(lk["gvkey"].unique())].copy()

# de-duplicate (gvkey, datadate): prefer complete rows with positive assets, then earliest rdq
q["complete"] = (q["saleq"].notna() & q["atq"].notna() & (q["atq"] > 0)).astype(int)
q = q.sort_values(["gvkey", "datadate", "complete", "rdq"],
                  ascending=[True, True, False, True], na_position="last")
q = q.drop_duplicates(["gvkey", "datadate"], keep="first")
q["pos"] = q["fyearq"] * 4 + q["fqtr"]
q = q.sort_values(["gvkey", "pos", "datadate"])
q = q.drop_duplicates(["gvkey", "pos"], keep="last")

q["ratio"] = np.where(q["atq"] > 0, q["saleq"] / q["atq"], np.nan)

# rolling std over up to 80 fiscal-quarter positions, min 10 observations
vol = np.full(len(q), np.nan)
gv = q["gvkey"].values
pos = q["pos"].values
ratio = q["ratio"].values
bounds = np.flatnonzero(np.r_[True, gv[1:] != gv[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    p = pos[a:b]
    r = ratio[a:b]
    span = p[-1] - p[0] + 1
    full = np.full(span, np.nan)
    full[p - p[0]] = r
    s = pd.Series(full).rolling(80, min_periods=10).std().values
    vol[a:b] = s[p - p[0]]
q["vol"] = vol

# usable month index
def midx(s):
    return s.dt.year * 12 + s.dt.month - 1

dm = midx(q["datadate"])
ok = q["rdq"].notna() & (q["rdq"] >= q["datadate"])
rm = midx(q["rdq"].fillna(pd.Timestamp("2000-01-01")))
q["m0"] = np.where(ok, rm, dm + 4).astype("int64")

# newest quarter dominates: a quarter is active until a later-datadate quarter becomes usable
q = q.sort_values(["gvkey", "datadate"]).reset_index(drop=True)
m0 = q["m0"].values
g = q["gvkey"].values
nxt = np.full(len(q), np.iinfo(np.int64).max, dtype="int64")
bounds = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
for a, b in zip(bounds[:-1], bounds[1:]):
    seg = m0[a:b]
    rc = np.minimum.accumulate(seg[::-1])[::-1]  # min over this and later
    nxt[a:b - 1] = rc[1:]
    nxt[b - 1] = np.iinfo(np.int64).max
end = np.minimum(m0 + 5, nxt - 1)

parts = []
vals = q["vol"].values
for k in range(6):
    mk = m0 + k
    sel = (mk <= end) & ~np.isnan(vals)
    parts.append(pd.DataFrame({"gvkey": g[sel], "mi": mk[sel], "value": vals[sel]}))
act = pd.concat(parts, ignore_index=True)
act = act.drop_duplicates(["gvkey", "mi"])

# ---------- map to bond-months ----------
lk["date"] = pd.to_datetime(lk["date"])
lk["mi"] = (lk["date"].dt.year * 12 + lk["date"].dt.month - 1).astype("int64")
lk["mend"] = (lk["date"] + pd.offsets.MonthEnd(0)).astype("datetime64[ns]")
out = lk.merge(act, on=["gvkey", "mi"], how="left")
out = out[["cusip", "mend", "value"]].rename(columns={"mend": "date"})
out = out.drop_duplicates(["cusip", "date"], keep="first")
out["value"] = out["value"].astype("float64")

import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
