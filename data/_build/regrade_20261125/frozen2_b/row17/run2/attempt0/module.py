import numpy as np
import pandas as pd

IN = "/inputs/"

# ---------- quarterly history ----------
cols = ["GVKEY", "datadate", "fyearq", "fqtr", "rdq", "atq", "saleq", "cogsq"]
main = pd.read_parquet(IN + "ccm_quarterly.parquet", columns=cols)
d1 = pd.read_parquet(IN + "ccm_quarterly_d1.parquet", columns=cols)
d1_keys = set(d1["GVKEY"].unique())
main = main[~main["GVKEY"].isin(d1_keys)]
q = pd.concat([main, d1], ignore_index=True)
del main, d1

q["datadate"] = pd.to_datetime(q["datadate"], errors="coerce")
q["rdq"] = pd.to_datetime(q["rdq"], errors="coerce")
q = q[q["datadate"].notna() & q["fyearq"].notna() & q["fqtr"].notna()].copy()
q["_ord"] = np.arange(len(q))
q["_pri"] = np.where(q["cogsq"].notna(), 0, 1)
q = q.sort_values(["_pri", "_ord"], kind="stable")

g = q.groupby(["GVKEY", "datadate"], sort=False)
comb = g[["rdq", "atq", "saleq"]].first()          # first observed value per item
fy = g[["fyearq", "fqtr"]].head(1)                  # not used directly; use nth below
first_rec = g[["fyearq", "fqtr"]].nth(0)
first_rec = q.loc[first_rec.index, ["GVKEY", "datadate", "fyearq", "fqtr"]].set_index(["GVKEY", "datadate"])
comb = comb.join(first_rec).reset_index()
comb["idx"] = (4 * comb["fyearq"] + comb["fqtr"]).astype(np.int64)
comb = comb.sort_values(["GVKEY", "idx", "datadate"], kind="stable").reset_index(drop=True)

comb["ratio"] = np.where(comb["atq"].notna() & (comb["atq"] != 0) & comb["saleq"].notna(),
                         comb["saleq"] / comb["atq"].where(comb["atq"] != 0), np.nan)

# usable date
qe = comb["datadate"]
plus4 = qe + pd.DateOffset(months=4)
use_rdq = comb["rdq"].notna() & (comb["rdq"] >= qe)
usable = pd.Series(np.where(use_rdq, comb["rdq"], plus4), index=comb.index)
usable = pd.to_datetime(usable)
comb["fm"] = (usable.dt.year * 12 + usable.dt.month - 1).astype(np.int64)

# ---------- link ----------
link = pd.read_parquet(IN + "link.parquet", columns=["cusip", "date", "gvkey"])
link["mon"] = (link["date"].dt.year * 12 + link["date"].dt.month - 1).astype(np.int64)
link["gv"] = link["gvkey"].astype("float64")
need = link.loc[link["gv"].notna(), ["gv", "mon"]].drop_duplicates()
need["gv"] = need["gv"].astype(np.int64)
need_groups = {k: v.values for k, v in need.groupby("gv")["mon"]}

# ---------- per-gvkey computation ----------
res_gv, res_mon, res_val = [], [], []
for gk, sub in comb.groupby("GVKEY", sort=False):
    if gk not in need_groups:
        continue
    idx = sub["idx"].values
    dup = np.zeros(len(idx), dtype=np.int64)
    if len(idx) > 1:
        dup[1:] = (idx[1:] == idx[:-1]).astype(np.int64)
    pos = idx + np.cumsum(dup)
    p0 = pos[0]
    n = pos[-1] - p0 + 1
    arr = np.full(n, np.nan)
    arr[pos - p0] = sub["ratio"].values
    s = pd.Series(arr).rolling(80, min_periods=10).std(ddof=1)
    avg = s.rolling(4, min_periods=4).mean().shift(1)
    val = avg.values[pos - p0]
    fm = sub["fm"].values
    rank = np.arange(len(idx))
    M = need_groups[gk]
    mat = np.where(fm[None, :] <= M[:, None], rank[None, :], -1)
    best = mat.max(axis=1)
    ok = best >= 0
    bi = np.where(ok, best, 0)
    ok &= M <= fm[bi] + 5
    v = np.where(ok, val[bi], np.nan)
    res_gv.append(np.full(len(M), gk, dtype=np.int64))
    res_mon.append(M)
    res_val.append(v)

if res_gv:
    res = pd.DataFrame({"gv": np.concatenate(res_gv), "mon": np.concatenate(res_mon),
                        "value": np.concatenate(res_val)})
else:
    res = pd.DataFrame({"gv": np.array([], dtype=np.int64), "mon": np.array([], dtype=np.int64),
                        "value": np.array([], dtype=float)})

link["gv"] = link["gv"].astype("float64")
link = link.merge(res.assign(gv=res["gv"].astype("float64")), on=["gv", "mon"], how="left")

out = pd.DataFrame({
    "cusip": link["cusip"].astype(str),
    "date": (link["date"].dt.to_period("M").dt.to_timestamp("M")).astype("datetime64[ns]"),
    "value": link["value"].astype("float64"),
})
out = out.drop_duplicates(["cusip", "date"])
import os
os.makedirs("/output", exist_ok=True)
out.to_parquet("/output/result.parquet", index=False)
